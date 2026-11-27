"""The run frame's sorting measures at t = 100/150/200 and F5, `adaptive_hysteresis` (ticket 07).

Runs are `sim_folder.build_adaptive`'s, which has a `homophilic·rewire100` variant (rewiring stops at the onset).
"""

import contextlib
import io
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

import sim_folder  # noqa: E402
from anb.analysis import (Baseline, FigureNotApplicable, FigureResult, adaptive_runs, extract, make_all)  # noqa: E402
from anb.analysis import adaptive  # noqa: E402
from anb.analysis.select import CONFIG_FIELDS  # noqa: E402

BASE = Baseline(**sim_folder.ADAPTIVE_ENV)
SUFFIX = BASE.suffix(ignore=CONFIG_FIELDS)
CONTROL = "homophilic·rewire100"
TIMES = (100, 150, 200)
NEW = ("modularity", "nmi", "content_sim", "structure_sim", "assort_excess", "assort_null_sd", "content_excess",
       "content_null_sd", "structure_excess", "structure_null_sd")


@pytest.fixture(scope="module")
def runs(adaptive_dirs):
    main, baseline = adaptive_dirs
    return extract(main).runs, extract(baseline).runs


def captured(func, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = func(*args, **kwargs)
    return result, [w for w in caught if issubclass(w.category, FigureNotApplicable)]


# The run frame

@pytest.mark.parametrize("which", [0, 1], ids=["adaptive", "static"])
def test_the_run_frame_has_the_sorting_measures_at_100_150_and_200(runs, which):
    frame = runs[which]

    assert {f"{name}_{t}" for name in NEW for t in TIMES} <= set(frame.columns)
    assert {"cross_share_150", "assort_150", "rel_change_150", "rel_change_200"} <= set(frame.columns)
    assert frame.modularity_100.notna().all() and (frame.modularity_100.between(-0.5, 1)).all()
    assert frame.nmi_100.dropna().between(0, 1).all()
    assert (frame.assort_null_sd_100.dropna() >= 0).all()


def test_the_frames_numbers_are_the_measures_of_the_snapshot_and_the_csv(adaptive_dirs, runs):
    main, _ = adaptive_dirs
    frame = runs[0]
    row = frame[(frame.variant == "strength") & (frame.s == 4) & (frame.seed == 2)].iloc[0]
    csv = pd.read_csv(main / row.file)
    with np.load((main / row.file).with_suffix(".npz")) as z:
        snapshot = dict(zip(map(int, z["times"]), z["adjacency"]))
    for t, stored in ((100, 100.0), (150, 145.5), (200, 200.0)):
        rows = csv[csv.t == stored].sort_values("id")
        beliefs = rows[[c for c in rows.columns if c.isdigit()]].to_numpy()
        edges = rows[[c for c in rows.columns if c.startswith("w") and c[1:].isdigit()]].to_numpy()
        expected = adaptive.sorting_measures(snapshot[t], rows.x_focal.to_numpy(), beliefs, edges)
        for name, value in expected.items():
            assert row[f"{name}_{t}"] == pytest.approx(value, nan_ok=True)
    change = np.linalg.norm(snapshot[200] - snapshot[100]) / np.linalg.norm(snapshot[100])
    assert row.rel_change_200 == pytest.approx(change)


def test_a_static_network_has_no_relative_change_and_the_rewire_control_none_after_100(runs):
    adaptive_frame, static_frame = runs

    assert (static_frame.rel_change_150 == 0).all() and (static_frame.rel_change_200 == 0).all()
    control = adaptive_frame[adaptive_frame.variant == CONTROL]
    assert len(control) > 0 and (control.rel_change_200 == 0).all()  # a frozen network
    assert (adaptive_frame[adaptive_frame.variant == "homophilic"].rel_change_200 > 0).any()
    pressure = adaptive_frame[adaptive_frame.s > 0]
    assert (pressure[pressure.variant == "homophilic"].rel_change_200 > 0).all()


# F5

@pytest.fixture(scope="module")
def hysteresis(adaptive_dirs):
    main, baseline = adaptive_dirs
    return adaptive.adaptive_hysteresis(main, baseline=baseline, base=BASE)


def test_the_hysteresis_figure_is_a_figure_result_of_per_run_values_under_pressure(hysteresis, adaptive_dirs):
    main, baseline = adaptive_dirs
    extracted_runs, _ = adaptive_runs(main, baseline=baseline, base=BASE)
    data = hysteresis.data

    assert isinstance(hysteresis, FigureResult) and hysteresis.name == "adaptive_hysteresis" + SUFFIX
    assert {"variant", "cell", "file", "s", "seed", "measure", "t", "value", "consensus", "unsettled"} <= set(data.columns)
    assert set(data.measure) == set(adaptive.HYSTERESIS_MEASURES) and set(data.s) == {2, 4}
    assert set(data.variant) == {"static", *sim_folder.ADAPTIVE_VARIANTS}
    assert set(data[data.measure == "rel_change"].t) == {150, 200} and set(data[data.measure == "nmi"].t) == set(TIMES)
    assert not data.duplicated(["file", "measure", "t"]).any()
    one = data[(data.variant == "strength") & (data.seed == 1) & (data.s == 4) & (data.measure == "modularity")
               & (data.t == 150)].iloc[0]
    assert one.value == pytest.approx(extracted_runs[extracted_runs.file == one.file].modularity_150.iloc[0])
    assert len(hysteresis.figure.axes) >= len(adaptive.HYSTERESIS_MEASURES)


def test_the_relative_change_of_the_control_is_zero_in_the_data(hysteresis):
    data = hysteresis.data
    change = data[data.measure == "rel_change"]

    assert (change[change.variant == CONTROL].value == 0).all()
    assert (change[change.variant == "homophilic"].value > 0).all()


def test_the_hysteresis_comparisons_test_each_variant_against_its_control_per_cell_pressure_and_time(hysteresis):
    tests = adaptive.hysteresis_comparisons(hysteresis.data)

    assert set(tests.comparison) == {f"homophilic vs {CONTROL}"} and set(tests.a) == {"homophilic"}
    assert {"measure", "cell", "s", "t", "n_a", "n_b", "mean_a", "mean_b", "cliffs_delta", "p", "p_holm"} <= set(tests.columns)
    assert set(tests.measure) == set(adaptive.HYSTERESIS_MEASURES)
    change = tests[(tests.measure == "rel_change") & (tests.t == 200) & (tests.s == 4)].iloc[0]
    assert change.n_a == change.n_b == len(sim_folder.ADAPTIVE_SEEDS) and change.mean_b == 0 and change.mean_a > 0
    assert change.cliffs_delta == pytest.approx(1.0)  # every continuing run changed, no control run did
    assert (tests.p_holm >= tests.p - 1e-12).all()


def test_the_hysteresis_comparisons_need_both_variants_and_enough_runs():
    def part(variant, values):
        return pd.DataFrame({"variant": variant, "cell": "μ=0", "file": [f"{variant}{i}" for i in range(len(values))],
                             "s": 2, "seed": range(len(values)), "measure": "nmi", "t": 150, "value": values})

    assert adaptive.hysteresis_comparisons(part("homophilic", [0.1] * 6)).empty
    assert adaptive.hysteresis_comparisons(part(CONTROL, [0.1] * 6)).empty  # no continuing variant
    assert adaptive.hysteresis_comparisons(pd.concat([part("homophilic", [0.1] * 3), part(CONTROL, [0.2] * 3)])).empty
    both = pd.concat([part("homophilic", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), part(CONTROL, [0.7, 0.8, 0.9, 1.0, 1.1, 1.2])])
    assert adaptive.hysteresis_comparisons(both).iloc[0].cliffs_delta == pytest.approx(-1.0)


def test_the_hysteresis_skips_with_a_warning_when_its_runs_are_missing(adaptive_dirs, tmp_path):
    main, baseline = adaptive_dirs
    result, warned = captured(adaptive.adaptive_hysteresis, main, base=BASE)
    assert result is None and "baseline" in str(warned[0].message) and "adaptiveHysteresis" in str(warned[0].message)

    without = tmp_path / "main"
    without.mkdir()
    for path in main.iterdir():
        if "rewire" not in path.name:
            (without / path.name).symlink_to(path)
    result, warned = captured(adaptive.adaptive_hysteresis, without, baseline=baseline, base=BASE)
    assert result is None and warned and "rewire_until = 100" in str(warned[0].message)


# make_all and the CLI

def test_make_all_and_the_cli_make_the_hysteresis_after_the_archetypes(adaptive_dirs, tmp_path):
    from anb.analysis.__main__ import main

    main_dir, baseline = adaptive_dirs
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = make_all(main_dir, tmp_path / "out", base=BASE, baseline=baseline, figs=["adaptiveHysteresis"])
        code = main([str(main_dir), str(tmp_path / "cli"), "--baseline", str(baseline), "--figs", "adaptiveHysteresis",
                     "--base", "link_prob=0.2", "M=5", "N=40"])
        everything = make_all(main_dir, tmp_path / "all", base=BASE, baseline=baseline, tables=False,
                              figs=["adaptiveHysteresis", "adaptiveArchetypes", "adaptivePull"])

    assert report == {"adaptiveHysteresis": [tmp_path / "out" / f"adaptive_hysteresis{SUFFIX}.png"]}
    assert report["adaptiveHysteresis"][0].is_file() and code == 0
    assert (tmp_path / "cli" / f"adaptive_hysteresis{SUFFIX}.png").is_file()
    assert list(everything) == ["adaptivePull", "adaptiveArchetypes", "adaptiveHysteresis"]


def test_make_all_without_a_baseline_reports_the_hysteresis_as_skipped(adaptive_dirs, tmp_path):
    main_dir, _ = adaptive_dirs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = make_all(main_dir, tmp_path / "out", base=BASE, figs=["adaptiveHysteresis"])

    assert report["adaptiveHysteresis"].startswith("skipped: ") and "baseline" in report["adaptiveHysteresis"]

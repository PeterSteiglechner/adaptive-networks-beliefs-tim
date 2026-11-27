"""F3 `adaptive_coherence`, F4 `adaptive_feedback` and F6 `adaptive_minorities` (ticket 08).

Runs are `sim_folder.build_adaptive`'s (variants incl. `homophilic·rewire100`, the F4 control); a tiny folder in the
paper's setup (`build_paper_adaptive`, no control) serves `base=PAPER`.
"""

import contextlib
import io
import os
import subprocess
import sys
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

import sim_folder  # noqa: E402
from anb.analysis import PAPER, Baseline, FigureNotApplicable, FigureResult, adaptive_runs, make_all  # noqa: E402
from anb.analysis import adaptive  # noqa: E402
from anb.analysis.select import CONFIG_FIELDS  # noqa: E402

BASE = Baseline(**sim_folder.ADAPTIVE_ENV)
SUFFIX = BASE.suffix(ignore=CONFIG_FIELDS)
CONTROL = "homophilic·rewire100"
N = sim_folder.ADAPTIVE_ENV["N"]
SEEDS = len(sim_folder.ADAPTIVE_SEEDS)
KEYS = {"variant", "cell", "file", "s", "seed", "consensus", "unsettled"}


@pytest.fixture(scope="module")
def paper_dirs(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("paper_adaptive")
    if os.environ.get("NUMBA_DISABLE_JIT") == "1":  # the runs are built with the JIT on, as `adaptive_dirs`
        env = {k: v for k, v in os.environ.items() if k != "NUMBA_DISABLE_JIT"}
        subprocess.run([sys.executable, sim_folder.__file__, str(out_dir), "paper"], env=env, check=True)
    else:
        sim_folder.build_paper_adaptive(out_dir)
    return out_dir / "main", out_dir / "baseline"


@pytest.fixture(scope="module")
def agents(adaptive_dirs):
    main, baseline = adaptive_dirs
    return adaptive_runs(main, baseline=baseline, base=BASE).agents


def captured(func, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = func(*args, **kwargs)
    return result, [w for w in caught if issubclass(w.category, FigureNotApplicable)]


# The pure helpers

def test_a_minority_agent_has_less_than_half_of_its_tie_weight_in_its_own_camp():
    h = np.array([0.0, 0.2, 0.5, 0.8, np.nan])

    assert adaptive.minority_agents(h).tolist() == [True, True, False, False, False]  # NaN (isolated) is nobody's minority
    assert adaptive.minority_agents(h, threshold=0.9).tolist() == [True, True, True, True, False]


def test_conversion_is_a_flip_of_the_focal_sign():
    before = np.array([1.0, -1.0, 0.5, 0.0, 1.0])
    after = np.array([-0.1, -1.0, 0.0, 1.0, 1.0])

    assert adaptive.converted(before, after).tolist() == [True, False, False, False, False]  # 0 has no camp to leave or join


def test_the_strength_change_is_relative_and_nan_for_an_agent_without_ties():
    np.testing.assert_allclose(adaptive.strength_change([2.0, 0.0, 4.0], [1.0, 1.0, 6.0]), [-0.5, np.nan, 0.5])


# F3

@pytest.fixture(scope="module")
def coherence(adaptive_dirs):
    main, baseline = adaptive_dirs
    return adaptive.adaptive_coherence(main, baseline=baseline, base=BASE)


def test_coherence_is_a_figure_result_of_per_run_values_per_frustration_tertile(coherence, agents):
    data = coherence.data

    assert isinstance(coherence, FigureResult) and coherence.name == "adaptive_coherence" + SUFFIX
    assert KEYS | {"tertile", "measure", "value", "n_agents", "n_misaligned"} <= set(data.columns)
    assert set(data.measure) == set(adaptive.COHERENCE_MEASURES)
    assert set(data.tertile) == {"low", "mid", "high"} and set(data.variant) == {"static", *sim_folder.ADAPTIVE_VARIANTS}
    assert set(data.s) == {2}  # each variant's lowest pressure above 0
    assert not data.duplicated(["file", "tertile", "measure"]).any()
    assert len(coherence.figure.axes) >= len(adaptive.COHERENCE_MEASURES)

    one = data[(data.variant == "static") & (data.seed == 1) & (data.tertile == "low")]
    mine = agents[(agents.file == one.file.iloc[0]) & (agents.frustration_tertile100 == "low")]
    misaligned = mine[mine.resp != "aligned"]
    value = lambda m: one[one.measure == m].value.iloc[0]  # noqa: E731
    assert value("homophily") == pytest.approx(mine.homophily100.mean())
    assert value("resistant_share") == pytest.approx((misaligned.resp == "resistant").mean())
    assert one.n_agents.iloc[0] == len(mine) and one.n_misaligned.iloc[0] == len(misaligned)


def test_the_coherence_comparisons_test_the_coherent_tertile_against_the_conflicted_one_per_variant(coherence):
    tests = adaptive.coherence_comparisons(coherence.data, min_runs=3)

    assert {"comparison", "a", "b", "measure", "variant", "cell", "s", "n_a", "n_b", "mean_a", "mean_b", "cliffs_delta",
            "p", "p_holm"} <= set(tests.columns)
    assert set(tests.comparison) == {"low vs high"} and set(tests.a) == {"low"} and set(tests.b) == {"high"}
    assert set(tests.measure) == set(adaptive.COHERENCE_MEASURES) and set(tests.variant) == set(coherence.data.variant)
    assert (tests.p_holm >= tests.p - 1e-12).all() and tests.n_a.between(3, SEEDS).all()
    row = tests[(tests.variant == "static") & (tests.measure == "homophily")].iloc[0]
    data = coherence.data
    part = data[(data.variant == "static") & (data.measure == "homophily")]
    assert row.mean_a == pytest.approx(part[part.tertile == "low"].value.mean())
    assert (adaptive.coherence_comparisons(coherence.data).n_a == SEEDS).all()  # the default min_runs of 5 is met


def test_the_coherence_comparisons_need_enough_runs():
    def part(tertile, values):
        return pd.DataFrame({"variant": "static", "cell": "μ=0", "file": [f"{tertile}{i}" for i in range(len(values))],
                             "s": 2, "seed": range(len(values)), "tertile": tertile, "measure": "homophily",
                             "value": values})

    few = pd.concat([part("low", [0.1] * 3), part("high", [0.2] * 3)])
    assert adaptive.coherence_comparisons(few).empty
    both = pd.concat([part("low", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), part("high", [0.7, 0.8, 0.9, 1.0, 1.1, 1.2])])
    assert adaptive.coherence_comparisons(both).iloc[0].cliffs_delta == pytest.approx(-1.0)


# F4

@pytest.fixture(scope="module")
def feedback(adaptive_dirs):
    main, baseline = adaptive_dirs
    return adaptive.adaptive_feedback(main, baseline=baseline, base=BASE)


def test_feedback_is_the_change_in_own_camp_share_per_response_type_and_run(feedback, agents):
    data = feedback.data

    assert isinstance(feedback, FigureResult) and feedback.name == "adaptive_feedback" + SUFFIX
    assert KEYS | {"resp", "value", "n_agents"} <= set(data.columns)
    assert set(data.s) == {2, 4} and CONTROL in set(data.variant) and "static" in set(data.variant)
    assert set(data.resp) <= {"compliant", "resilient", "resistant", "latecompliant", "aligned"}
    assert not data.duplicated(["file", "resp"]).any()

    one = data[(data.variant == "strength") & (data.seed == 1) & (data.s == 4) & (data.resp == "compliant")].iloc[0]
    mine = agents[(agents.file == one.file) & (agents.resp == "compliant")]
    change = (mine.homophily150 - mine.homophily100).dropna()
    assert one.value == pytest.approx(change.mean()) and one.n_agents == len(change)
    assert len(feedback.figure.axes) >= 1


def test_the_feedback_comparisons_test_each_variant_against_its_control_per_response_type(feedback):
    tests = adaptive.feedback_comparisons(feedback.data, min_runs=3)

    assert set(tests.comparison) == {f"homophilic vs {CONTROL}"}
    assert {"resp", "cell", "s", "n_a", "n_b", "mean_a", "mean_b", "cliffs_delta", "p", "p_holm"} <= set(tests.columns)
    assert "resistant" in set(tests.resp) and (tests.p_holm >= tests.p - 1e-12).all()
    assert adaptive.feedback_comparisons(feedback.data.assign(variant="static")).empty  # no control, no tests


def test_feedback_skips_without_the_control_or_the_baseline(adaptive_dirs, paper_dirs, tmp_path):
    main, baseline = adaptive_dirs
    result, warned = captured(adaptive.adaptive_feedback, main, base=BASE)
    assert result is None and "baseline" in str(warned[0].message) and "adaptiveFeedback" in str(warned[0].message)

    without = tmp_path / "main"
    without.mkdir()
    for path in main.iterdir():
        if "rewire" not in path.name:
            (without / path.name).symlink_to(path)
    result, warned = captured(adaptive.adaptive_feedback, without, baseline=baseline, base=BASE)
    assert result is None and warned and "rewire_until = 100" in str(warned[0].message)

    pmain, pbaseline = paper_dirs
    result, warned = captured(adaptive.adaptive_feedback, pmain, baseline=pbaseline)
    assert result is None and warned and "rewire_until = 100" in str(warned[0].message)


# F6

@pytest.fixture(scope="module")
def minorities(adaptive_dirs):
    main, baseline = adaptive_dirs
    return adaptive.adaptive_minorities(main, baseline=baseline, base=BASE)


def test_minorities_are_the_agents_with_local_homophily_below_half_at_t100(minorities, agents):
    data = minorities.data

    assert isinstance(minorities, FigureResult) and minorities.name == "adaptive_minorities" + SUFFIX
    assert KEYS | {"measure", "t", "value", "n_minority"} <= set(data.columns)
    assert set(data.measure) == set(adaptive.MINORITY_MEASURES) and set(data.t) == {150, 200}
    assert set(data.s) == {2, 4} and "static" in set(data.variant)
    assert not data.duplicated(["file", "measure", "t"]).any()
    assert len(minorities.figure.axes) >= len(adaptive.MINORITY_MEASURES)

    counted = agents[agents.homophily100 < 0.5].groupby("file").size()
    per_run = data.drop_duplicates("file").set_index("file").n_minority
    assert (per_run == counted.reindex(per_run.index, fill_value=0)).all()
    assert per_run.sum() > 0 and (per_run == 0).any()  # some runs have none: their values are NaN
    assert data[data.n_minority == 0].value.isna().all()


def test_the_minority_values_are_per_run_means_over_its_minority_agents(minorities, agents):
    data = minorities.data
    run = data[(data.variant == "static") & (data.s == 4) & (data.n_minority > 2)].iloc[0]
    mine = agents[(agents.file == run.file) & (agents.homophily100 < 0.5)]
    for t in (150, 200):
        part = data[(data.file == run.file) & (data.t == t)].set_index("measure").value
        assert part["converted"] == pytest.approx((np.sign(mine.x100) * np.sign(mine[f"x{t}"]) < 0).mean())
        assert part["isolated"] == pytest.approx(mine[f"isolated{t}"].astype(float).mean())
        assert part["strength_change"] == pytest.approx(((mine[f"strength{t}"] - mine.strength100) / mine.strength100).mean())


def test_the_minority_comparisons_use_the_default_pairs_per_measure_cell_pressure_and_time(minorities):
    tests = adaptive.minority_comparisons(minorities.data, min_runs=3)

    assert {"comparison", "a", "b", "measure", "cell", "s", "t", "n_a", "n_b", "mean_a", "mean_b", "cliffs_delta", "p",
            "p_holm"} <= set(tests.columns)
    assert set(tests.comparison) <= {"strength vs static", "strength·null vs static", "split·tol0.3 vs static",
                                     "homophilic vs static", "homophilic vs homophilic·null", "strength vs strength·null",
                                     "split·tol0.3 vs strength"}
    assert {"strength·null vs static", "split·tol0.3 vs static"} <= set(tests.comparison)  # these have minority runs
    assert set(tests.measure) <= set(adaptive.MINORITY_MEASURES) and set(tests.t) == {150, 200}
    assert (tests.p_holm >= tests.p - 1e-12).all() and tests.n_a.ge(3).all() and tests.n_b.ge(3).all()


def test_f3_and_f6_run_for_the_papers_base_too(paper_dirs):
    main, baseline = paper_dirs
    coherence = adaptive.adaptive_coherence(main, baseline=baseline)  # base=PAPER
    minorities = adaptive.adaptive_minorities(main, baseline=baseline)

    assert coherence.name == "adaptive_coherence" and minorities.name == "adaptive_minorities"
    assert set(coherence.data.variant) == {"static", "homophilic"} and coherence.data.s.eq(2).all()
    assert set(minorities.data.variant) == {"static", "homophilic"} and minorities.data.s.eq(2).all()


def test_f3_and_f6_skip_with_a_warning_when_their_runs_are_missing(adaptive_dirs):
    main, baseline = adaptive_dirs
    for func, item in ((adaptive.adaptive_coherence, "adaptiveCoherence"), (adaptive.adaptive_minorities, "adaptiveMinorities")):
        result, warned = captured(func, main, base=BASE)
        assert result is None and "baseline" in str(warned[0].message) and item in str(warned[0].message)
        result, warned = captured(func, baseline, baseline=baseline, base=BASE)
        assert result is None and "adaptive" in str(warned[0].message)
        result, warned = captured(func, main, baseline=baseline, base=PAPER)
        assert result is None and warned  # the setup of the paper isn't in the fixture


# make_all and the CLI

def test_make_all_and_the_cli_make_the_three_figures_after_the_hysteresis(adaptive_dirs, tmp_path):
    from anb.analysis.__main__ import main

    main_dir, baseline = adaptive_dirs
    names = ["adaptiveCoherence", "adaptiveFeedback", "adaptiveMinorities"]
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = make_all(main_dir, tmp_path / "out", base=BASE, baseline=baseline, figs=names)
        code = main([str(main_dir), str(tmp_path / "cli"), "--baseline", str(baseline), "--figs", ",".join(names),
                     "--base", "link_prob=0.2", "M=5", "N=40"])
        everything = make_all(main_dir, tmp_path / "all", base=BASE, baseline=baseline, tables=False,
                              figs=[*names, "adaptiveHysteresis"])

    stems = {"adaptiveCoherence": "adaptive_coherence", "adaptiveFeedback": "adaptive_feedback",
             "adaptiveMinorities": "adaptive_minorities"}
    assert report == {name: [tmp_path / "out" / f"{stem}{SUFFIX}.png"] for name, stem in stems.items()}
    assert all(path.is_file() for paths in report.values() for path in paths) and code == 0
    assert all((tmp_path / "cli" / f"{stem}{SUFFIX}.png").is_file() for stem in stems.values())
    assert list(everything) == ["adaptiveHysteresis", *names]


def test_make_all_without_a_baseline_reports_the_three_as_skipped(adaptive_dirs, tmp_path):
    main_dir, _ = adaptive_dirs
    names = ["adaptiveCoherence", "adaptiveFeedback", "adaptiveMinorities"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = make_all(main_dir, tmp_path / "out", base=BASE, figs=names)

    assert all(report[name].startswith("skipped: ") and "baseline" in report[name] for name in names)

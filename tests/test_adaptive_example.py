"""F7 (`adaptive_example_layouts`) and the `unsettled` validation table (`adaptive_unsettled_validation`), ticket 10.

The measures are checked on hand-built toy inputs; the items on the detailed runs of `sim_folder.build_adaptive`
(adaptive `homophilic` seeds 0-2 and `strength` seeds 0-1 and two static runs, all at s = 2).
"""

import contextlib
import io
import shutil
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

import sim_folder  # noqa: E402
from anb.analysis import Baseline, FigureNotApplicable, FigureResult, index_folder, make_all  # noqa: E402
from anb.analysis import adaptive  # noqa: E402
from anb.analysis.adaptive import examples  # noqa: E402
from anb.analysis.output import LatexTable  # noqa: E402
from anb.analysis.select import CONFIG_FIELDS  # noqa: E402

BASE = Baseline(**sim_folder.ADAPTIVE_ENV)
SUFFIX = BASE.suffix(ignore=CONFIG_FIELDS)
N = sim_folder.ADAPTIVE_ENV["N"]
TIMES = np.arange(201)
LAYOUT_TIMES = [0, 100, 150, 200]
DETAILED_RUNS = 3 + 2 + 2


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")  # a later test file treats pyplot's 'more than 20 figures' warning as an error


def captured(func, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = func(*args, **kwargs)
    return result, [w for w in caught if issubclass(w.category, FigureNotApplicable)]


def without_detailed(adaptive_dirs, tmp_path):
    main, baseline = adaptive_dirs
    main_copy, baseline_copy = tmp_path / "main", tmp_path / "baseline"
    shutil.copytree(main, main_copy, ignore=shutil.ignore_patterns("detailed"))
    shutil.copytree(baseline, baseline_copy, ignore=shutil.ignore_patterns("detailed"))
    return main_copy, baseline_copy


# The measures on hand-built input

def toy_beliefs():
    """Five agents over t = 0..200: constant focal beliefs per window (before 91-100, during 141-150, after 191-200)."""
    x = np.ones((201, 5))
    for agent, (before, during, after) in enumerate([(-1, 1, 1), (-1, 1, -1), (-1, -1, -1), (1, 1, 1), (-1, -1, 1)]):
        x[91:101, agent], x[141:151, agent], x[191:201, agent] = before, during, after
    return x


def test_the_response_types_follow_the_papers_definition_from_the_window_means():
    labels = examples.response_labels(TIMES, toy_beliefs())

    assert list(labels) == ["compliant", "resilient", "resistant", "aligned", "latecompliant"]


def test_a_window_mean_of_exactly_zero_counts_as_positive_like_the_classifier():
    x = toy_beliefs()
    x[91:96, 3], x[96:101, 3] = 1, -1  # before mean 0 -> positive; during and after positive: aligned
    x[91:96, 0], x[96:101, 0] = 1, -1  # agent 0: before mean 0, so not misaligned any more
    labels = examples.response_labels(TIMES, x)

    assert labels[3] == "aligned" and labels[0] == "aligned"


def test_the_response_types_without_the_window_steps_are_not_computable():
    with pytest.raises(ValueError, match="window"):
        examples.response_labels(np.arange(100), np.ones((100, 3)))


def test_the_window_mean_flag_and_the_true_flag_of_toy_agents():
    x = np.ones((201, 4))
    x[91, 0], x[92:101, 0] = -1, 1  # mean > 0 and x(100) > 0, but x(91) < 0: only the true flag
    x[91:100, 1], x[100, 1] = -1, 1  # mean < 0, x(100) > 0, x(91) < 0: both flags
    x[91, 2], x[92:100, 2], x[100, 2] = 1, -1, 1  # mean < 0, x(100) > 0: both flags (steps 92-99 disagree with x(100))
    window, true = examples.unsettled_flags(TIMES, x)  # agent 3 is steady: neither

    assert list(window) == [False, True, True, False] and list(true) == [True, True, True, False]


def test_the_true_flag_sees_a_flip_that_returns_inside_the_window_not_just_its_endpoints():
    x = np.ones((201, 3))
    x[95:99, 0] = -1  # flips at t = 95, back by t = 99: x(91) and x(100) agree, the mean is still positive
    x[95:99, 1] = 0  # exactly 0 is nobody's camp: not a flip
    window, true = examples.unsettled_flags(TIMES, x)

    assert list(true) == [True, False, False] and list(window) == [False, False, False]


def test_a_belief_of_exactly_zero_is_never_flagged():
    x = np.ones((201, 1))
    x[91:101, 0] = 0
    window, true = examples.unsettled_flags(TIMES, x)

    assert not window[0] and not true[0]


TOY_A = np.array([[0, 1, 1, 0, 0], [1, 0, 1, 0, 0], [1, 1, 0, 1, 0], [0, 0, 1, 0, 1], [0, 0, 0, 1, 0]], float)


def test_the_layout_is_reproducible_and_finite_also_for_an_empty_network():
    first = examples.layout_positions(TOY_A, seed=3)

    assert first.shape == (5, 2) and np.isfinite(first).all()
    np.testing.assert_allclose(first, examples.layout_positions(TOY_A, seed=3))
    assert not np.allclose(first, examples.layout_positions(TOY_A, seed=4))
    empty = examples.layout_positions(np.zeros((5, 5)), seed=3)
    assert empty.shape == (5, 2) and np.isfinite(empty).all()
    assert examples.layout_positions(np.zeros((0, 0)), seed=3).shape == (0, 2)


def test_tied_agents_sit_closer_than_the_far_end_of_the_chain():
    positions = examples.layout_positions(TOY_A, seed=0)

    assert np.linalg.norm(positions[0] - positions[1]) < np.linalg.norm(positions[0] - positions[4])


# F7

@pytest.fixture(scope="module")
def f7(adaptive_dirs, tmp_path_factory):
    main, baseline = adaptive_dirs
    return adaptive.adaptive_example_layouts(main, baseline=baseline, base=BASE,
                                             cache_dir=tmp_path_factory.mktemp("f7_cache"))


def test_f7_returns_the_layout_of_the_default_run_at_the_four_times(f7):
    data = f7.data

    assert isinstance(f7, FigureResult) and f7.name == "adaptive_example_layouts" + SUFFIX
    assert {"file", "variant", "s", "seed", "t", "id", "pos_x", "pos_y", "x_focal", "response", "strength"} <= set(data.columns)
    assert len(data) == 4 * N and sorted(data.t.unique()) == LAYOUT_TIMES
    # the default run: the highest pressure, the first adaptive variant in the variants' order, its lowest seed
    assert set(data.variant) == {"homophilic"} and set(data.seed) == {0} and set(data.s) == {sim_folder.DETAILED_PRESSURE}
    assert set(data.response) <= {"aligned", "compliant", "resilient", "resistant", "latecompliant"}
    assert data[["pos_x", "pos_y"]].notna().all().all() and data.x_focal.between(-1, 1).all()


def test_f7_labels_are_the_responses_the_run_itself_stored(f7, adaptive_dirs):
    main, _ = adaptive_dirs
    stored = pd.read_csv(main / "detailed" / f7.data.file.iloc[0])
    stored = stored[stored.compliant.notna()].sort_values("id")
    expected = np.select([stored[k] == 1 for k in adaptive.MISALIGNED], list(adaptive.MISALIGNED), "aligned")
    at_200 = f7.data[f7.data.t == 200].sort_values("id")

    assert list(at_200.response) == list(expected)
    assert (f7.data.groupby("id").response.nunique() == 1).all()  # one label per agent at every time point
    np.testing.assert_allclose(at_200.x_focal, pd.read_csv(main / "detailed" / f7.data.file.iloc[0]).query("t == 200").sort_values("id").x_focal)


def test_f7_draws_four_layout_panels(f7):
    panels = [ax for ax in f7.figure.axes if ax.get_label() == "layout"]

    assert len(panels) == 4 and all(len(ax.collections) >= 2 for ax in panels)  # the ties and the agents


def test_f7_coordinates_are_the_same_on_every_call(adaptive_dirs, f7, tmp_path):
    main, baseline = adaptive_dirs
    again = adaptive.adaptive_example_layouts(main, baseline=baseline, base=BASE)

    pd.testing.assert_frame_equal(again.data, f7.data)


def test_f7_picks_the_variant_and_seed_asked_for(adaptive_dirs):
    main, baseline = adaptive_dirs
    picked = adaptive.adaptive_example_layouts(main, baseline=baseline, base=BASE, variant="strength", seed=1)
    other = adaptive.adaptive_example_layouts(main, base=BASE, variant="homophilic", seed=2, layout_seed=5)
    static = adaptive.adaptive_example_layouts(main, baseline=baseline, base=BASE, variant="static")

    assert set(picked.data.variant) == {"strength"} and set(picked.data.seed) == {1}
    assert set(other.data.seed) == {2} and not np.allclose(other.data.pos_x[:N], picked.data.pos_x[:N])
    assert set(static.data.variant) == {"static"}
    assert (static.data.strength > 0).any()


def test_f7_a_static_run_keeps_its_network_over_time(adaptive_dirs):
    main, baseline = adaptive_dirs
    static = adaptive.adaptive_example_layouts(main, baseline=baseline, base=BASE, variant="static").data

    first, last = (static[static.t == t].sort_values("id") for t in (0, 200))
    np.testing.assert_allclose(first.strength, last.strength)  # constant network


def test_f7_skips_with_a_warning_when_the_run_asked_for_is_missing(adaptive_dirs):
    main, baseline = adaptive_dirs
    for kwargs in (dict(variant="strength·wmin0.2"), dict(seed=9), dict(s=16)):
        result, warned = captured(adaptive.adaptive_example_layouts, main, baseline=baseline, base=BASE, **kwargs)
        assert result is None and len(warned) == 1 and "adaptiveExampleLayouts" in str(warned[0].message)


def test_f7_without_detailed_runs_skips_with_a_warning(adaptive_dirs, tmp_path):
    main, baseline = without_detailed(adaptive_dirs, tmp_path)
    result, warned = captured(adaptive.adaptive_example_layouts, main, baseline=baseline, base=BASE)

    assert result is None and len(warned) == 1 and "adaptiveExampleLayouts" in str(warned[0].message)
    assert "detailed" in str(warned[0].message)
    result, warned = captured(adaptive.adaptive_example_layouts, adaptive_dirs[0], baseline=adaptive_dirs[1], base=Baseline())
    assert result is None and warned


# The validation table

@pytest.fixture(scope="module")
def table(adaptive_dirs):
    main, baseline = adaptive_dirs
    return adaptive.adaptive_unsettled_validation(main, baseline=baseline, base=BASE)


def test_the_validation_table_counts_add_up_to_the_detailed_runs(table):
    data = table.data

    assert isinstance(table, LatexTable) and table.name == "adaptive_unsettled_validation" + SUFFIX
    assert list(data.variant) == ["static", "homophilic", "strength"]
    assert data.runs.sum() == DETAILED_RUNS and dict(zip(data.variant, data.runs)) == {"static": 2, "homophilic": 3, "strength": 2}
    assert (data.agents == data.runs * N).all()
    four = ["both", "window_only", "true_only", "neither"]
    assert (data[four].sum(axis=1) == data.agents).all()
    assert (data.disagree == data.window_only + data.true_only).all()
    assert np.allclose(data.disagree_share, data.disagree / data.agents)
    runs_four = ["runs_both", "runs_window_only", "runs_true_only", "runs_neither"]
    assert (data[runs_four].sum(axis=1) == data.runs).all()
    assert (data.runs_window_flagged == data.runs_both + data.runs_window_only).all()
    assert (data.runs_true_flagged == data.runs_both + data.runs_true_only).all()


def test_the_validation_counts_equal_a_hand_count_from_the_detailed_files(adaptive_dirs, table):
    main, _ = adaptive_dirs
    index = index_folder(main)
    totals = dict(both=0, window_only=0, true_only=0, neither=0)
    for row in index[index.detailed].to_dict("records"):
        csv = pd.read_csv(row["path"]).sort_values(["t", "id"])
        window = csv[csv.t.between(91, 100)].groupby("id").x_focal.mean()
        x100 = csv[csv.t == 100].set_index("id").x_focal
        steps = csv[csv.t.between(91, 100)].pivot(index="id", columns="t", values="x_focal")
        flagged = np.sign(window) * np.sign(x100) < 0
        true = (np.sign(steps).mul(np.sign(x100), axis=0) < 0).any(axis=1)
        totals["both"] += int((flagged & true).sum())
        totals["window_only"] += int((flagged & ~true).sum())
        totals["true_only"] += int((~flagged & true).sum())
        totals["neither"] += int((~flagged & ~true).sum())

    assert {k: int(table.data[k].sum()) for k in totals} == totals
    assert sum(totals.values()) == DETAILED_RUNS * N


def test_the_validation_table_is_latex_with_a_row_per_variant(table):
    assert "\\begin{tabular}" in table and "\\bottomrule" in table
    assert all(label in table for label in ("static", "homophilic", "strength"))


def test_the_validation_table_has_a_cell_column_and_takes_a_pressure(adaptive_dirs):
    main, baseline = adaptive_dirs
    at = adaptive.adaptive_unsettled_validation(main, baseline=baseline, base=BASE, s=sim_folder.DETAILED_PRESSURE)
    empty, warned = captured(adaptive.adaptive_unsettled_validation, main, baseline=baseline, base=BASE, s=16)

    assert "cell" in at.data.columns and at.data.runs.sum() == DETAILED_RUNS
    assert empty is None and "16" in str(warned[0].message)


def test_the_validation_table_with_a_stricter_threshold_flags_fewer_runs(adaptive_dirs, table):
    main, baseline = adaptive_dirs
    strict = adaptive.adaptive_unsettled_validation(main, baseline=baseline, base=BASE, unsettled=1000)

    assert (strict.data.runs_window_flagged == 0).all() and (strict.data.runs_true_flagged == 0).all()
    assert (strict.data.agents == table.data.agents).all()
    assert (strict.data[["both", "window_only", "true_only"]].values == table.data[["both", "window_only", "true_only"]].values).all()


def test_the_validation_table_without_detailed_runs_skips_with_a_warning(adaptive_dirs, tmp_path):
    main, baseline = without_detailed(adaptive_dirs, tmp_path)
    result, warned = captured(adaptive.adaptive_unsettled_validation, main, baseline=baseline, base=BASE)

    assert result is None and len(warned) == 1 and "adaptiveUnsettledValidation" in str(warned[0].message)
    assert "detailed" in str(warned[0].message)


# make_all and the CLI

def test_make_all_and_the_cli_make_both_and_report_them_skipped_without_detailed_runs(adaptive_dirs, tmp_path):
    from anb.analysis.__main__ import main

    main_dir, baseline = adaptive_dirs
    plain, plain_baseline = without_detailed(adaptive_dirs, tmp_path)
    names = ["adaptiveExampleLayouts", "adaptiveUnsettledValidation"]
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = make_all(main_dir, tmp_path / "out", base=BASE, baseline=baseline, figs=names)
        code = main([str(main_dir), str(tmp_path / "cli"), "--baseline", str(baseline), "--figs", ",".join(names),
                     "--base", "link_prob=0.2", "M=5", "N=40"])
        skipped = make_all(plain, tmp_path / "skip", base=BASE, baseline=plain_baseline, figs=names)
        figures_only = make_all(main_dir, tmp_path / "figs", base=BASE, baseline=baseline, tables=False, figs=names)

    assert report == {"adaptiveExampleLayouts": [tmp_path / "out" / f"adaptive_example_layouts{SUFFIX}.png"],
                      "adaptiveUnsettledValidation": [tmp_path / "out" / "tables" / f"adaptive_unsettled_validation{SUFFIX}.tex"]}
    assert all(path.is_file() for paths in report.values() for path in paths) and code == 0
    assert (tmp_path / "cli" / f"adaptive_example_layouts{SUFFIX}.png").is_file()
    assert (tmp_path / "cli" / "tables" / f"adaptive_unsettled_validation{SUFFIX}.tex").is_file()
    assert all(skipped[name].startswith("skipped: ") and "detailed" in skipped[name] for name in names)
    assert list(figures_only) == ["adaptiveExampleLayouts"]

"""Trajectories of the detailed runs and F1, `adaptive_sorting_over_time` (ticket 09).

The measures are checked on toy graphs with hand-computed answers; the trajectories and F1 on the detailed runs of
`sim_folder.build_adaptive` (adaptive `homophilic` seeds 0-2 and `strength` seeds 0-1 and two static ones in the folder, all at s = 2).
"""

import contextlib
import io
import os
import shutil
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

import sim_folder  # noqa: E402
from anb.analysis import Baseline, FigureNotApplicable, FigureResult, index_folder, make_all  # noqa: E402
from anb.analysis import adaptive  # noqa: E402
from anb.analysis.adaptive import measures, trajectories  # noqa: E402
from anb.analysis.select import CONFIG_FIELDS  # noqa: E402

BASE = Baseline(**sim_folder.ADAPTIVE_ENV)
SUFFIX = BASE.suffix(ignore=CONFIG_FIELDS)
N = sim_folder.ADAPTIVE_ENV["N"]
T = 200
EXPENSIVE = ["modularity", "nmi", "content_sim", "structure_sim", "assort_excess", "assort_null_sd", "content_excess",
             "content_null_sd", "structure_excess", "structure_null_sd"]
CHEAP = ["cross_share", "assort", "homophily_mean", "homophily_median", "minority_share", "strength_mean", "Hpers_mean",
         "frustration_mean", "frustration_w_mean", "focal_polarization"]
DETAILED = {"homophilic": 3, "strength": 2, "static": 2}


def captured(func, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = func(*args, **kwargs)
    return result, [w for w in caught if issubclass(w.category, FigureNotApplicable)]


@pytest.fixture(scope="module")
def trajs(adaptive_dirs, tmp_path_factory):
    main, baseline = adaptive_dirs
    return adaptive.adaptive_trajectories(main, baseline=baseline, base=BASE,
                                          cache_dir=tmp_path_factory.mktemp("traj_cache"))


def detailed_row(folder, variant, seed):
    index = index_folder(folder)
    index = index[index.detailed & (index.s == sim_folder.DETAILED_PRESSURE) & (index.seed == seed)]
    return next(row for row in index.to_dict("records") if adaptive.variant_label(row) == variant)


# The measures on toy graphs

TOY_A = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]], float)  # the path 0-1-2-3
EMPTY = np.zeros((4, 4))


def toy_step_measures():
    """Two steps: the path with the camps (+,+,-,-) and a beliefs state with three edges per agent, then no ties at all."""
    adjacency = np.stack([TOY_A, EMPTY])
    x = np.array([[1.0, 1.0, -1.0, -1.0], [1.0, 1.0, 1.0, 1.0]])
    beliefs = np.tile(np.array([1.0, 1.0, -1.0]), (2, 4, 1))  # M = 3
    edges = np.tile(np.array([0.5, 0.5, -0.5]), (2, 4, 1))  # w01, w02, w12
    hpers = np.array([[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 2.0]])
    return trajectories.step_measures(adjacency, x, beliefs, edges, hpers)


def test_the_cheap_measures_of_a_path_with_two_camps():
    frame, agents = toy_step_measures()

    assert list(frame.columns) == CHEAP and len(frame) == 2
    first = frame.iloc[0]
    assert first.cross_share == pytest.approx(1 / 3)  # one of the three ties crosses
    assert first.assort == pytest.approx(1 / 3)  # (4 - 2) / 6 over a variance of 1
    assert first.strength_mean == pytest.approx(1.5) and first.Hpers_mean == pytest.approx(2.5)
    assert first.focal_polarization == pytest.approx(1.0)  # the sd of (1, 1, -1, -1)
    assert first.homophily_mean == pytest.approx(0.75) and first.homophily_median == pytest.approx(0.75)
    assert first.minority_share == 0.0  # 0.5 is not a minority
    assert first.frustration_mean == pytest.approx(1 / 3) and first.frustration_w_mean == pytest.approx(0.5 / 1.5)
    np.testing.assert_allclose(agents["homophily"][0], [1, 0.5, 0.5, 1])
    np.testing.assert_allclose(agents["strength"][0], [1, 2, 2, 1])


def test_the_cheap_measures_of_a_network_without_ties_are_nan_not_errors():
    frame, agents = toy_step_measures()
    second = frame.iloc[1]

    assert np.isnan([second.cross_share, second.assort, second.homophily_mean, second.homophily_median,
                     second.minority_share]).all()
    assert second.strength_mean == 0 and second.focal_polarization == 0 and second.Hpers_mean == pytest.approx(0.5)
    assert np.isnan(agents["homophily"][1]).all() and (agents["strength"][1] == 0).all()


def test_the_batched_measures_equal_the_single_state_measures_on_random_networks():
    rng = np.random.default_rng(1)
    steps, n, m = 4, 12, 4
    a = rng.random((steps, n, n)) * (rng.random((steps, n, n)) < 0.4)
    a = np.triu(a, 1) + np.triu(a, 1).transpose(0, 2, 1)
    x = rng.uniform(-1, 1, (steps, n))
    beliefs = rng.uniform(-1, 1, (steps, n, m))
    edges = rng.uniform(-1, 1, (steps, n, m * (m - 1) // 2))
    frame, agents = trajectories.step_measures(a, x, beliefs, edges, rng.random((steps, n)))

    for k in range(steps):
        assert frame.assort[k] == pytest.approx(measures.weighted_assortativity(a[k], x[k]))
        assert frame.cross_share[k] == pytest.approx(measures._net_stats(a[k], x[k], "t")["cross_share_t"])
        np.testing.assert_allclose(agents["homophily"][k], measures.local_homophily(a[k], x[k]))
        np.testing.assert_allclose(agents["strength"][k], measures.strength(a[k]))
        np.testing.assert_allclose(agents["frustration"][k], measures.belief_frustration(edges[k], beliefs[k]))


def test_the_expensive_steps_are_every_fifth_and_the_three_windows():
    steps = trajectories.expensive_steps(range(T + 1))

    assert steps == sorted({*range(0, T + 1, 5), *range(91, 101), *range(141, 151), *range(191, 201)})
    assert {0, 5, 90, 91, 100, 141, 150, 191, 200} <= set(steps) and 92 in steps and 101 not in steps and 151 not in steps
    assert trajectories.expensive_steps(range(11), every=4, windows=((9, 10),)) == [0, 4, 8, 9, 10]


# The per-run trajectory

@pytest.fixture(scope="module")
def run(adaptive_dirs):
    main, _ = adaptive_dirs
    return trajectories.run_trajectory(detailed_row(main, "homophilic", 0), index_folder(main))


def test_the_trajectory_has_a_cheap_row_for_every_step_and_expensive_ones_exactly_at_the_planned_steps(run):
    frame = run.run
    planned = trajectories.expensive_steps(range(T + 1))

    assert frame.t.tolist() == list(range(T + 1))
    assert set(CHEAP) <= set(frame.columns) and set(EXPENSIVE) <= set(frame.columns)
    assert frame[CHEAP[0]].notna().all() and frame.strength_mean.notna().all() and frame.focal_polarization.notna().all()
    assert frame.t[frame.modularity.notna()].tolist() == planned
    assert frame.t[frame.content_excess.notna()].tolist() == planned
    assert frame.t[frame.nmi.notna()].isin(planned).all()


def test_the_trajectory_values_are_the_measures_of_the_files_at_that_step(adaptive_dirs, run):
    main, _ = adaptive_dirs
    row = detailed_row(main, "homophilic", 0)
    csv = pd.read_csv(row["path"])
    step = csv[csv.t == 100].sort_values("id")
    with np.load(row["path"].with_suffix(".npz")) as z:
        a = z["adjacency"][list(z["times"]).index(100)]
    x = step.x_focal.to_numpy()
    beliefs = step[[str(m) for m in range(5)]].to_numpy()
    edges = step[[c for c in step.columns if c.startswith("w") and c[1:].isdigit()]].to_numpy()
    at = run.run.set_index("t").loc[100]

    assert at.cross_share == pytest.approx(measures._net_stats(a, x, "t")["cross_share_t"])
    assert at.focal_polarization == pytest.approx(np.std(x)) and at.Hpers_mean == pytest.approx(step.Hpers.mean())
    expected = measures.sorting_measures(a, x, beliefs, edges)
    for name in ("modularity", "nmi", "content_sim", "structure_sim", "assort_excess", "content_excess"):
        assert at[name] == pytest.approx(expected[name], nan_ok=True)


def test_per_agent_trajectories_cover_every_agent_and_step(run):
    agents = run.agents

    assert len(agents) == (T + 1) * N and set(agents.id) == set(range(N)) and set(agents.t) == set(range(T + 1))
    assert not agents.duplicated(["t", "id"]).any()
    assert {"x", "homophily", "strength", "frustration"} <= set(agents.columns)
    assert agents.x.notna().all() and agents.strength.ge(0).all() and agents.homophily.dropna().between(0, 1).all()


def test_a_static_detailed_run_has_the_real_constant_network(adaptive_dirs):
    main, _ = adaptive_dirs
    static = trajectories.run_trajectory(detailed_row(main, "static", 0), index_folder(main))
    adaptive_run = trajectories.run_trajectory(detailed_row(main, "homophilic", 0), index_folder(main))

    assert static.run.strength_mean.nunique() == 1  # the network never changes
    at0 = lambda r: r.run.set_index("t").strength_mean.loc[0]  # noqa: E731
    assert at0(static) == pytest.approx(at0(adaptive_run))  # the same t = 0 network (same seed, same setup)
    assert static.run.modularity.notna().sum() == adaptive_run.run.modularity.notna().sum()
    assert static.run.cross_share.notna().all()


# The cache

def test_a_second_call_reads_the_cache_and_a_changed_setting_or_file_recomputes(adaptive_dirs, tmp_path, monkeypatch):
    main, _ = adaptive_dirs
    work = tmp_path / "main"
    shutil.copytree(main, work)
    row = detailed_row(work, "strength", 1)
    index = index_folder(work)
    calls = []
    real = trajectories._compute

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(trajectories, "_compute", counting)
    cache = tmp_path / "cache"
    first = trajectories.run_trajectory(row, index, cache_dir=cache)
    second = trajectories.run_trajectory(row, index, cache_dir=cache)
    assert len(calls) == 1 and list(cache.rglob("*.pkl"))
    pd.testing.assert_frame_equal(first.run, second.run)
    pd.testing.assert_frame_equal(first.agents, second.agents)

    trajectories.run_trajectory(row, index, cache_dir=cache, settings=trajectories.TrajectorySettings(every=10))
    assert len(calls) == 2  # other measure settings
    trajectories.run_trajectory(row, index, cache_dir=cache, settings=trajectories.TrajectorySettings(every=10))
    assert len(calls) == 2  # ... which are cached in turn

    os.utime(row["path"], ns=(1_000_000_000, 1_000_000_000))  # the file changed (mtime)
    trajectories.run_trajectory(row, index, cache_dir=cache)
    assert len(calls) == 3
    assert not list(work.rglob("*.pkl")) and not list(main.rglob("*.pkl"))  # nothing is written next to the runs


# adaptive_trajectories

def test_the_trajectories_of_a_folder_are_one_frame_per_detailed_run_with_the_variants(trajs):
    counts = trajs.runs.groupby("variant").seed.nunique().to_dict()

    assert counts == DETAILED
    assert len(trajs.runs) == sum(DETAILED.values()) * (T + 1)
    assert len(trajs.agents) == sum(DETAILED.values()) * (T + 1) * N
    assert {"variant", "s", "seed", "file", "t", *CHEAP, *EXPENSIVE} <= set(trajs.runs.columns)
    assert {"variant", "s", "seed", "file", "t", "id", "x", "homophily", "strength", "frustration"} <= set(trajs.agents.columns)


# F1

@pytest.fixture(scope="module")
def f1(adaptive_dirs, tmp_path_factory):
    main, baseline = adaptive_dirs
    return adaptive.adaptive_sorting_over_time(main, baseline=baseline, base=BASE,
                                               cache_dir=tmp_path_factory.mktemp("f1_cache"))


def test_f1_returns_its_means_and_confidence_intervals(f1):
    data = f1.data

    assert isinstance(f1, FigureResult) and f1.name == "adaptive_sorting_over_time" + SUFFIX
    assert {"variant", "s", "measure", "t", "mean", "ci", "n"} <= set(data.columns)
    assert set(data.variant) == set(DETAILED) and set(data.s) == {sim_folder.DETAILED_PRESSURE}
    assert {"cross_share", "assort", "modularity", "nmi", "content_excess", "structure_excess",
            "focal_polarization"} <= set(data.measure)
    homophilic = data[(data.variant == "homophilic") & (data.measure == "cross_share") & (data.t == 100)].iloc[0]
    assert homophilic.n == 3 and homophilic.ci >= 0
    assert data[(data.measure == "modularity")].dropna(subset=["mean"]).t.isin(trajectories.expensive_steps(range(T + 1))).all()


def test_f1_mean_is_the_mean_over_seeds_and_the_ci_is_1_96_standard_errors(f1, trajs):
    values = trajs.runs[(trajs.runs.variant == "strength") & (trajs.runs.t == 150)].focal_polarization
    row = f1.data[(f1.data.variant == "strength") & (f1.data.measure == "focal_polarization") & (f1.data.t == 150)].iloc[0]

    assert row["mean"] == pytest.approx(values.mean()) and row.ci == pytest.approx(1.96 * values.sem()) and row.n == 2


def test_f1_draws_one_axis_per_measure_with_the_pressure_shaded(f1):
    axes = [ax for ax in f1.figure.axes if ax.get_label() != "overlay"]

    assert len(axes) == 6
    assert all(any(p.get_alpha() for p in ax.patches) for ax in axes)  # the shaded pressure window


def test_f1_without_detailed_runs_skips_with_a_warning(adaptive_dirs, tmp_path):
    main, baseline = adaptive_dirs
    without = tmp_path / "main"
    shutil.copytree(main, without, ignore=shutil.ignore_patterns("detailed"))
    plain = tmp_path / "baseline"
    shutil.copytree(baseline, plain, ignore=shutil.ignore_patterns("detailed"))

    result, warned = captured(adaptive.adaptive_sorting_over_time, without, baseline=plain, base=BASE)
    assert result is None and len(warned) == 1 and "adaptiveSortingOverTime" in str(warned[0].message)
    assert "detailed" in str(warned[0].message)
    result, warned = captured(adaptive.adaptive_sorting_over_time, main, baseline=baseline, base=Baseline())  # the paper's setup
    assert result is None and warned
    result, warned = captured(adaptive.adaptive_sorting_over_time, main, baseline=baseline, base=BASE, s=16)
    assert result is None and "16" in str(warned[0].message)
    assert captured(adaptive.adaptive_trajectories, without, base=BASE)[0] is None


def test_f1_without_a_baseline_still_runs_on_the_folders_own_detailed_runs(adaptive_dirs, tmp_path):
    main, _ = adaptive_dirs
    result, warned = captured(adaptive.adaptive_sorting_over_time, main, base=BASE, cache_dir=tmp_path)

    assert isinstance(result, FigureResult) and not warned and set(result.data.variant) == set(DETAILED)


# make_all and the CLI

def test_make_all_and_the_cli_make_f1_and_report_it_skipped_without_detailed_runs(adaptive_dirs, tmp_path):
    from anb.analysis.__main__ import main

    main_dir, baseline = adaptive_dirs
    without = tmp_path / "plain"
    shutil.copytree(main_dir, without, ignore=shutil.ignore_patterns("detailed"))
    plain_baseline = tmp_path / "plain_baseline"
    shutil.copytree(baseline, plain_baseline, ignore=shutil.ignore_patterns("detailed"))
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = make_all(main_dir, tmp_path / "out", base=BASE, baseline=baseline, figs=["adaptiveSortingOverTime"])
        code = main([str(main_dir), str(tmp_path / "cli"), "--baseline", str(baseline), "--figs", "adaptiveSortingOverTime",
                     "--base", "link_prob=0.2", "M=5", "N=40"])
        skipped = make_all(without, tmp_path / "skip", base=BASE, baseline=plain_baseline, figs=["adaptiveSortingOverTime"])
        everything = make_all(main_dir, tmp_path / "all", base=BASE, baseline=baseline, tables=False,
                              figs=["adaptiveSortingOverTime", "adaptiveHysteresis"])

    assert report == {"adaptiveSortingOverTime": [tmp_path / "out" / f"adaptive_sorting_over_time{SUFFIX}.png"]}
    assert report["adaptiveSortingOverTime"][0].is_file() and code == 0
    assert (tmp_path / "cli" / f"adaptive_sorting_over_time{SUFFIX}.png").is_file()
    assert skipped["adaptiveSortingOverTime"].startswith("skipped: ") and "detailed" in skipped["adaptiveSortingOverTime"]
    assert list(everything) == ["adaptiveHysteresis", "adaptiveSortingOverTime"]
    assert list((tmp_path / "out" / "cache").rglob("*.pkl"))  # the trajectories are cached with the extracts

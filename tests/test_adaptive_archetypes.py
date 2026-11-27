"""The all-agent extract (ticket 06) and F2, `adaptive_archetypes`: where each response type sits in the network.

Runs are `sim_folder.build_adaptive`'s (setup `ADAPTIVE_ENV`: N = 40, M = 5); a second, tiny folder in the paper's own
setup (`build_paper_adaptive`) serves `base=PAPER`.
"""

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
from anb.analysis import (PAPER, Baseline, FigureNotApplicable, FigureResult, adaptive_runs, extract,  # noqa: E402
                          make_all)
from anb.analysis import adaptive  # noqa: E402
from anb.analysis.adaptive import (belief_frustration, isolated, local_homophily, strength)  # noqa: E402
from anb.analysis.select import CONFIG_FIELDS  # noqa: E402

BASE = Baseline(**sim_folder.ADAPTIVE_ENV)
SUFFIX = BASE.suffix(ignore=CONFIG_FIELDS)
RESPONSES = {"compliant", "resilient", "resistant", "latecompliant", "aligned"}
TIMES = (100, 150, 200)
PER_TIME = ("x", "strength", "homophily", "isolated", "frustration", "frustration_w", "Hpers")
N = sim_folder.ADAPTIVE_ENV["N"]


@pytest.fixture(scope="module")
def extracted(adaptive_dirs):
    main, baseline = adaptive_dirs
    return extract(main), extract(baseline)


@pytest.fixture(scope="module")
def paper_dirs(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("paper_adaptive")
    if os.environ.get("NUMBA_DISABLE_JIT") == "1":  # the runs are built with the JIT on, as `adaptive_dirs`
        env = {k: v for k, v in os.environ.items() if k != "NUMBA_DISABLE_JIT"}
        subprocess.run([sys.executable, sim_folder.__file__, str(out_dir), "paper"], env=env, check=True)
    else:
        sim_folder.build_paper_adaptive(out_dir)
    return out_dir / "main", out_dir / "baseline"


def captured(func, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = func(*args, **kwargs)
    return result, [w for w in caught if issubclass(w.category, FigureNotApplicable)]


# The agent frame

@pytest.mark.parametrize("which", [0, 1], ids=["adaptive", "static"])
def test_every_agent_of_every_run_is_in_the_frame_with_a_response_type(extracted, which):
    runs, agents = extracted[which]

    assert len(agents) == len(runs) * N
    assert (agents.groupby("file").size() == N).all() and not agents.duplicated(["file", "id"]).any()
    assert set(agents.resp) <= RESPONSES and "aligned" in set(agents.resp)
    misaligned = agents[agents.resp != "aligned"].groupby("file").size()
    assert (misaligned.reindex(runs.file, fill_value=0).to_numpy() == runs.misaligned.to_numpy()).all()


def test_the_frame_has_the_network_and_belief_network_columns_at_t100_150_and_200(extracted):
    _, agents = extracted[0]

    assert {f"{name}{t}" for name in PER_TIME for t in TIMES} <= set(agents.columns)
    assert agents[[f"{n}{t}" for n in ("strength", "x") for t in TIMES]].notna().all().all()


def test_the_agents_measures_are_those_of_the_snapshots_and_the_csv(adaptive_dirs, extracted):
    main, _ = adaptive_dirs
    runs, agents = extracted[0]
    row = runs[(runs.variant == "strength") & (runs.s == 4) & (runs.seed == 2)].iloc[0]
    csv = pd.read_csv(main / row.file)
    with np.load((main / row.file).with_suffix(".npz")) as z:
        snapshot = dict(zip(map(int, z["times"]), z["adjacency"]))
    mine = agents[agents.file == row.file].sort_values("id")
    edges = [c for c in csv.columns if c.startswith("w") and c[1:].isdigit()]
    beliefs = [c for c in csv.columns if c.isdigit()]
    for t, stored in ((100, 100.0), (150, 145.5), (200, 200.0)):  # t = 150's beliefs are the window mean 141-150
        rows = csv[csv.t == stored].sort_values("id")
        x, a = rows.x_focal.to_numpy(), snapshot[t]
        np.testing.assert_allclose(mine[f"x{t}"], x)
        np.testing.assert_allclose(mine[f"strength{t}"], strength(a))
        np.testing.assert_allclose(mine[f"homophily{t}"], local_homophily(a, x))
        assert (mine[f"isolated{t}"].to_numpy() == isolated(a)).all()
        np.testing.assert_allclose(mine[f"frustration{t}"], belief_frustration(rows[edges].to_numpy(), rows[beliefs].to_numpy()))
        np.testing.assert_allclose(mine[f"frustration_w{t}"], belief_frustration(
            rows[edges].to_numpy(), rows[beliefs].to_numpy(), weighted=True))
        np.testing.assert_allclose(mine[f"Hpers{t}"], rows.Hpers.to_numpy())
    assert mine.x100.to_numpy() == pytest.approx(mine.x100)  # the old columns are still there
    assert mine.cross_share100.notna().any() and np.isfinite(mine.field100).all()


def test_a_static_runs_agents_get_the_measures_of_its_real_network(adaptive_dirs, extracted):
    _, baseline = adaptive_dirs
    runs, agents = extracted[1]
    row = runs[(runs.s == 4) & (runs.seed == 1) & (runs.eps == 1)].iloc[0]
    mine = agents[agents.file == row.file].sort_values("id")

    # the network never changes, so the strength is the degree at every time
    n_nbs = pd.read_csv(baseline / row.file).query("t == 100").sort_values("id").n_nbs.to_numpy()
    for t in TIMES:
        np.testing.assert_allclose(mine[f"strength{t}"], n_nbs)
    assert mine.homophily100.notna().any()


def test_the_response_type_is_the_paper_definition_from_the_window_means(adaptive_dirs, extracted):
    main, _ = adaptive_dirs
    runs, agents = extracted[0]
    row = runs[(runs.misaligned > 0)].iloc[0]
    before = pd.read_csv(main / row.file).query("t == 95.5").sort_values("id")
    types = ["compliant", "resilient", "resistant", "latecompliant"]
    expected = np.select([before[t] == 1 for t in types], types, "aligned")

    assert agents[agents.file == row.file].sort_values("id").resp.tolist() == expected.tolist()


@pytest.mark.parametrize("old", [1, 2])
def test_a_cache_of_an_older_version_is_not_reused(adaptive_dirs, tmp_path, monkeypatch, old):
    main, _ = adaptive_dirs
    folder = tmp_path / "runs"
    folder.mkdir()
    for path in sorted(main.glob("*seed[01]_*")):
        if "ext_strength4" in path.name and "_split" not in path.name:
            (folder / path.name).write_bytes(path.read_bytes())
    calls = []
    real = adaptive._extract_run
    monkeypatch.setattr(adaptive, "_extract_run", lambda *args, **kw: calls.append(args[0]) or real(*args, **kw))
    cache = tmp_path / "cache"
    with monkeypatch.context() as earlier:  # write the cache as the extract of that version did, for the same files
        earlier.setattr(sys.modules["anb.analysis.adaptive.extract"], "CACHE_VERSION", old)
        extract(folder, cache_dir=cache)
    n = len(calls)
    calls.clear()

    fresh = extract(folder, cache_dir=cache)

    assert adaptive.CACHE_VERSION == 4 and n > 0
    assert len(calls) == n  # the old cache was ignored: every run is read again
    assert "frustration100" in fresh.agents.columns
    extract(folder, cache_dir=cache)
    assert len(calls) == n  # and the new one is reused


# The tertiles

def test_tertiles_are_within_each_variant_and_cell_at_t100(adaptive_dirs):
    main, baseline = adaptive_dirs
    _, agents = adaptive_runs(main, baseline=baseline, base=BASE)

    assert {"frustration_tertile100", "Hpers_tertile100", "cell"} <= set(agents.columns)
    for (variant, cell), group in agents.groupby(["variant", "cell"]):
        for column in ("frustration", "Hpers"):
            labels = group[f"{column}_tertile100"]
            assert set(labels.dropna()) <= {"low", "mid", "high"}
            # the lowest value of the group is in the lowest third, the highest in the highest (ties share a label)
            assert labels[group[f"{column}100"].idxmin()] == "low" and labels[group[f"{column}100"].idxmax()] in (
                "high", "mid")  # a group whose values are mostly tied can have no third high


def test_the_tertile_of_an_agent_does_not_depend_on_the_other_variants(adaptive_dirs):
    main, baseline = adaptive_dirs
    _, agents = adaptive_runs(main, baseline=baseline, base=BASE)
    one = agents[agents.variant == "strength"]

    expected = adaptive.tertiles(one.Hpers100.to_numpy())
    assert one.Hpers_tertile100.tolist() == expected.tolist()


# The old items still see only the misaligned agents

def test_the_social_pull_still_has_only_the_misaligned_agents(adaptive_dirs):
    main, baseline = adaptive_dirs
    _, agents = adaptive_runs(main, baseline=baseline, base=BASE)
    result = adaptive.adaptive_pull(main, baseline=baseline, base=BASE)
    pull = result.data[result.data.panel == "pull"]
    cell = adaptive._base_cell(agents, BASE)
    lowest = cell[(cell.s == cell.groupby("variant").s.transform(lambda s: s[s > 0].min()))
                  & (cell.resp != "aligned") & np.isfinite(cell.field100)]

    assert len(pull) == len(lowest) > 0
    assert set(pull.s) == {2}


# F2: adaptive_archetypes

@pytest.fixture(scope="module")
def archetypes(adaptive_dirs):
    main, baseline = adaptive_dirs
    return adaptive.adaptive_archetypes(main, baseline=baseline, base=BASE)


def test_the_archetype_figure_is_a_figure_result_of_per_run_means(archetypes, adaptive_dirs):
    main, baseline = adaptive_dirs
    _, agents = adaptive_runs(main, baseline=baseline, base=BASE)
    data = archetypes.data

    assert isinstance(archetypes, FigureResult) and archetypes.name == "adaptive_archetypes" + SUFFIX
    assert {"variant", "cell", "file", "s", "seed", "resp", "measure", "value", "n_agents"} <= set(data.columns)
    assert set(data.measure) == {"homophily", "strength", "Hpers", "frustration"} and set(data.resp) <= RESPONSES
    assert set(data.s) == {2}  # each variant's lowest pressure above 0: the response types need one
    assert set(data.variant) == {"static", *sim_folder.ADAPTIVE_VARIANTS}
    assert len(archetypes.figure.axes) >= 4
    one = data[(data.variant == "strength") & (data.seed == 2) & (data.resp == "resistant")
               & (data.measure == "homophily")].iloc[0]
    mine = agents[(agents.file == one.file) & (agents.resp == "resistant")]
    assert one.value == pytest.approx(mine.homophily100.mean()) and one.n_agents == len(mine)


def test_the_archetype_data_has_a_row_per_run_response_and_measure_with_agents(archetypes, adaptive_dirs):
    data = archetypes.data

    assert not data.duplicated(["file", "resp", "measure"]).any()
    assert (data.n_agents > 0).all()
    runs = data.groupby("variant").file.nunique()
    assert (runs == len(sim_folder.ADAPTIVE_SEEDS)).all()  # every run of the lowest pressure is in
    assert (data[data.resp == "aligned"].groupby("file").n_agents.first() > 0).all()


def test_the_archetypes_run_for_the_paper_base(paper_dirs):
    main, baseline = paper_dirs
    paper = adaptive.adaptive_archetypes(main, baseline=baseline)  # base=PAPER

    assert isinstance(paper, FigureResult) and paper.name == "adaptive_archetypes"  # the paper's setup adds no suffix
    assert set(paper.data.variant) == {"static", "homophilic"} and paper.data.s.eq(2).all()
    assert paper.data.groupby("variant").file.nunique().eq(6).all()


def test_the_other_base_gets_its_own_suffix(adaptive_dirs):
    main, baseline = adaptive_dirs
    assert captured(adaptive.adaptive_archetypes, main, baseline=baseline, base=BASE.config("staticlow"))[0] is None
    assert adaptive._name("adaptive_archetypes", Baseline(mu=0.005)).endswith("_mu0.005")


def test_the_archetypes_skip_with_a_warning_when_their_runs_are_missing(adaptive_dirs):
    main, baseline = adaptive_dirs
    result, warned = captured(adaptive.adaptive_archetypes, main, base=BASE)
    assert result is None and "baseline" in str(warned[0].message) and "adaptiveArchetypes" in str(warned[0].message)
    result, warned = captured(adaptive.adaptive_archetypes, baseline, baseline=baseline, base=BASE)
    assert result is None and "adaptive" in str(warned[0].message)
    result, warned = captured(adaptive.adaptive_archetypes, main, baseline=baseline, base=PAPER)
    assert result is None and warned  # the setup of the paper isn't in the fixture


# F2's tests: one number per run through `compare`

def runs_of(variant, values, resp="resistant", measure="homophily"):
    return pd.DataFrame({"variant": variant, "cell": "μ=0", "file": [f"{variant}{i}" for i in range(len(values))],
                         "s": 2, "seed": range(len(values)), "resp": resp, "measure": measure, "value": values,
                         "n_agents": 5})


def test_the_archetype_comparisons_test_each_variant_against_static_per_response_and_measure():
    data = pd.concat([runs_of("static", [0.50, 0.52, 0.54, 0.56, 0.58, 0.60]),
                      runs_of("homophilic", [0.90, 0.92, 0.94, 0.96, 0.98, 1.0]),
                      runs_of("homophilic", [0.5] * 6, measure="strength"),
                      runs_of("static", [0.5] * 6, measure="strength"),
                      runs_of("homophilic", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], resp="aligned"),
                      runs_of("static", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], resp="aligned")])

    tests = adaptive.archetype_comparisons(data)

    assert set(tests.comparison) == {"homophilic vs static"} and set(tests.measure) == {"homophily", "strength"}
    big = tests[(tests.measure == "homophily") & (tests.resp == "resistant")].iloc[0]
    assert big.cliffs_delta == pytest.approx(1.0) and big.p < 0.01 and big.n_a == big.n_b == 6
    same = tests[(tests.measure == "homophily") & (tests.resp == "aligned")].iloc[0]
    assert same.cliffs_delta == 0 and same.p == 1.0
    assert (tests.p_holm >= tests.p).all()
    assert {"a", "b", "cell", "resp", "mean_a", "mean_b", "p_holm"} <= set(tests.columns)


def test_the_archetype_comparisons_skip_responses_with_too_few_runs():
    data = pd.concat([runs_of("static", [0.5, 0.6]), runs_of("homophilic", [0.7, 0.8])])

    assert adaptive.archetype_comparisons(data).empty


# make_all and the CLI

def test_make_all_and_the_cli_make_the_archetypes_next_to_the_other_adaptive_items(adaptive_dirs, tmp_path):
    import contextlib
    import io

    from anb.analysis.__main__ import main

    main_dir, baseline = adaptive_dirs
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = make_all(main_dir, tmp_path / "out", base=BASE, baseline=baseline, figs=["adaptiveArchetypes"])
        code = main([str(main_dir), str(tmp_path / "cli"), "--baseline", str(baseline), "--figs", "adaptiveArchetypes",
                     "--base", "link_prob=0.2", "M=5", "N=40"])
        everything = make_all(main_dir, tmp_path / "all", base=BASE, baseline=baseline, tables=False,
                              figs=["adaptivePull", "adaptiveArchetypes", "adaptiveResponses"])

    assert report == {"adaptiveArchetypes": [tmp_path / "out" / f"adaptive_archetypes{SUFFIX}.png"]}
    assert report["adaptiveArchetypes"][0].is_file() and code == 0
    assert (tmp_path / "cli" / f"adaptive_archetypes{SUFFIX}.png").is_file()
    assert list(everything) == ["adaptiveResponses", "adaptivePull", "adaptiveArchetypes"]  # after the existing ones


def test_make_all_without_a_baseline_reports_the_archetypes_as_skipped(adaptive_dirs, tmp_path):
    main_dir, _ = adaptive_dirs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = make_all(main_dir, tmp_path / "out", base=BASE, figs=["adaptiveArchetypes"])

    assert report["adaptiveArchetypes"].startswith("skipped: ") and "baseline" in report["adaptiveArchetypes"]


# The comparisons ignore the pressure, so the variants must be cut at the same one

@pytest.fixture
def lacking_pressure_two(adaptive_dirs, tmp_path):
    from anb.analysis import variant_label
    from anb.io import parse_filename
    main, baseline = adaptive_dirs
    folder = tmp_path / "lacking2"
    folder.mkdir()
    for path in main.iterdir():
        if path.suffix in (".csv", ".npz"):
            cell = parse_filename(path.with_suffix(".csv"))[0]
            if cell["ext_strength"] == 2 and variant_label(cell) == "strength":
                continue
        (folder / path.name).symlink_to(path)
    return folder, baseline


def test_archetypes_and_coherence_cut_every_variant_at_one_shared_pressure(lacking_pressure_two):
    folder, baseline = lacking_pressure_two
    for result in (adaptive.adaptive_archetypes(folder, baseline=baseline, base=BASE),
                   adaptive.adaptive_coherence(folder, baseline=baseline, base=BASE)):
        data = result.data
        assert "strength" in set(data.variant)
        assert set(data.s) == {4}  # strength lacks 2; all variants are compared at 4, not at their own lowest

"""`anb.analysis.adaptive`: variant labels, the cached extract, the state table, the flags, `compare` and the figures.

The runs are `sim_folder.build_adaptive`'s: adaptive-network variants in one folder, their static baseline in another
(setup `ADAPTIVE_ENV`: link_prob 0.2, M = 5, N = 40). Hand-written run files (`write_static_run`) give constructed
runs for the consensus and unsettled flags.
"""

import contextlib
import io
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy.stats import mannwhitneyu

matplotlib.use("Agg")

import sim_folder  # noqa: E402
from anb.analysis import (Baseline, FigureNotApplicable, FigureResult, extract, flag_runs, index_folder, make_all,  # noqa: E402
                          variant_label)
from anb.analysis import adaptive  # noqa: E402
from anb.analysis.select import CONFIG_FIELDS  # noqa: E402
from anb.analysis.adaptive.static_network import rebuild_adjacency  # noqa: E402
from anb.io import ADAPTIVE_DEFAULTS, legacy_filename  # noqa: E402

BASE = Baseline(**sim_folder.ADAPTIVE_ENV)
SUFFIX = BASE.suffix(ignore=CONFIG_FIELDS)
ADAPTIVE_ITEMS = ["adaptiveResponses", "adaptivePull", "adaptiveState", "adaptiveResponseTable"]
LABELS = ["static", *sim_folder.ADAPTIVE_VARIANTS]
BN = dict(init_w=0.2, beta=3.0, rho=0.33, eps=1.0, mu=0.0, fixedBNat100=False, lam=0.0, n_events=1,
          **sim_folder.ADAPTIVE_ENV)


# Labels

ON = dict(phi=0.05)


@pytest.mark.parametrize("params, label", [
    ({}, "static"),
    (dict(phi=0.0), "static"),
    (dict(phi=0.0, budget="strength", null=True, tolerance=0.3), "static"),
    (ON, "homophilic"),
    (dict(ON, budget="none"), "homophilic"),
    (dict(ON, budget="strength"), "strength"),
    (dict(ON, budget="strength", null=True), "strength·null"),
    (dict(ON, null=True), "homophilic·null"),
    (dict(ON, budget="split", tolerance=0.3), "split·tol0.3"),
    (dict(ON, budget="split", tolerance=0.3, null=True), "split·tol0.3·null"),
    (dict(ON, tolerance=0.1), "homophilic·tol0.1"),
    (dict(ON, budget="strength", tolerance=0.3), "strength·tol0.3"),
    (dict(ON, budget="strength", tolerance=0.3, null=True), "strength·tol0.3·null"),
    (dict(ON, tolerance=0.0), "homophilic·tol0"),
    (dict(ON, floor=0.2), "homophilic·floor0.2"),
    (dict(ON, budget="strength", floor=0.2), "strength·floor0.2"),
    (dict(ON, cost=0.05), "homophilic·cost0.05"),
    (dict(ON, w_min=0.0), "homophilic·wmin0"),
    (dict(ON, w_min=-np.inf), "homophilic·wmin-inf"),
    (dict(ON, w_min=0.02), "homophilic·wmin0.02"),
    (dict(ON, budget="strength", tolerance=0.3, floor=0.2, cost=0.05, null=True),
     "strength·tol0.3·floor0.2·cost0.05·null"),
    (dict(phi=0.1), "homophilic·phi0.1"),
    (dict(ON, d=0.3, sigma=0.2, K=3, q=0.8), "homophilic·d0.3·sig0.2·K3·q0.8"),
    (dict(ON, discovery="dense", rewire_until=101), "homophilic·dense·rewire101"),
    (dict(ON, budget="split", tolerance=0.3, d=0.3, null=True), "split·tol0.3·d0.3·null"),
])
def test_variant_label_is_derived_from_the_parameters(params, label):
    assert variant_label(params) == label


@pytest.mark.parametrize("absent", [{}, dict(tolerance=None), dict(tolerance=np.nan), dict(floor=0.0, cost=0.0)])
def test_variant_label_reads_the_new_parameters_with_defaults_when_absent(absent):
    # before and after the `tolerance`, `floor` and `cost` parameters existed in `anb.io`, an index row without them
    assert variant_label({**ON, **absent}) == "homophilic"


def test_variant_label_reads_a_row_of_the_index(adaptive_dirs):
    main, baseline = adaptive_dirs
    labels = {variant_label(row) for _, row in index_folder(main).iterrows()}
    static = {variant_label(row) for _, row in index_folder(baseline).iterrows()}

    assert labels == {*sim_folder.ADAPTIVE_VARIANTS, "static"}  # main also has the detailed static runs
    assert static == {"static"}


def test_variant_label_of_every_default_parameter_set_is_homophilic():
    assert variant_label(dict(ADAPTIVE_DEFAULTS)) == "homophilic"


# Selecting by the newer adaptive parameters

def named_runs(folder, **adaptive_params):
    from anb.io import legacy_filename
    folder.mkdir(exist_ok=True)
    for seed in (0, 1):
        name = legacy_filename({**BN, **adaptive_params, "ext_strength": 2, "seed": seed}, False)
        (folder / f"{name}.csv").write_text("t\n")


@pytest.fixture
def pooled(tmp_path):
    folder = tmp_path / "pooled"
    for params in (dict(), dict(floor=0.2), dict(cost=0.05), dict(tolerance=0.3), dict(tolerance=0.0)):
        named_runs(folder, phi=0.05, **params)
    return index_folder(folder)


@pytest.mark.parametrize("fields, expected", [
    (dict(), dict()),
    (dict(floor=0.2), dict(floor=0.2)),
    (dict(cost=0.05), dict(cost=0.05)),
    (dict(tolerance=0.3), dict(tolerance=0.3)),
    (dict(tolerance=0.0), dict(tolerance=0.0)),
])
def test_runs_select_on_tolerance_floor_and_cost_and_the_defaults_select_the_default_runs(pooled, fields, expected):
    from anb.analysis import runs

    found = runs(pooled, Baseline(**sim_folder.ADAPTIVE_ENV, phi=0.05, **fields))

    assert len(found) == 2  # one cell's two seeds, not the pooled ten
    for name, default in dict(tolerance=None, floor=0.0, cost=0.0).items():
        want = expected.get(name, default)
        column = found[name]
        assert column.isna().all() if want is None else np.isclose(column.astype(float), want).all()


def test_the_baseline_suffix_names_tolerance_floor_and_cost():
    base = Baseline(phi=0.05, tolerance=0.3, floor=0.2, cost=0.05)

    assert base.adaptive_suffix().endswith("_tol0.30_floor0.20_cost0.050")


# The extract and its cache

@pytest.fixture(scope="module")
def extracted(adaptive_dirs):
    main, baseline = adaptive_dirs
    return extract(main), extract(baseline)


def test_extract_has_one_row_per_ensemble_run_with_its_label(extracted):
    runs, agents = extracted[0]
    n = len(sim_folder.ADAPTIVE_PRESSURES) * len(sim_folder.ADAPTIVE_SEEDS)

    assert len(runs) == len(sim_folder.ADAPTIVE_VARIANTS) * n
    assert set(runs.variant) == set(sim_folder.ADAPTIVE_VARIANTS)
    assert runs.groupby("variant").size().eq(n).all()
    assert {"s", "seed", "init_w", "eps", "mu", "fixedBNat100", "M", "N", "file"} <= set(runs.columns)
    assert set(agents.variant) <= set(runs.variant) and {"id", "field100", "cross_share100", "resp", "s"} <= set(agents)


def test_static_runs_are_labelled_static(extracted):
    runs, _ = extracted[1]

    assert set(runs.variant) == {"static"} and len(runs) == 2 * 3 * 6


def test_extract_reads_the_snapshots_and_the_beliefs(adaptive_dirs, extracted):
    main, _ = adaptive_dirs
    runs, _ = extracted[0]
    row = runs[(runs.variant == "strength") & (runs.s == 4) & (runs.seed == 2)].iloc[0]
    csv = pd.read_csv(main / row.file)
    x = csv[csv.t == 100].sort_values("id").x_focal.to_numpy()
    with np.load((main / row.file).with_suffix(".npz")) as z:
        a = z["adjacency"][list(z["times"]).index(100)]
    opposite = np.sign(x)[:, None] * np.sign(x)[None, :] < 0

    assert row.cross_share_100 == pytest.approx((a * opposite).sum() / a.sum())
    assert row.strength_100 == pytest.approx(a.sum(1).mean())
    assert row.density_100 == pytest.approx((a > 0).sum() / (len(x) * (len(x) - 1)))
    assert row.maxw_all >= a.max()
    assert row.consensus_100 == pytest.approx(max(np.mean(x > 0), np.mean(x < 0)))
    assert row.extreme_100 == pytest.approx(np.mean(np.abs(x) >= 0.9))
    assert row.Hsoc_100 == pytest.approx(csv[csv.t == 100].Hsoc.mean())


def test_static_runs_get_the_network_numbers_of_their_real_network(adaptive_dirs, extracted):
    _, baseline = adaptive_dirs
    runs, agents = extracted[1]
    row = runs[(runs.s == 4) & (runs.seed == 1) & (runs.eps == 1)].iloc[0]
    csv = pd.read_csv(baseline / row.file)
    at100 = csv[csv.t == 100].sort_values("id")
    # the run's own ER network: rebuilt from the seed, as the testbed builds it (its degrees are the CSV's n_nbs)
    model = sim_folder.adaptive_testbed("adaptive", 4).spec.build(np.random.default_rng(int(row.seed)))
    a = model.network.adjacency
    x = at100.x_focal.to_numpy()

    assert at100.n_nbs.to_numpy() == pytest.approx(a.sum(1))
    assert row.strength_100 == pytest.approx(at100.n_nbs.mean())
    assert row.density_100 == pytest.approx(at100.n_nbs.mean() / (len(at100) - 1))
    assert row.maxw_all == 1.0 and row.components_100 >= 1 and np.isfinite(row.assort_100)
    mine = agents[agents.file == row.file]
    expected = (1 / 3) * (a @ x)  # field = rho * sum_k A_ik x_k, also for x_i = 0 (the Hsoc rebuild gave NaN there)
    assert (np.abs(expected) > 1e-6).any()
    assert mine.field100.to_numpy() == pytest.approx(expected[mine.id.astype(int).to_numpy()])


def test_hsoc_no_longer_changes_the_extract_but_is_still_validated(adaptive_dirs):
    _, baseline = adaptive_dirs
    summed, averaged = extract(baseline), extract(baseline, hsoc="mean")

    pd.testing.assert_frame_equal(summed.agents, averaged.agents)
    with pytest.raises(ValueError, match="hsoc"):
        extract(baseline, hsoc="median")


def test_extract_cache_is_reused_and_invalidated_after_a_file_changes(adaptive_dirs, tmp_path, monkeypatch):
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

    first = extract(folder, cache_dir=cache)
    n_first = len(calls)
    second = extract(folder, cache_dir=cache)

    assert n_first == len(first.runs) > 0 and len(calls) == n_first  # nothing recomputed
    pd.testing.assert_frame_equal(first.runs, second.runs)
    pd.testing.assert_frame_equal(first.agents, second.agents)
    assert list(cache.iterdir())

    victim = next(folder.glob("*.csv"))
    victim.write_text(victim.read_text() + "\n")  # a different size and mtime
    extract(folder, cache_dir=cache)
    assert len(calls) == 2 * n_first  # the folder's fingerprint changed: everything is read again

    extract(folder, cache_dir=cache)
    assert len(calls) == 2 * n_first
    extract(folder, cache_dir=cache, hsoc="mean")  # a different way of reading is a different extract
    assert len(calls) == 3 * n_first


def test_extract_without_a_cache_dir_writes_nothing(adaptive_dirs, tmp_path, monkeypatch):
    main, _ = adaptive_dirs
    monkeypatch.chdir(tmp_path)
    extract(adaptive_dirs[1])

    assert list(tmp_path.iterdir()) == []


# Constructed runs: the flags

def write_static_run(folder, seed, x100, x95=None, s=0):
    """A static ensemble run of 20 agents with the given focal beliefs at t = 100 (and the window mean at t = 95.5)."""
    n = len(x100)
    x95 = x100 if x95 is None else x95
    params = {**BN, "N": n, "ext_strength": s, "seed": seed}
    degree = rebuild_adjacency({**params, "tau": 1}).sum(1)  # the run's n_nbs must be its seed's network (checked)
    rows = []
    m = BN["M"]
    edges = {f"w{i}{j}": 0.1 for i in range(m) for j in range(i + 1, m)}
    for t, x in ((0.0, x100), (95.5, x95), (100.0, x100), (145.5, x100), (200.0, x100)):
        for i in range(n):
            beliefs = {str(k): x[i] if k == 0 else 0.5 for k in range(m)}
            rows.append(dict(t=t, id=float(i), n_nbs=degree[i], Hsoc=-0.1 * x[i], Hpers=0.0, Hpersfoc=0.0, x_focal=x[i],
                             **beliefs, **edges, compliant=0, resilient=0,
                             resistant=int(t == 95.5 and x[i] < 0 and s > 0), latecompliant=0, persistPos=0,
                             nonpersistPos=0))
    folder.mkdir(exist_ok=True)
    name = legacy_filename(params, False)
    pd.DataFrame(rows).to_csv(folder / f"{name}.csv")


@pytest.fixture
def constructed(tmp_path):
    n = 20
    folder = tmp_path / "constructed"
    mixed = np.r_[np.full(10, 1.0), np.full(10, -1.0)]
    write_static_run(folder, 0, np.full(n, 1.0))                                  # everyone agrees: consensus
    write_static_run(folder, 1, np.r_[np.full(19, 1.0), -1.0])                    # 19 of 20 = 0.95: consensus
    write_static_run(folder, 2, np.r_[np.full(18, 1.0), -1.0, -1.0])              # 0.9: not
    write_static_run(folder, 3, mixed)                                            # settled, no consensus
    write_static_run(folder, 4, mixed, x95=np.r_[np.full(9, 1.0), -0.2, np.full(10, -1.0)])  # one agent's sign flipped
    return extract(folder).runs.set_index("seed")


def test_consensus_is_the_focal_majority_share_at_t100_against_a_threshold(constructed):
    flagged = flag_runs(constructed).set_index(constructed.index)

    assert flagged.consensus.to_dict() == {0: True, 1: True, 2: False, 3: False, 4: False}
    assert flag_runs(constructed, consensus=0.9).consensus.tolist() == [True, True, True, False, False]


def test_unsettled_is_a_focal_sign_that_changes_between_the_window_and_t100(constructed):
    assert constructed.unsettled_agents.to_dict() == {0: 0, 1: 0, 2: 0, 3: 0, 4: 1}
    flagged = flag_runs(constructed)

    assert flagged.unsettled.tolist() == [False, False, False, False, True]
    assert flag_runs(constructed, unsettled=2).unsettled.tolist() == [False] * 5


def test_flagged_runs_have_no_shares_and_the_other_runs_do(constructed):
    runs = constructed.reset_index().assign(compliant=1, resilient=1, resistant=2, misaligned=4)
    flagged = flag_runs(runs)

    assert flagged.compliant_sh.isna().tolist() == [True, True, False, False, True]
    assert flagged.resistant_sh.dropna().tolist() == [0.5, 0.5]
    assert flagged.resilient_sh.notna().sum() == 2
    assert flagged.changed_sh.dropna().tolist() == [0.5, 0.5]
    assert not flag_runs(runs.assign(misaligned=0)).resistant_sh.notna().any()  # no misaligned agent, no share


# The adaptive runs, applicability

def captured(func, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = func(*args, **kwargs)
    return result, [w for w in caught if issubclass(w.category, FigureNotApplicable)]


def test_without_a_baseline_the_adaptive_items_are_not_applicable(adaptive_dirs):
    main, _ = adaptive_dirs
    for func in (adaptive.adaptive_state, adaptive.adaptive_response_table, adaptive.adaptive_responses,
                 adaptive.adaptive_pull):
        result, warned = captured(func, main, base=BASE)
        assert result is None and "baseline" in str(warned[0].message), func.__name__


def test_a_folder_without_adaptive_runs_is_not_applicable(sim_dir, adaptive_dirs):
    result, warned = captured(adaptive.adaptive_runs, sim_dir, baseline=adaptive_dirs[1], base=BASE)

    assert result is None and "adaptive" in str(warned[0].message)


def test_a_baseline_without_static_runs_is_not_applicable(adaptive_dirs):
    main, _ = adaptive_dirs
    result, warned = captured(adaptive.adaptive_runs, main, baseline=main, base=BASE)

    assert result is None and "static" in str(warned[0].message)


def test_adaptive_runs_joins_both_folders_for_the_base(adaptive_dirs):
    main, baseline = adaptive_dirs
    runs, agents = adaptive.adaptive_runs(main, baseline=baseline, base=BASE)

    assert set(runs.variant) == set(LABELS)
    assert {"cell", "consensus", "unsettled", "compliant_sh", "resistant_sh"} <= set(runs.columns)
    assert set(agents.variant) <= set(LABELS)
    other, warned = captured(adaptive.adaptive_runs, main, baseline=baseline, base=Baseline(M=7, **{
        k: v for k, v in sim_folder.ADAPTIVE_ENV.items() if k != "M"}))
    assert other is None and warned  # nothing of that setup


# The state table

def test_state_table_has_a_column_per_variant_and_the_paper_statistics(adaptive_dirs):
    main, baseline = adaptive_dirs
    table = adaptive.adaptive_state(main, baseline=baseline, base=BASE)
    data = table.data

    assert table.name == "adaptive_state" + SUFFIX
    assert list(data.index) == ["static", "homophilic", "homophilic·rewire100", "strength", "strength·null", "strength·wmin0.2"]
    for column in ("cross_share_100", "strength_100", "density_100", "components_100", "assort_100", "extreme_100",
                   "consensus_100", "Hsoc_100", "maxw_all"):
        assert (column, "mean") in data.columns and (column, "sd") in data.columns
    assert data[("strength_100", "mean")].notna().all()
    assert data[("components_100", "mean")].notna().all()  # static runs too: their real network
    assert r"\begin{tabular}" in table and r"$\cdot$" in table and "·" not in table


def test_state_table_is_taken_at_the_lowest_pressure_and_the_base_cell(adaptive_dirs):
    main, baseline = adaptive_dirs
    runs, _ = adaptive.adaptive_runs(main, baseline=baseline, base=BASE)
    data = adaptive.adaptive_state(main, baseline=baseline, base=BASE).data
    wanted = runs[(runs.s == 0) & (runs.eps == 1) & (runs.variant == "strength")]

    assert data.loc["strength", ("cross_share_100", "mean")] == pytest.approx(wanted.cross_share_100.mean())
    assert data.loc["strength", ("cross_share_100", "sd")] == pytest.approx(wanted.cross_share_100.std())


# compare

def frame(values, variant="a", **columns):
    return pd.DataFrame({"x": values, "variant": variant, **columns})


def test_compare_gives_the_sign_and_value_of_cliffs_delta():
    a, b = frame([6, 7, 8, 9, 10]), frame([1, 2, 3, 4, 5])
    up = adaptive.compare(a, b, "x", by=())
    down = adaptive.compare(b, a, "x", by=())
    partial = adaptive.compare(frame([1, 2, 3, 4, 5]), frame([3, 4, 5, 6, 7]), "x", by=())

    assert up.cliffs_delta.iloc[0] == pytest.approx(1.0) and down.cliffs_delta.iloc[0] == pytest.approx(-1.0)
    u = mannwhitneyu([1, 2, 3, 4, 5], [3, 4, 5, 6, 7])[0]
    assert partial.cliffs_delta.iloc[0] == pytest.approx(2 * u / 25 - 1) and partial.cliffs_delta.iloc[0] < 0
    assert up.mean_a.iloc[0] == 8 and up.mean_b.iloc[0] == 3 and up.n_a.iloc[0] == up.n_b.iloc[0] == 5


def test_compare_adjusts_p_with_holm_over_its_groups():
    rng = np.random.default_rng(0)
    a = pd.concat([frame(rng.normal(1, 1, 8), s=s) for s in (1, 2, 4)])
    b = pd.concat([frame(rng.normal(0, 1, 8), s=s) for s in (1, 2, 4)])
    out = adaptive.compare(a, b, "x", by=("s",))
    p = out.p.to_numpy()
    order = np.argsort(p)
    holm = np.maximum.accumulate(np.minimum(1, (3 - np.arange(3)) * p[order]))

    assert list(out.s) == [1, 2, 4] and len(out) == 3
    assert out.p_holm.to_numpy()[order] == pytest.approx(holm)
    assert (out.p_holm >= out.p - 1e-12).all()
    assert out.p.to_numpy() == pytest.approx(
        [mannwhitneyu(a.x[a.s == s], b.x[b.s == s], alternative="two-sided")[1] for s in (1, 2, 4)])


def test_compare_skips_groups_with_too_few_runs_and_handles_constant_data():
    a = pd.concat([frame([1.0] * 6, s=1), frame([1.0, 2.0], s=2)])
    b = pd.concat([frame([1.0] * 6, s=1), frame([0.0] * 6, s=2), frame([5.0] * 6, s=3)])
    out = adaptive.compare(a, b, "x", by=("s",))

    assert list(out.s) == [1]  # s=2 has two runs of a, s=3 none of a
    assert out.p.iloc[0] == 1.0 and out.cliffs_delta.iloc[0] == 0.0
    assert adaptive.compare(a, b, "x", by=("s",), min_runs=2).s.tolist() == [1, 2]
    assert adaptive.compare(frame([]), b, "x", by=()).empty


def test_compare_ignores_missing_values():
    a, b = frame([6, 7, 8, 9, 10, np.nan]), frame([1, 2, 3, 4, 5, np.nan])

    assert adaptive.compare(a, b, "x", by=()).n_a.iloc[0] == 5


def runs_of(variants, seeds=8, s=(2,)):
    rng = np.random.default_rng(1)
    rows = [dict(variant=v, s=sv, seed=seed, cell="c", resistant_sh=rng.random(), resilient_sh=rng.random(),
                 compliant_sh=rng.random(), cross_share_100=rng.random(), consensus_100=rng.random(),
                 extreme_100=rng.random())
            for v in variants for sv in s for seed in range(seeds)]
    return pd.DataFrame(rows)


def test_default_comparisons_are_built_from_the_variants_present():
    labels = ["static", "homophilic", "homophilic·null", "strength", "strength·null", "split·tol0.3",
              "split·tol0.3·null"]
    out = adaptive.default_comparisons(runs_of(labels))

    assert set(zip(out.a, out.b)) == {
        ("homophilic", "static"), ("homophilic·null", "static"), ("strength", "static"),
        ("strength·null", "static"), ("split·tol0.3", "static"), ("split·tol0.3·null", "static"),
        ("homophilic", "homophilic·null"), ("strength", "strength·null"), ("split·tol0.3", "split·tol0.3·null"),
        ("split·tol0.3", "strength")}
    assert {"resistant_sh", "cross_share_100", "consensus_100"} <= set(out.column)
    assert {"comparison", "cell", "s", "n_a", "n_b", "cliffs_delta", "p", "p_holm"} <= set(out.columns)


def test_default_comparisons_without_a_baseline_variant_or_a_null_only_make_what_exists():
    out = adaptive.default_comparisons(runs_of(["homophilic", "strength"]))

    assert set(zip(out.a, out.b)) == set()  # no static and no null to compare with
    only = adaptive.default_comparisons(runs_of(["static", "homophilic"]))
    assert set(zip(only.a, only.b)) == {("homophilic", "static")}


def test_default_comparisons_use_shares_only_under_pressure():
    out = adaptive.default_comparisons(runs_of(["static", "homophilic"], s=(0, 2)))

    assert set(out[out.column == "resistant_sh"].s) == {2}
    assert set(out[out.column == "cross_share_100"].s) == {0, 2}


# The response table

def test_response_table_reports_flagged_runs_next_to_the_shares(adaptive_dirs):
    main, baseline = adaptive_dirs
    table = adaptive.adaptive_response_table(main, baseline=baseline, base=BASE)
    data = table.data
    runs, _ = adaptive.adaptive_runs(main, baseline=baseline, base=BASE)
    cell = runs[(runs.eps == 1) & (runs.variant == "strength") & (runs.s == 4)]
    row = data.loc[("strength", 4)]

    assert table.name == "adaptive_responses_table" + SUFFIX
    assert list(data.index.names) == ["variant", "s"] and 0 not in data.index.get_level_values("s")
    assert row.runs == len(cell) and row.consensus == cell.consensus.sum() and row.unsettled == cell.unsettled.sum()
    kept = cell[~cell.consensus & ~cell.unsettled]
    assert row.used == kept.misaligned.gt(0).sum()
    if row.used:
        assert row.resistant == pytest.approx(kept.resistant_sh.mean())
    assert r"\begin{tabular}" in table


# Figures and make_all

def run(*args, **kwargs):
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("always")
        report = make_all(*args, **kwargs)
    return report, caught


def test_the_response_figure_is_a_figure_result_of_the_shares(adaptive_dirs):
    main, baseline = adaptive_dirs
    result = adaptive.adaptive_responses(main, baseline=baseline, base=BASE)

    assert isinstance(result, FigureResult) and result.name == "adaptive_responses" + SUFFIX
    assert {"variant", "response", "s", "share", "sem", "n_runs", "n_consensus", "n_unsettled"} <= set(result.data)
    assert set(result.data.response) == {"compliant", "resilient", "resistant"}
    assert set(result.data.variant) <= set(LABELS) and len(result.figure.axes) == 3
    assert (result.data.s > 0).all()


def test_the_social_pull_figure_is_a_figure_result_of_the_agents(adaptive_dirs):
    main, baseline = adaptive_dirs
    result = adaptive.adaptive_pull(main, baseline=baseline, base=BASE)

    assert isinstance(result, FigureResult) and result.name == "adaptive_pull" + SUFFIX
    assert {"panel", "variant", "value"} <= set(result.data)
    assert set(result.data.panel) == {"pull", "cross_share"}
    assert len(result.figure.axes) == 2


def test_make_all_makes_the_adaptive_items_with_a_baseline(adaptive_dirs, tmp_path):
    main, baseline = adaptive_dirs
    report, _ = run(main, tmp_path / "out", base=BASE, baseline=baseline, figs=ADAPTIVE_ITEMS)

    assert list(report) == ["adaptiveResponses", "adaptivePull", "adaptiveState", "adaptiveResponseTable"]
    for paths in report.values():
        assert not isinstance(paths, str) and all(p.is_file() for p in paths), report
    assert report["adaptiveResponses"] == [tmp_path / "out" / f"adaptive_responses{SUFFIX}.png"]
    assert report["adaptiveState"] == [tmp_path / "out" / "tables" / f"adaptive_state{SUFFIX}.tex"]
    assert (tmp_path / "out" / "cache").is_dir()  # the extract is cached under the output folder


def test_make_all_skips_the_adaptive_items_without_a_baseline_but_reports_them(adaptive_dirs, tmp_path):
    main, _ = adaptive_dirs
    report, _ = run(main, tmp_path / "out", base=BASE, figs=ADAPTIVE_ITEMS)

    assert set(report) == set(ADAPTIVE_ITEMS)
    assert all(value.startswith("skipped: ") and "baseline" in value for value in report.values())


def test_make_all_leaves_a_paper_only_folder_without_adaptive_items(sim_dir, tmp_path):
    report, _ = run(sim_dir, tmp_path / "out", figs=["fig3"])

    assert list(report) == ["fig3"]
    with pytest.raises(ValueError, match="unknown"):
        make_all(sim_dir, tmp_path / "out", figs=["adaptiveNope"])


def test_make_all_tables_false_leaves_out_the_adaptive_tables(adaptive_dirs, tmp_path):
    main, baseline = adaptive_dirs
    report, _ = run(main, tmp_path / "out", base=BASE, baseline=baseline, tables=False,
                    figs=["adaptiveResponses", "adaptiveState"])

    assert list(report) == ["adaptiveResponses"]


def test_the_cli_takes_a_baseline_folder(adaptive_dirs, tmp_path):
    from anb.analysis.__main__ import main

    main_dir, baseline = adaptive_dirs
    with contextlib.redirect_stdout(io.StringIO()) as out, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        code = main([str(main_dir), str(tmp_path / "out"), "--baseline", str(baseline), "--jobs", "1", "--figs",
                     "adaptiveResponses,adaptiveState", "--base", "link_prob=0.2", "M=5", "N=40"])

    assert code == 0 and "adaptiveState" in out.getvalue()
    assert (tmp_path / "out" / "tables" / f"adaptive_state{SUFFIX}.tex").is_file()


@pytest.mark.parametrize("via_cli", [False, True])
def test_make_all_and_the_cli_pass_hsoc_on_to_the_extracts(adaptive_dirs, tmp_path, monkeypatch, via_cli):
    from anb.analysis.__main__ import main

    seen = []
    real = adaptive.extract
    monkeypatch.setattr(adaptive, "extract", lambda *args, **kw: seen.append(kw.get("hsoc")) or real(*args, **kw))
    main_dir, baseline = adaptive_dirs
    if via_cli:
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            main([str(main_dir), str(tmp_path / "out"), "--baseline", str(baseline), "--figs", "adaptiveState",
                  "--base", "link_prob=0.2", "M=5", "N=40", "--hsoc", "mean"])
    else:
        run(main_dir, tmp_path / "out", base=BASE, baseline=baseline, figs=["adaptiveState"], hsoc="mean")

    assert seen == ["mean", "mean"]  # the adaptive folder and the baseline
    with pytest.raises(SystemExit):
        main([str(main_dir), str(tmp_path / "out"), "--hsoc", "median"])


def test_the_cli_reads_the_tolerance_floor_and_cost_base_fields():
    from anb.analysis.__main__ import _field

    assert _field("tolerance=0.3") == ("tolerance", 0.3) and _field("tolerance=none") == ("tolerance", None)
    assert _field("floor=0.2") == ("floor", 0.2) and _field("cost=0.05") == ("cost", 0.05)


# Review fixes: variants without the lowest pressure, int counts, the BN cell, names, double counting

def parse(path):
    from anb.io import parse_filename
    return parse_filename(path)[0]


@pytest.fixture
def lacking_lowest_pressure(adaptive_dirs, tmp_path):
    main, baseline = adaptive_dirs
    folder = tmp_path / "lacking"
    folder.mkdir()
    for path in main.iterdir():
        cell = parse(path) if path.suffix == ".csv" else None
        if cell is not None and cell["ext_strength"] == 0 and variant_label(cell) == "strength":
            continue
        if path.suffix == ".npz" and parse(path.with_suffix(".csv"))["ext_strength"] == 0 and variant_label(
                parse(path.with_suffix(".csv"))) == "strength":
            continue
        (folder / path.name).symlink_to(path)
    return folder, baseline


def test_a_variant_without_the_lowest_pressure_still_gets_its_own_lowest(lacking_lowest_pressure):
    folder, baseline = lacking_lowest_pressure
    runs, _ = adaptive.adaptive_runs(folder, baseline=baseline, base=BASE)
    data = adaptive.adaptive_state(folder, baseline=baseline, base=BASE).data
    wanted = runs[(runs.s == 2) & (runs.eps == 1) & (runs.variant == "strength")]

    assert "strength" in data.index and wanted.s.nunique() == 1
    assert data.loc["strength", ("cross_share_100", "mean")] == pytest.approx(wanted.cross_share_100.mean())
    assert data.loc["strength", ("runs", "n")] == len(wanted)
    pull = adaptive.adaptive_pull(folder, baseline=baseline, base=BASE).data
    assert "strength" in set(pull[pull.panel == "pull"].variant)
    assert set(pull[(pull.panel == "pull") & (pull.variant == "strength")].s) == {2}
    assert "strength" in set(pull[pull.panel == "cross_share"].variant)


def test_the_response_table_prints_the_counts_as_integers(adaptive_dirs):
    import re

    main, baseline = adaptive_dirs
    table = adaptive.adaptive_response_table(main, baseline=baseline, base=BASE)

    body = [line for line in str(table).splitlines() if line.startswith("strength")]
    assert body and not re.search(r"& \d+\.0 &", "\n".join(body)) and not re.search(r"& \d+\.0 \\\\", body[0])
    assert all(re.fullmatch(r"\d+", cell.strip()) for cell in body[0].split("&")[2:6])


def test_a_base_cell_without_adaptive_or_static_runs_is_not_applicable(adaptive_dirs):
    main, baseline = adaptive_dirs
    for cell in (BASE.config("staticlow"), BASE.config("adaptive2static")):
        result, warned = captured(adaptive.adaptive_runs, main, baseline=baseline, base=cell)
        assert result is None and warned and "BN cell" in str(warned[0].message)
        for func in (adaptive.adaptive_state, adaptive.adaptive_responses):
            assert captured(func, main, baseline=baseline, base=cell)[0] is None


def test_a_baseline_folder_lacking_the_base_cell_is_not_applicable(adaptive_dirs, tmp_path):
    main, baseline = adaptive_dirs
    other = tmp_path / "other_cell"
    other.mkdir()
    for path in baseline.glob("*.csv"):
        if parse(path)["eps"] == 0:  # staticlow only: the default cell (eps 1) has no static run
            (other / path.name).symlink_to(path)
    result, warned = captured(adaptive.adaptive_runs, main, baseline=other, base=BASE)

    assert result is None and warned and "static" in str(warned[0].message)


def test_output_names_carry_the_bn_cell_the_items_select_on():
    cell = BASE.config("staticlow")

    assert adaptive._name("adaptive_state", cell) == "adaptive_state" + cell.suffix()
    assert "eps0.00" in adaptive._name("adaptive_state", cell)
    assert "_mu0.005" in adaptive._name("adaptive_pull", Baseline(**sim_folder.ADAPTIVE_ENV, mu=0.005))
    assert adaptive._name("adaptive_state", BASE) == "adaptive_state" + SUFFIX  # the default cell adds nothing


def test_the_same_folder_as_main_and_baseline_does_not_count_runs_twice(adaptive_dirs, tmp_path):
    main, baseline = adaptive_dirs
    both = tmp_path / "both"
    both.mkdir()
    for path in [*main.iterdir(), *baseline.iterdir()]:
        (both / path.name).symlink_to(path)
    n = (~index_folder(both).detailed).sum()
    once, _ = adaptive.adaptive_runs(both, baseline=both, base=BASE)
    split, _ = adaptive.adaptive_runs(main, baseline=baseline, base=BASE)

    assert len(once) == n == len(split)
    assert not once.duplicated(["file", "seed", "s"]).any()


@pytest.mark.parametrize("name", ["NULL_SHUFFLES", "LEIDEN_RUNS", "SORTING_SEED", "FRUSTRATION_MIN_WEIGHT"])
def test_the_cache_fingerprint_changes_with_the_measure_settings(name, tmp_path, monkeypatch):
    import importlib
    measures = importlib.import_module("anb.analysis.adaptive.measures")
    fingerprint = importlib.import_module("anb.analysis.adaptive.extract")._fingerprint

    path = tmp_path / "run.csv"
    path.write_text("t\n")
    rows = [{"path": str(path)}]
    before = fingerprint(rows, "sum")
    assert before == fingerprint(rows, "sum")

    monkeypatch.setattr(measures, name, getattr(measures, name) + 1)

    assert fingerprint(rows, "sum") != before

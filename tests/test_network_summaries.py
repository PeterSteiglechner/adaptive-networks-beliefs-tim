"""Ticket 08: population summaries over a loaded snapshot file (adjacency `.npz` plus the run's CSV beliefs)."""

import numpy as np
import pandas as pd
import pytest

from anb.agents import ANBAgent
from anb.model import ModelSpec
from anb.network_summaries import (
    Snapshots,
    assortativity,
    budget_deviation,
    components,
    density,
    focal_beliefs,
    load_snapshots,
    modularity,
    summarise,
    total_weight,
)
from anb.networks import AdaptiveNetwork
from anb.testbed import PressureSchedule, Testbed, TestbedConfig


def two_cliques(n=4):
    a = np.zeros((2 * n, 2 * n))
    a[:n, :n] = 1
    a[n:, n:] = 1
    np.fill_diagonal(a, 0)
    return a


def snaps_of(*adjacencies, times=None):
    adj = np.stack(adjacencies).astype(float)
    return Snapshots(np.arange(len(adj)) if times is None else np.asarray(times), adj)


def test_components_density_and_total_weight_match_hand_values():
    path = np.zeros((5, 5))
    for i, k in [(0, 1), (1, 2)]:
        path[i, k] = path[k, i] = 2.0  # one path of 3, two isolated agents
    clique = np.ones((5, 5)) - np.eye(5)
    s = snaps_of(path, path * 0, clique)

    np.testing.assert_array_equal(components(s), [3, 5, 1])
    np.testing.assert_allclose(density(s), [2 / 10, 0, 1])
    np.testing.assert_allclose(total_weight(s), [4.0, 0, 10.0])


def test_two_separated_cliques_give_high_assortativity_and_modularity():
    s = snaps_of(two_cliques())
    focal = np.array([[-0.9] * 4 + [0.9] * 4])

    assert assortativity(s, focal)[0] > 0.9
    assert modularity(s)[0] > 0.45


def test_assortativity_is_negative_for_a_bipartite_opposites_graph_and_nan_without_links():
    a = np.zeros((4, 4))
    for i, k in [(0, 2), (0, 3), (1, 2), (1, 3)]:
        a[i, k] = a[k, i] = 1
    focal = np.array([[-1.0, -1.0, 1.0, 1.0]])

    assert assortativity(snaps_of(a), focal)[0] == pytest.approx(-1.0)
    assert np.isnan(assortativity(snaps_of(a * 0), focal)[0])
    assert np.isnan(modularity(snaps_of(a * 0))[0])


def test_each_summary_returns_one_value_per_snapshot_time():
    s = snaps_of(two_cliques(), two_cliques() * 0.5, two_cliques() * 0)
    focal = np.zeros((3, 8))
    for out in (components(s), density(s), total_weight(s), modularity(s), assortativity(s, focal), budget_deviation(s)):
        assert out.shape == (3,)


def test_budget_deviation_is_relative_to_initial_strength_and_ignores_agents_without_budget():
    a0 = two_cliques(3)  # s0 = 2 everywhere
    a1 = a0 * 1.1
    a2 = a0.copy()
    a2[0, 1] = a2[1, 0] = 0.0  # agents 0 and 1 drop to strength 1
    s = snaps_of(a0, a1, a2)

    np.testing.assert_allclose(budget_deviation(s), [0.0, 0.1, 0.5])
    np.testing.assert_allclose(budget_deviation(s, s0=np.full(6, 2.0)), [0.0, 0.1, 0.5])
    iso = np.zeros((3, 3))
    iso[0, 1] = iso[1, 0] = 1
    assert budget_deviation(snaps_of(iso, iso))[0] == 0  # agent 2 has s0 = 0


# --- end to end through Testbed.save, load_snapshots and the CSV -----------------------------------------

N = 14


def run_and_save(tmp_path, seed=0, detail=True, **kw):
    kwargs = {"link_prob": 0.4, "discovery": "dense", **kw}
    spec = ModelSpec(ANBAgent(beta=3.0, eps=1.0, init_w=0.2), AdaptiveNetwork, kwargs, n_agents=N)
    cfg = TestbedConfig(PressureSchedule(2.0, [(4, 6)]), window_len=2, recovery=3, detail=detail)
    result = Testbed(spec, cfg).run(seed)
    csv = result.save(tmp_path)
    return result, csv


def test_load_snapshots_and_focal_beliefs_round_trip_a_saved_run(tmp_path):
    result, csv = run_and_save(tmp_path, phi=0.3)
    snaps = load_snapshots(csv.with_suffix(".npz"))
    focal = focal_beliefs(pd.read_csv(csv), snaps)

    np.testing.assert_array_equal(snaps.times, result.snapshot_times)
    np.testing.assert_array_equal(snaps.adjacency, result.snapshots)
    assert focal.shape == (len(snaps.times), N)
    frame = result.frame
    np.testing.assert_allclose(focal[3], frame[frame.t == snaps.times[3]].sort_values("id").x_focal.to_numpy())
    assert summarise(snaps, focal).shape[0] == len(snaps.times)


def test_load_snapshots_accepts_the_csv_path(tmp_path):
    _, csv = run_and_save(tmp_path, phi=0.3)
    assert load_snapshots(csv).adjacency.shape[1:] == (N, N)


def test_assortativity_rises_under_homophilic_rewiring(tmp_path):
    _, csv = run_and_save(tmp_path, seed=1, phi=0.5, d=0.3, sigma=0.05)
    s = load_snapshots(csv)
    r = assortativity(s, focal_beliefs(pd.read_csv(csv), s))
    assert r[-1] > r[0]


def test_budget_deviation_is_within_ticket_07_tolerance_for_a_strength_run(tmp_path):
    _, csv = run_and_save(tmp_path, seed=2, phi=0.3, d=0.3, sigma=0.1, budget="strength")
    dev = budget_deviation(load_snapshots(csv))

    assert dev.max() <= 0.01


def test_ensemble_csv_pairs_with_its_npz_and_focal_beliefs_warn_and_are_nan_where_there_is_no_raw_row(tmp_path):
    result, csv = run_and_save(tmp_path, detail=False, phi=0.3)
    snaps = load_snapshots(csv)
    np.testing.assert_array_equal(snaps.times, result.snapshot_times)
    with pytest.warns(UserWarning, match="detail"):
        focal = focal_beliefs(pd.read_csv(csv), snaps)
    assert focal.shape == (len(snaps.times), N)
    raw = np.isin(snaps.times, [0, 3, 9])  # the config's snapshot rows; the other tracked steps are window steps
    assert not np.isnan(focal[raw]).any()
    assert np.isnan(focal[~raw]).all()


def test_ensemble_run_reads_raw_rows_at_config_snapshot_times_and_assortativity_matches_the_detail_run(tmp_path):
    # window_len = 2 labels the window means 2.5, 5.5, 8.5, so the integer times 0, 3, 9 (the config's raw
    # snapshot rows) are unambiguous. The other tracked steps (1, 2, 5, 6, 8) have no raw row: NaN.
    detail, detail_csv = run_and_save(tmp_path / "detail", phi=0.3)
    ens, ens_csv = run_and_save(tmp_path / "ens", detail=False, phi=0.3)
    d_snaps, e_snaps = load_snapshots(detail_csv), load_snapshots(ens_csv)
    d_focal = focal_beliefs(pd.read_csv(detail_csv), d_snaps)
    with pytest.warns(UserWarning, match="detail"):
        e_focal = focal_beliefs(pd.read_csv(ens_csv), e_snaps)

    raw = [t for t in e_snaps.times if t in (0, 3, 9)]
    assert raw == [0, 3, 9]
    for k, t in enumerate(e_snaps.times):
        if t in raw:
            np.testing.assert_array_equal(e_focal[k], d_focal[list(d_snaps.times).index(t)])
        else:
            assert np.isnan(e_focal[k]).all()
    e_assort = assortativity(e_snaps, e_focal)
    d_assort = assortativity(d_snaps, d_focal)
    for k, t in enumerate(e_snaps.times):
        if t in raw:
            assert e_assort[k] == pytest.approx(d_assort[list(d_snaps.times).index(t)], nan_ok=True)
        else:
            assert np.isnan(e_assort[k])


def test_ensemble_run_with_integer_window_labels_trusts_only_t0(tmp_path):
    # An odd window_len gives integer mean labels (the `before` window 1..3 is labelled 2), which look like raw rows.
    spec = ModelSpec(ANBAgent(beta=3.0, eps=1.0, init_w=0.2), AdaptiveNetwork, {"link_prob": 0.4, "phi": 0.3}, n_agents=N)
    cfg = TestbedConfig(PressureSchedule(2.0, [(4, 6)]), window_len=3, recovery=3, detail=False)
    csv = Testbed(spec, cfg).run(0).save(tmp_path)
    snaps = load_snapshots(csv)
    with pytest.warns(UserWarning, match="detail"):
        focal = focal_beliefs(pd.read_csv(csv), snaps)
    assert not np.isnan(focal[0]).any()
    assert np.isnan(focal[1:]).all()


def test_summarise_passes_the_louvain_seed_through(tmp_path):
    _, csv = run_and_save(tmp_path, phi=0.3)
    s = load_snapshots(csv)
    out = summarise(s, seed=3)
    np.testing.assert_array_equal(out.modularity.to_numpy(), modularity(s, seed=3))


def test_phi_zero_adaptive_run_writes_no_npz(tmp_path):
    _, csv = run_and_save(tmp_path, phi=0.0)
    assert csv.exists() and not csv.with_suffix(".npz").exists()

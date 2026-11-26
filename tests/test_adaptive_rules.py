"""Adaptive network v3 (tickets 01-03): tolerance, split budget, structural floor, link cost, any-float `w_min`.

Seam 1 (`AdaptiveNetwork.update` on hand-built states) for the rules, seam 2 (`Testbed.run`) for the split budget's
row sums. `tests/data/adaptive_defaults_golden.npz` holds the adjacencies the kernel produced before these rules
existed; at their defaults the kernel must still reproduce them bit for bit (same RNG draws, same arithmetic).
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pytest

from anb.agents import ANBAgent, AgentState
from anb.model import ModelSpec
from anb.networks import AdaptiveNetwork
from anb.testbed import PressureSchedule, Testbed, TestbedConfig

GOLDEN = Path(__file__).parent / "data" / "adaptive_defaults_golden.npz"
GOLDEN_CONFIGS = [
    dict(phi=0.3, d=0.5, sigma=0.1, discovery="dense"),
    dict(phi=0.3, d=0.3, sigma=0.0, discovery="dense", budget="strength"),
    dict(phi=0.2, d=0.4, sigma=0.1, discovery="sampled", K=3, q=0.6, w_min=0.05),
    dict(phi=0.2, d=0.4, sigma=0.1, discovery="sampled", budget="strength", null=True),
    dict(phi=0.4, d=0.4, sigma=0.05, discovery="dense", null=True, w_min=0.02),
]


def make_state(focal_values):
    n = len(focal_values)
    beliefs = np.zeros((n, 2))
    beliefs[:, 0] = focal_values
    return AgentState(beliefs, np.zeros((n, 2, 2)), np.zeros((n, 1, 2)), np.zeros(n, dtype=np.int64))


def make_net(adjacency, **kw):
    kw.setdefault("discovery", "dense")
    kw.setdefault("sigma", 1e-3)
    kw.setdefault("d", 0.5)
    return AdaptiveNetwork(np.array(adjacency, dtype=float), 0.5, **kw)


def sym(n, links):
    a = np.zeros((n, n))
    for i, k, w in links:
        a[i, k] = a[k, i] = w
    return a


def step(net, focal, seed=0, t=0):
    net.update(make_state(focal), t, np.random.default_rng(seed))
    return net.adjacency


# --- ticket 01: defaults are bit-identical --------------------------------------------------------------------------

def test_defaults_reproduce_the_recorded_adjacencies_and_rng_stream_bit_for_bit():
    golden = np.load(GOLDEN)
    expected = [golden[f"arr_{i}"] for i in range(len(golden.files))]
    got = []
    for ci, kw in enumerate(GOLDEN_CONFIGS):
        rng = np.random.default_rng(ci)
        net = AdaptiveNetwork.build(40, rng, 0.2, **kw)
        for t in range(6):
            beliefs = np.zeros((40, 2))
            beliefs[:, 0] = rng.normal(size=40)
            state = AgentState(beliefs, np.zeros((40, 2, 2)), np.zeros((40, 1, 2)), np.zeros(40, dtype=np.int64))
            net.update(state, t, rng)
        got += [net.adjacency.copy(), np.array([rng.random()])]  # the second entry is the RNG position
    for e, g in zip(expected, got):
        if os.environ.get("NUMBA_DISABLE_JIT") == "1":  # the goldens come from compiled code: libm/FMA differ by an ulp
            np.testing.assert_allclose(e, g, rtol=1e-12, atol=1e-15)
        else:
            np.testing.assert_array_equal(e, g)


# --- ticket 02: tolerance ---------------------------------------------------------------------------------------------

# Camps {0, 1} and {2, 3}, each pair tied at 1, plus a dissenting tie 0-2. Shares of 0 and 2: w / (1 + w).
CAMPS = [0.0, 0.0, 1.5, 1.5]


def camps(w):
    return sym(4, [(0, 1, 1.0), (2, 3, 1.0), (0, 2, w)])


def test_tolerated_dissenting_tie_is_unchanged_after_a_step():
    net = make_net(camps(0.1), phi=0.5, tolerance=0.1)  # share 0.1 / 1.1 < 0.1
    step(net, CAMPS)
    assert net.adjacency[0, 2] == net.adjacency[2, 0] == 0.1


def test_without_tolerance_the_same_tie_decays():
    net = make_net(camps(0.1), phi=0.5)
    step(net, CAMPS)
    assert net.adjacency[0, 2] == pytest.approx(0.05)


def test_dissenting_tie_drifts_once_the_shares_exceed_theta():
    net = make_net(camps(0.1), phi=0.5, tolerance=0.05)
    step(net, CAMPS)
    assert net.adjacency[0, 2] == pytest.approx(0.05)


def test_dissenting_tie_is_cut_once_the_shares_exceed_theta():
    net = make_net(camps(0.012), phi=0.5, tolerance=0.01, w_min=0.01)
    step(net, CAMPS)
    assert net.adjacency[0, 2] == net.adjacency[2, 0] == 0.0


def test_one_partner_over_theta_is_enough_to_unfreeze():
    # agent 2 also holds a heavy dissenting tie to 1, so its share is above theta; agent 0's is not.
    a = sym(4, [(0, 1, 1.0), (2, 3, 1.0), (0, 2, 0.1), (1, 2, 5.0)])
    net = make_net(a, phi=0.5, tolerance=0.1)
    step(net, CAMPS)
    assert net.adjacency[0, 2] == pytest.approx(0.05)


def test_zero_weight_pairs_are_handled_as_today_even_with_tolerance():
    # a dissimilar stranger stays 0; a similar stranger grows
    a = sym(4, [(0, 1, 1.0), (2, 3, 1.0)])
    plain = step(make_net(a, phi=0.5), CAMPS).copy()
    tol = step(make_net(a, phi=0.5, tolerance=1.0), CAMPS)
    np.testing.assert_array_equal(plain, tol)


def random_network(n=12, seed=0):
    rng = np.random.default_rng(seed)
    a = np.triu(rng.random((n, n)) * (rng.random((n, n)) < 0.5), 1)
    return a + a.T, rng.normal(size=n)


def frozen_network(n=12, seed=0):
    """Two belief camps with strong ties inside, weak sparse ties across, and one agent (0) with heavy dissent, so
    some dissenting ties are frozen (both shares <= theta) and some are not."""
    rng = np.random.default_rng(seed)
    focal = np.where(np.arange(n) < n // 2, 0.0, 1.5) + 0.01 * rng.normal(size=n)
    same = focal[:, None] < 0.75
    same = same == same.T
    a = np.triu((rng.random((n, n)) < 0.6) * np.where(same, 1.0, 0.04), 1)
    a = a + a.T
    for k in range(n // 2, n):  # agent 0's strength is mostly dissent
        a[0, k] = a[k, 0] = 1.0
    return a, focal


def frozen_pairs(a, focal, d, sigma, theta):
    """The ties a rewiring pass must leave alone: T < 1/2 and both dissent shares <= theta (raw T)."""
    gap = np.abs(focal[:, None] - focal[None, :])
    dissent = (a > 0) & (gap > d)  # T < 1/2 exactly when delta > d
    shares = (a * dissent).sum(axis=1) / a.sum(axis=1)
    return dissent & (shares[:, None] <= theta) & (shares[None, :] <= theta)


@pytest.mark.parametrize("kw", [dict(tolerance=0.3), dict(tolerance=0.3, budget="split")])
@pytest.mark.filterwarnings("ignore:budget not met:RuntimeWarning")
def test_the_frozen_set_does_not_depend_on_the_agent_order(kw):
    a, focal = frozen_network()
    frozen = frozen_pairs(a, focal, 0.4, 1e-3, 0.3)
    assert frozen.sum() > 0 and (np.triu(a > 0, 1).sum() * 2 > frozen.sum())  # some frozen, some not
    unfrozen_dissent = (a > 0) & ~frozen & (np.abs(focal[:, None] - focal[None, :]) > 0.4)
    assert unfrozen_dissent.any()
    results = [step(make_net(a, phi=0.4, d=0.4, **kw), focal, seed=s).copy() for s in range(8)]
    for r in results:
        if kw.get("budget") != "split":
            np.testing.assert_array_equal(r[frozen], a[frozen])  # frozen ties untouched
        assert (r[unfrozen_dissent] != a[unfrozen_dissent]).all()
    for r in results[1:]:
        np.testing.assert_array_equal(results[0], r)


def test_shares_are_weight_based():
    # Agent 0: one dissenting tie of weight 0.3 and a similar tie of weight 0.7 -> share 0.3, whatever the link count.
    a = sym(4, [(0, 1, 0.7), (2, 3, 0.7), (0, 2, 0.3)])
    frozen = step(make_net(a, phi=0.5, tolerance=0.3), CAMPS)
    assert frozen[0, 2] == 0.3
    drifting = step(make_net(a, phi=0.5, tolerance=0.29), CAMPS)
    assert drifting[0, 2] == pytest.approx(0.15)


# --- ticket 02: split budget ---------------------------------------------------------------------------------------

def test_split_leaves_dissent_weights_and_scales_similar_ties_to_s0_minus_dissent():
    net = make_net(sym(4, [(0, 1, 0.5), (2, 3, 0.5), (0, 2, 0.5)]), phi=0.5, tolerance=1.0, budget="split")
    net.s0 = np.array([1.5, 1.0, 1.5, 1.0])
    step(net, CAMPS)
    a = net.adjacency
    assert a[0, 2] == a[2, 0] == 0.5  # frozen, then untouched by the budget
    np.testing.assert_allclose(a[0, 1], 1.0)  # 0.5 -> 0.75 by drift, scaled so row 0 holds 1.5 - 0.5 = 1
    np.testing.assert_allclose(a[2, 3], 1.0)
    np.testing.assert_array_equal(a, a.T)


def test_split_leaves_a_row_unscaled_when_dissent_reaches_s0():
    net = make_net(sym(4, [(0, 1, 0.5), (2, 3, 0.5), (0, 2, 3.0)]), phi=0.5, tolerance=1.0, budget="split")
    net.s0 = np.array([1.0, 1.0, 3.0, 1.0])  # row 0: D = 3.0 >= s0 = 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        step(net, CAMPS)
    # row 0 has no similar budget left (factor 1); row 1 alone scales the shared tie up to its own s0 = 1
    assert net.adjacency[0, 1] == pytest.approx(1.0, abs=2e-3)
    assert net.adjacency[0, 2] == 3.0
    assert not np.isnan(net.adjacency).any()


def test_split_warns_like_the_strength_budget_when_unreachable():
    net = make_net(sym(2, [(0, 1, 1.0)]), phi=1.0, tolerance=0.5, budget="split")
    net.s0 = np.array([1.0, 2.0])
    with pytest.warns(RuntimeWarning, match="budget"):
        step(net, [0.0, 0.0])


def test_split_without_tolerance_raises():
    with pytest.raises(ValueError, match="tolerance"):
        make_net(np.zeros((3, 3)), budget="split")


def test_tolerance_is_allowed_with_the_other_budgets():
    for budget in ("none", "strength"):
        make_net(np.zeros((3, 3)), budget=budget, tolerance=0.2)


def split_run(seed, **kw):
    log = {}

    class Recording(AdaptiveNetwork):
        def update(self, state, t, rng):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                super().update(state, t, rng)
            # a step whose similar support can't hold the targets warns (documented); only converged steps are exact
            log[t] = state.focal_beliefs().copy(), not any(issubclass(w.category, RuntimeWarning) for w in caught)

    spec = ModelSpec(ANBAgent(beta=3.0, eps=1.0, init_w=0.2), Recording,
                     {"link_prob": 0.7, "discovery": "dense", **kw}, n_agents=30)
    cfg = TestbedConfig(PressureSchedule(2.0, [(4, 6)]), window_len=2, recovery=3, detail=True)
    result = Testbed(spec, cfg).run(seed)
    s0 = spec.build(np.random.default_rng(seed)).network.s0
    return result, log, s0


@pytest.mark.parametrize("seed", [0, 1])
def test_split_similar_row_sums_equal_s0_minus_dissent_at_every_tracked_step(seed):
    d, sigma = 0.5, 0.2
    result, log, s0 = split_run(seed, phi=0.3, d=d, sigma=sigma, budget="split", tolerance=0.3)
    checked = 0
    for t, snap in zip(result.snapshot_times, result.snapshots):
        np.testing.assert_array_equal(snap, snap.T)
        assert (np.diag(snap) == 0).all() and (snap >= 0).all()
        if t == 0:
            continue
        focal, converged = log[int(t)]
        if not converged:
            continue
        delta = np.abs(focal[:, None] - focal[None, :])
        dissent = (snap > 0) & (1 / (1 + np.exp(np.minimum((delta - d) / sigma, 700))) < 0.5)
        held = (snap * dissent).sum(axis=1)
        similar = (snap * ~dissent).sum(axis=1)
        rows = (s0 - held > 0) & (similar > 0)
        assert rows.any()
        np.testing.assert_allclose(similar[rows], (s0 - held)[rows], rtol=0.01)
        checked += 1
    assert checked >= 2


# --- ticket 02: null -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kw", [dict(tolerance=0.3), dict(tolerance=0.3, budget="split")])
@pytest.mark.filterwarnings("ignore:budget not met:RuntimeWarning")
def test_null_feeds_the_permuted_beliefs_to_the_classification_and_the_budget(kw):
    a, focal = frozen_network()
    n, seed = len(focal), 2  # a seed whose permutation changes the frozen set both ways
    rng = np.random.default_rng(seed)
    rng.permutation(n)
    perm = rng.permutation(n)  # what the kernel draws after the order
    seen = focal[perm]
    frozen_real = frozen_pairs(a, focal, 0.4, 1e-3, 0.3)
    frozen_null = frozen_pairs(a, seen, 0.4, 1e-3, 0.3)
    assert frozen_null.sum() > 0 and (frozen_real & ~frozen_null).any() and (frozen_null & ~frozen_real).any()
    null = step(make_net(a, phi=0.4, d=0.4, null=True, **kw), focal, seed=seed).copy()
    as_if_beliefs_were_seen = step(make_net(a, phi=0.4, d=0.4, **kw), seen, seed=seed).copy()
    real = step(make_net(a, phi=0.4, d=0.4, **kw), focal, seed=seed).copy()
    np.testing.assert_array_equal(null, as_if_beliefs_were_seen)
    assert not np.array_equal(null, real)
    if kw.get("budget") != "split":
        np.testing.assert_array_equal(null[frozen_null], a[frozen_null])
        assert (null[frozen_real & ~frozen_null] != a[frozen_real & ~frozen_null]).all()


@pytest.mark.parametrize("theta", [-0.1, 1.1])
def test_tolerance_outside_unit_interval_raises(theta):
    with pytest.raises(ValueError, match="tolerance"):
        make_net(np.zeros((3, 3)), tolerance=theta)


def test_per_agent_new_parameters_raise():
    for name in ("tolerance", "floor", "cost"):
        with pytest.raises(ValueError, match=name):
            make_net(np.zeros((3, 3)), **{name: np.array([0.1, 0.1, 0.1])})


# --- ticket 03: floor ------------------------------------------------------------------------------------------------

def test_structural_ties_never_go_below_the_floor_and_are_never_cut():
    net = make_net(sym(3, [(0, 1, 1.0)]), phi=0.5, floor=0.3, w_min=0.1)
    focal = [0.0, 1.5, 0.0]
    for t in range(30):
        step(net, focal, t=t)
        assert net.adjacency[0, 1] >= 0.3
    assert net.adjacency[0, 1] == net.adjacency[1, 0] == 0.3


def test_structural_ties_are_never_cut_with_a_floor_below_w_min():
    net = make_net(sym(3, [(0, 1, 1.0)]), phi=0.5, floor=0.005, w_min=0.01)
    for t in range(40):
        step(net, [0.0, 1.5, 0.0], t=t)
        assert net.adjacency[0, 1] >= 0.005
    assert net.adjacency[0, 1] == net.adjacency[1, 0] == 0.005
    free = make_net(sym(3, [(0, 1, 1.0)]), phi=0.5, w_min=0.01)  # without the floor the same tie is cut
    for t in range(40):
        step(free, [0.0, 1.5, 0.0], t=t)
    assert free.adjacency[0, 1] == 0.0


def test_acquired_ties_are_cut_as_usual():
    net = make_net(sym(3, [(0, 1, 1.0)]), phi=0.5, floor=0.3, w_min=0.1)
    step(net, [0.0, 1.5, 0.0])  # 0 and 2 are similar: an acquired tie grows
    assert net.adjacency[0, 2] > 0
    for t in range(1, 30):
        step(net, [0.0, 1.5, 1.5], t=t)  # now far apart
    assert net.adjacency[0, 2] == 0.0
    assert net.adjacency[0, 1] == 0.3


def test_structural_mask_is_the_initial_links_and_ignores_the_null():
    a = sym(6, [(0, 1, 1.0), (2, 3, 1.0)])
    net = make_net(a, phi=0.5, floor=0.25, null=True, w_min=0.05)
    rng = np.random.default_rng(1)
    for t in range(40):
        net.update(make_state(rng.normal(size=6)), t, rng)
        assert net.adjacency[0, 1] >= 0.25 and net.adjacency[2, 3] >= 0.25


def test_floor_overrides_the_cost_on_structural_ties():
    net = make_net(sym(2, [(0, 1, 1.0)]), phi=1.0, floor=0.3, cost=0.9)
    step(net, [0.0, 0.0])  # T = 1, T' = 0.1 < floor
    assert net.adjacency[0, 1] == 0.3


def test_floor_is_applied_before_the_budget():
    net = make_net(sym(3, [(0, 1, 1.0), (1, 2, 1.0)]), phi=1.0, floor=0.3, budget="strength")
    step(net, [0.0, 1.5, 3.0])  # both ties decay to 0, the floor lifts them to 0.3, the budget rescales to s0
    np.testing.assert_allclose(net.adjacency.sum(axis=1), net.s0, rtol=0.01)


def test_floor_validation():
    for f in (-0.1, 1.1):
        with pytest.raises(ValueError, match="floor"):
            make_net(np.zeros((3, 3)), floor=f)


# --- ticket 03: cost -------------------------------------------------------------------------------------------------

def test_cost_lowers_the_stationary_weight_to_similarity_minus_cost():
    net = make_net(sym(2, [(0, 1, 1.0)]), phi=0.5, cost=0.2, w_min=0.01)
    for t in range(60):
        step(net, [0.0, 0.0], t=t)
    assert net.adjacency[0, 1] == pytest.approx(0.8)


def test_cost_cuts_links_with_similarity_below_cost_plus_w_min():
    # delta chosen so that T = 0.25; with c = 0.2, T' = 0.05 < w_min = 0.1: a new link stays at 0, a free one grows.
    delta = 0.5 + 0.001 * np.log(3)
    focal = [0.0, delta]
    kw = dict(phi=0.5, w_min=0.1)
    assert step(make_net(np.zeros((2, 2)), **kw), focal)[0, 1] == pytest.approx(0.125)
    assert step(make_net(np.zeros((2, 2)), cost=0.2, **kw), focal)[0, 1] == 0.0
    assert step(make_net(np.zeros((2, 2)), cost=0.1, **kw), focal)[0, 1] == pytest.approx(0.075)  # T' = 0.15 >= w_min


def test_cost_cut_reads_the_cost_adjusted_target():
    delta = 0.5 + 0.001 * np.log(3)  # T = 0.25
    net = make_net(sym(2, [(0, 1, 0.5)]), phi=1.0, cost=0.2, w_min=0.1)  # new = T' = 0.05 < 0.1 and decreased
    assert step(net, [0.0, delta])[0, 1] == 0.0
    net = make_net(sym(2, [(0, 1, 0.5)]), phi=1.0, cost=0.1, w_min=0.1)  # T' = 0.15 >= 0.1 survives
    assert step(net, [0.0, delta])[0, 1] == pytest.approx(0.15)


def test_cost_does_not_turn_weak_ties_into_dissent():
    # Tie 0-1: T = 0.75 > 1/2 but T' = 0.45 < 1/2 with c = 0.3. Its share under T' would be 0.1 / 1.1 <= theta = 0.2,
    # so classifying by T' would freeze it at 0.1. Classified by the raw T it is no dissent and drifts towards T'.
    delta = 0.5 - 0.001 * np.log(3)  # T = 0.75
    a = sym(4, [(0, 1, 0.1), (0, 2, 1.0), (1, 3, 1.0)])
    net = make_net(a, phi=0.5, cost=0.3, tolerance=0.2)
    step(net, [0.0, delta, 0.0, delta])
    assert net.adjacency[0, 1] == pytest.approx(0.1 + 0.5 * (0.45 - 0.1))


def test_cost_validation():
    for c in (-0.1, 1.0):
        with pytest.raises(ValueError, match="cost"):
            make_net(np.zeros((3, 3)), cost=c)


# --- ticket 03: w_min any float -------------------------------------------------------------------------------------

@pytest.mark.parametrize("w_min", [0.0, -0.5, -np.inf])
def test_w_min_at_or_below_zero_never_cuts(w_min):
    net = make_net(sym(3, [(0, 1, 0.012), (0, 2, 0.5)]), phi=0.5, w_min=w_min)
    for t in range(10):
        step(net, [0.0, 1.5, 1.5], t=t)
    assert net.adjacency[0, 1] == pytest.approx(0.012 * 0.5 ** 10)
    assert net.adjacency[0, 1] > 0


def test_w_min_plus_inf_raises():
    with pytest.raises(ValueError, match="w_min"):
        make_net(np.zeros((3, 3)), w_min=float("inf"))


def test_w_min_nan_raises():
    with pytest.raises(ValueError, match="w_min"):
        make_net(np.zeros((3, 3)), w_min=float("nan"))

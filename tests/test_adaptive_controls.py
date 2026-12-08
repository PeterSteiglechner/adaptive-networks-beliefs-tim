"""Ticket 07: strength budget (Sinkhorn scaling) and permutation null.

Seam 1 (`Testbed.run`) for the budget invariants, seam 2 (`AdaptiveNetwork.update` on hand-built states) for the null.
"""

import numpy as np
import pytest

from anb.agents import ANBAgent, AgentState
from anb.model import ModelSpec
from anb.networks import AdaptiveNetwork
from anb.testbed import PressureSchedule, Testbed, TestbedConfig

N = 30


def make_state(focal_values):
    n = len(focal_values)
    beliefs = np.zeros((n, 2))
    beliefs[:, 0] = focal_values
    return AgentState(beliefs, np.zeros((n, 2, 2)), np.zeros((n, 1, 2)), np.zeros(n, dtype=np.int64))


def make_spec(n=N, link_prob=0.3, **network_kwargs):
    kwargs = {"link_prob": link_prob, "discovery": "dense", **network_kwargs}
    return ModelSpec(ANBAgent(beta=3.0, eps=1.0, init_w=0.2), AdaptiveNetwork, kwargs, n_agents=n)


def run(seed=0, **kw):
    cfg = TestbedConfig(PressureSchedule(2.0, [(4, 6)]), window_len=2, recovery=3, detail=True)
    return Testbed(make_spec(**kw), cfg).run(seed)


def initial_strength(seed, **kw):
    """s0 of the run with this seed: the initial degree, i.e. the network the run starts from."""
    return make_spec(**kw).build(np.random.default_rng(seed)).network.s0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_budget_holds_row_sums_at_every_tracked_step(seed):
    kw = dict(phi=0.3, d=0.3, sigma=0.1, budget="strength")
    result = run(seed, **kw)
    s0 = initial_strength(seed, **kw)
    for snap in result.snapshots:
        s = snap.sum(axis=1)
        live = s0 > 0
        assert live.any()
        np.testing.assert_allclose(s[live], s0[live], rtol=0.01)


def test_budget_allows_weights_above_one_and_keeps_symmetry_and_zero_diagonal():
    # d tiny: nearly all targets are ~0, so scaling has to blow the surviving links up past 1.
    result = run(1, phi=0.5, d=0.05, sigma=0.02, budget="strength")
    snaps = result.snapshots
    assert snaps.max() > 1.0
    for snap in snaps:
        np.testing.assert_array_equal(snap, snap.T)
        assert (np.diag(snap) == 0).all()
        assert (snap >= 0).all()


def test_budget_none_keeps_every_initial_tie_at_w_min_so_no_agent_with_links_is_stranded():
    # structural ties are never cut: even when every tie decays, each agent keeps at least w_min on its initial links
    result = run(1, phi=0.8, d=0.05, sigma=0.02, w_min=0.2, discovery="sampled", K=0, budget="none")
    assert result.snapshots.max() <= 1.0
    first, last = result.snapshots[0], result.snapshots[-1]
    assert ((first > 0) <= (last >= 0.2)).all()  # every initial link is still there, at least w_min
    assert (last.sum(axis=1)[first.sum(axis=1) > 0] >= 0.2).all()


def test_budget_scaling_comes_after_the_rewiring_pass():
    # Two agents far apart: the link decays, then scaling restores strength s0 = 1 on the single remaining link.
    a = np.array([[0.0, 1.0], [1.0, 0.0]])
    net = AdaptiveNetwork(a, 0.5, phi=0.5, d=0.5, sigma=1e-3, w_min=0.01, discovery="dense", budget="strength")
    net.update(make_state([0.0, 1.5]), 0, np.random.default_rng(0))
    np.testing.assert_allclose(net.adjacency, a, rtol=0.01)


def test_budget_skips_agents_without_strength():
    a = np.zeros((3, 3))
    a[0, 1] = a[1, 0] = 1.0
    net = AdaptiveNetwork(a, 0.5, phi=1.0, d=0.5, sigma=0.0, w_min=0.01, discovery="dense", budget="strength")
    # Agent 2 has s0 = 0 and stays unscaled; agent 0/1 both far from it and close to each other.
    net.update(make_state([0.0, 0.0, 1.5]), 0, np.random.default_rng(0))
    assert not np.isnan(net.adjacency).any()
    assert net.adjacency[2].sum() == 0
    np.testing.assert_allclose(net.adjacency[:2, :2], [[0, 1], [1, 0]])


def test_null_same_seed_same_result_and_seeds_differ():
    a = run(4, phi=0.3, null=True).snapshots
    b = run(4, phi=0.3, null=True).snapshots
    c = run(5, phi=0.3, null=True).snapshots
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_null_draws_from_the_run_rng_and_differs_from_the_homophilic_rule():
    n = 12
    focal = np.linspace(-1, 1, n)
    nets = [AdaptiveNetwork(np.zeros((n, n)), 0.5, phi=0.5, d=0.5, sigma=0.1, discovery="dense", null=nl)
            for nl in (False, True)]
    rngs = [np.random.default_rng(3), np.random.default_rng(3)]
    for net, rng in zip(nets, rngs):
        net.update(make_state(focal), 0, rng)
    assert not np.array_equal(nets[0].adjacency, nets[1].adjacency)
    # the null consumed one extra permutation from the stream
    assert rngs[0].bit_generator.state != rngs[1].bit_generator.state


@pytest.mark.slow
def test_null_matches_target_distribution_and_decouples_from_actual_distance():
    n, reps = 40, 200
    base = np.random.default_rng(0).choice(np.linspace(-1, 1, 21), size=n)
    iu = np.triu_indices(n, 1)
    actual_delta = np.abs(base[:, None] - base[None, :])[iu]
    corrs, sorted_null, sorted_hom = [], [], []
    for seed in range(reps):
        out = {}
        for null in (False, True):
            net = AdaptiveNetwork(np.zeros((n, n)), 0.5, phi=1.0, d=0.5, sigma=0.2, w_min=0.01, discovery="dense", null=null)
            net.update(make_state(base), 0, np.random.default_rng(seed))
            out[null] = net.adjacency[iu]
        corrs.append(np.corrcoef(out[True], actual_delta)[0, 1])
        sorted_null.append(np.sort(out[True]))
        sorted_hom.append(np.sort(out[False]))
    # the null draws its weights from the same distribution as the homophilic rule
    assert np.mean(sorted_null, axis=0) == pytest.approx(np.mean(sorted_hom, axis=0), abs=0.03)
    # homophilic weights track actual distance strongly, the null's do not
    hom_corr = np.corrcoef(out[False], actual_delta)[0, 1]
    assert hom_corr < -0.8
    assert abs(np.mean(corrs)) < 0.03


def test_budget_skips_an_agent_whose_strength_dropped_to_zero():
    # Agent 2's only link (to 1) is acquired and far apart, so it decays to 0 and its strength hits 0 although s0 = 1.
    # Without the skip, sqrt(s0 / 0) = inf and inf * 0 would turn rows into NaN.
    a = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    net = AdaptiveNetwork(a, 0.5, phi=1.0, d=0.5, sigma=0.0, w_min=0.01, discovery="sampled", K=0, budget="strength")
    net.adjacency[1, 2] = net.adjacency[2, 1] = 1.0
    net.s0 = np.array([1.0, 1.0, 1.0])  # the surviving dyad 0-1 can hold s0 = 1 each
    net.update(make_state([0.0, 0.0, 3.0]), 0, np.random.default_rng(0))
    assert not np.isnan(net.adjacency).any()
    assert net.adjacency[2].sum() == 0
    np.testing.assert_allclose(net.adjacency[:2, :2], [[0, 1], [1, 0]])  # 0 and 1 are rescaled back to s0 = 1


def test_budget_warns_when_it_cannot_be_met_on_the_current_support():
    # A dyad with different s0 can never satisfy both row sums.
    a = np.array([[0.0, 1.0], [1.0, 0.0]])
    net = AdaptiveNetwork(a, 0.5, phi=1.0, d=0.5, sigma=0.0, discovery="dense", budget="strength")
    net.s0 = np.array([1.0, 2.0])
    with pytest.warns(RuntimeWarning, match="budget"):
        net.update(make_state([0.0, 0.0]), 0, np.random.default_rng(0))


def test_budget_does_not_warn_when_it_is_met(recwarn):
    run(0, phi=0.3, d=0.3, sigma=0.1, budget="strength")
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning) and "budget" in str(w.message)]

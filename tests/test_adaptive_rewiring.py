"""Ticket 02: dense homophilic rewiring through `AdaptiveNetwork.update(state, t, rng)` on hand-built states."""

import numpy as np
import pytest

from anb.agents import AgentState
from anb.networks import AdaptiveNetwork


def make_state(focal_values):
    """An `AgentState` with M = 2 beliefs, focal belief 0, and the given focal values."""
    n = len(focal_values)
    beliefs = np.zeros((n, 2))
    beliefs[:, 0] = focal_values
    return AgentState(beliefs, np.zeros((n, 2, 2)), np.zeros((n, 1, 2)), np.zeros(n, dtype=np.int64))


def make_net(adjacency, **kw):
    adjacency = np.array(adjacency, dtype=float)
    kw.setdefault("discovery", "dense")
    return AdaptiveNetwork(adjacency, 0.5, **kw)


def zeros(n):
    return np.zeros((n, n))


def test_each_pair_updates_at_most_once_per_step():
    n = 6
    net = make_net(zeros(n), phi=0.3, d=0.5, sigma=1e-3)  # everyone identical: T = 1
    net.update(make_state(np.zeros(n)), 0, np.random.default_rng(0))
    off = ~np.eye(n, dtype=bool)
    assert np.array_equal(net.adjacency[off], np.full(n * (n - 1), 0.3))


def test_growing_link_below_w_min_stays_positive():
    net = make_net(zeros(3), phi=0.005, w_min=0.01, d=0.5, sigma=1e-3)
    net.update(make_state(np.zeros(3)), 0, np.random.default_rng(0))
    assert (net.adjacency[~np.eye(3, dtype=bool)] == 0.005).all()


def test_decaying_link_crossing_w_min_becomes_exactly_zero():
    # A = 0.012, target 0 (far apart), phi = 0.5 -> 0.006 < w_min; a link at 0.5 only decays to 0.25.
    a = zeros(3)
    a[0, 1] = a[1, 0] = 0.012
    a[0, 2] = a[2, 0] = 0.5
    net = make_net(a, phi=0.5, w_min=0.01, d=0.5, sigma=1e-3)
    net.structural[:] = False  # the hand-built links stand for acquired ties; structural ones are never cut
    net.update(make_state([0.0, 1.5, 1.5]), 0, np.random.default_rng(0))
    assert net.adjacency[0, 1] == net.adjacency[1, 0] == 0.0
    assert net.adjacency[0, 2] == pytest.approx(0.25)


def test_dissimilar_pair_at_zero_stays_exactly_zero_after_selection():
    # sigma > 0 gives T(1.5) = exp(-10) ~ 4.5e-5 > 0, below w_min: the pair must not become a tiny permanent link.
    net = make_net(zeros(2), phi=0.5, w_min=0.01, d=0.5, sigma=0.1)
    net.update(make_state([0.0, 1.5]), 0, np.random.default_rng(0))
    assert net.adjacency[0, 1] == net.adjacency[1, 0] == 0.0


def test_similar_pair_whose_step_is_below_w_min_still_grows_from_zero():
    # T(delta = d) = 0.5 >= w_min, but phi * T = 0.005 < w_min: user story 9, the link forms and is kept.
    net = make_net(zeros(2), phi=0.01, w_min=0.01, d=0.5, sigma=0.1)
    net.update(make_state([0.0, 0.5]), 0, np.random.default_rng(0))
    assert net.adjacency[0, 1] == net.adjacency[1, 0] == pytest.approx(0.005)


def test_growing_link_with_target_below_w_min_is_cut():
    # A = 0.001 would grow towards T = 0.005 < w_min (0.003), still below w_min: it is cut.
    a = zeros(2)
    a[0, 1] = a[1, 0] = 0.001
    sigma = 0.1
    delta = 0.5 + sigma * np.log(1 / 0.005 - 1)  # T(delta) = 0.005
    net = make_net(a, phi=0.5, w_min=0.01, d=0.5, sigma=sigma)
    net.structural[:] = False  # the hand-built links stand for acquired ties; structural ones are never cut
    net.update(make_state([0.0, delta]), 0, np.random.default_rng(0))
    assert net.adjacency[0, 1] == net.adjacency[1, 0] == 0.0


def test_growing_link_with_target_above_w_min_is_kept_below_w_min():
    a = zeros(2)
    a[0, 1] = a[1, 0] = 0.001
    net = make_net(a, phi=0.01, w_min=0.01, d=0.5, sigma=0.1)  # T = 0.5, A -> 0.001 + 0.01 * 0.499
    net.structural[:] = False  # the hand-built links stand for acquired ties; structural ones are never cut
    net.update(make_state([0.0, 0.5]), 0, np.random.default_rng(0))
    assert 0.001 < net.adjacency[0, 1] < 0.01


def test_null_cut_off_uses_the_permuted_target():
    # Beliefs are two clusters 1.5 apart. Under the null the pair distances come from a permutation of them, so
    # a pair gets T ~ 1 (same side) or T ~ 4.5e-5 (opposite sides) whatever its real distance. The second kind
    # is cut to exactly 0, the first grows to phi * T = 0.5. Nothing sits in between.
    n = 8
    focal = np.array([0.0] * 4 + [1.5] * 4)
    net = make_net(zeros(n), phi=0.5, w_min=0.01, d=0.5, sigma=0.1, null=True)
    net.update(make_state(focal), 0, np.random.default_rng(1))
    positive = net.adjacency[net.adjacency > 0]
    assert len(positive) > 0
    assert (positive > 0.4).all()  # no tiny weight survives


@pytest.mark.parametrize("seed", range(3))
def test_hard_step_with_phi_one_gives_exact_zero_one_links(seed):
    n = 10
    rng = np.random.default_rng(seed)
    focal = rng.choice(np.linspace(-1, 1, 21), size=n)
    start = rng.random((n, n))
    start = np.triu(start, 1) + np.triu(start, 1).T
    net = make_net(start, phi=1.0, d=0.7, sigma=0.0)
    net.structural[:] = False  # the hand-built links stand for acquired ties; structural ones are never cut
    net.update(make_state(focal), 0, rng)
    delta = np.abs(focal[:, None] - focal[None, :])
    expected = (delta < 0.7).astype(float)
    np.fill_diagonal(expected, 0.0)
    assert np.array_equal(net.adjacency, expected)


def test_dense_discovery_reaches_every_pair():
    n = 8
    net = make_net(zeros(n), phi=0.5, d=2.5, sigma=0.0)
    net.update(make_state(np.linspace(-1, 1, n)), 0, np.random.default_rng(1))
    off = ~np.eye(n, dtype=bool)
    assert (net.adjacency[off] == 0.5).all()


@pytest.mark.parametrize("null", [False, True])
@pytest.mark.parametrize("sigma", [0.0, 0.2])
def test_adjacency_stays_symmetric_zero_diagonal_in_unit_interval(null, sigma):
    n = 15
    rng = np.random.default_rng(3)
    net = AdaptiveNetwork.build(n, rng, link_prob=0.3, phi=0.3, d=0.6, sigma=sigma, null=null, discovery="dense")
    state = make_state(rng.uniform(-1, 1, n))
    for t in range(10):
        net.update(state, t, rng)
        a = net.adjacency
        assert np.array_equal(a, a.T)
        assert (np.diag(a) == 0).all()
        assert a.min() >= 0 and a.max() <= 1


def test_no_rewiring_from_rewire_until_leaves_adjacency_and_rng_unchanged():
    n = 6
    net = make_net(np.ones((n, n)) - np.eye(n), phi=0.5, rewire_until=4)
    rng = np.random.default_rng(0)
    before, a0 = rng.bit_generator.state, net.adjacency.copy()
    net.update(make_state(np.linspace(-1, 1, n)), 4, rng)
    net.update(make_state(np.linspace(-1, 1, n)), 9, rng)
    assert rng.bit_generator.state == before
    assert np.array_equal(net.adjacency, a0)
    net.update(make_state(np.linspace(-1, 1, n)), 3, rng)
    assert not np.array_equal(net.adjacency, a0)


def test_update_never_modifies_the_agent_state():
    n = 8
    rng = np.random.default_rng(0)
    state = make_state(rng.uniform(-1, 1, n))
    snapshot = [x.copy() for x in (state.beliefs, state.edge_weights, state.delta_memory, state.focal)]
    net = AdaptiveNetwork.build(n, rng, link_prob=0.5, phi=0.4, discovery="dense", null=True)
    net.update(state, 0, rng)
    for before, after in zip(snapshot, (state.beliefs, state.edge_weights, state.delta_memory, state.focal)):
        assert np.array_equal(before, after)


def test_same_seed_gives_same_rewiring():
    n = 12
    focal = np.random.default_rng(9).uniform(-1, 1, n)
    out = []
    for _ in range(2):
        rng = np.random.default_rng(4)
        net = AdaptiveNetwork.build(n, rng, link_prob=0.3, phi=0.3, discovery="dense")
        net.update(make_state(focal), 0, rng)
        out.append(net.adjacency)
    assert np.array_equal(*out)


def test_null_uses_shuffled_focal_beliefs():
    # Hard step, phi = 1: homophilic links are exactly 'delta < d' on real beliefs; the null's are not.
    n = 20
    focal = np.linspace(-1, 1, n)
    delta = np.abs(focal[:, None] - focal[None, :])
    real = (delta < 0.3).astype(float)
    np.fill_diagonal(real, 0.0)
    net = make_net(zeros(n), phi=1.0, d=0.3, sigma=0.0, null=True)
    net.update(make_state(focal), 0, np.random.default_rng(0))
    assert not np.array_equal(net.adjacency, real)
    assert net.adjacency.sum() == pytest.approx(real.sum())  # a permutation keeps the pair distances' multiset


def test_null_weights_do_not_follow_actual_distance():
    n = 40
    focal = np.random.default_rng(5).uniform(-1, 1, n)
    delta = np.abs(focal[:, None] - focal[None, :])
    iu = np.triu_indices(n, 1)
    corr = []
    for seed in range(5):
        net = make_net(zeros(n), phi=1.0, d=0.5, sigma=0.0, null=True)
        net.update(make_state(focal), 0, np.random.default_rng(seed))
        corr.append(np.corrcoef(net.adjacency[iu], delta[iu])[0, 1])
    assert abs(np.mean(corr)) < 0.1


def test_integer_and_bool_adjacency_are_converted_to_float():
    for dtype in (np.int64, bool):
        a = (np.ones((3, 3)) - np.eye(3)).astype(dtype)
        net = AdaptiveNetwork(a, 0.5, phi=0.5, discovery="dense", d=0.5, sigma=0.0)
        assert net.adjacency.dtype == np.float64
        net.update(make_state([-1.0, 0.0, 1.0]), 0, np.random.default_rng(0))
        # pair (0, 2) is far apart: target 0, so the link decays to 0.5, not truncated to 0 or left at True
        assert net.adjacency[0, 2] == pytest.approx(0.5)


@pytest.mark.parametrize("sigma", [0.3, 0.5])
def test_smooth_target_is_logistic_in_distance_over_sigma(sigma):
    d, phi = 0.4, 1.0
    focal = np.array([0.0, 0.0 + d, 0.0 + d + sigma, 1.0])
    net = make_net(zeros(4), phi=phi, d=d, sigma=sigma)
    net.update(make_state(focal), 0, np.random.default_rng(0))
    delta = np.abs(focal[:, None] - focal[None, :])
    expected = 1.0 / (1.0 + np.exp((delta - d) / sigma))
    np.fill_diagonal(expected, 0.0)
    assert net.adjacency == pytest.approx(expected)
    assert net.adjacency[0, 1] == pytest.approx(0.5)  # delta == d
    assert net.adjacency[0, 2] == pytest.approx(1 / (1 + np.exp(1.0)))  # delta - d == sigma


def test_focal_belief_is_read_through_each_agents_focal_index():
    # Agent 0 and 1 have focal belief index 1 (values 0 and 0.05), agent 2 has index 0 (value 1).
    # beliefs[:, 0] is equal for everyone, so reading column 0 would link all pairs.
    beliefs = np.array([[0.9, 0.0], [0.9, 0.05], [1.0, -1.0]])
    state = AgentState(beliefs, np.zeros((3, 2, 2)), np.zeros((3, 1, 2)), np.array([1, 1, 0]))
    net = make_net(zeros(3), phi=1.0, d=0.5, sigma=0.0)
    net.update(state, 0, np.random.default_rng(0))
    expected = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=float)
    assert np.array_equal(net.adjacency, expected)


@pytest.mark.parametrize("seed", [0, 1])
def test_default_sampled_run_leaves_no_tiny_links_and_density_does_not_climb_to_one(seed):
    # Before the cut-off rule, with sigma > 0 every selected pair became a permanent tiny link: density 0.10 -> 0.86.
    from anb.agents import ANBAgent
    from anb.model import ModelSpec
    from anb.testbed import PressureSchedule, Testbed, TestbedConfig

    n = 40
    spec = ModelSpec(ANBAgent(beta=3.0, eps=1.0, init_w=0.2), AdaptiveNetwork, {"link_prob": 0.1}, n_agents=n)
    result = Testbed(spec, TestbedConfig(PressureSchedule(2.0, [(101, 150)]))).run(seed)
    iu = np.triu_indices(n, 1)
    final = result.snapshots[-1][iu]
    assert ((final > 0) & (final < 0.01)).sum() == 0
    density = (result.snapshots[:, iu[0], iu[1]] > 0).mean(axis=1)
    assert density.max() < 0.7  # measured about 0.5; the old rule gave 0.86

"""Ticket 03: sampled discovery (K candidates, friend of a friend vs stranger) on hand-built graphs."""

import numpy as np
import pytest

from anb.agents import ANBAgent, AgentState
from anb.model import ModelSpec
from anb.networks import AdaptiveNetwork
from anb.testbed import PressureSchedule, Testbed, TestbedConfig


def make_state(n):
    """Everyone has the same focal belief, so with a wide confidence bound every pair has target 1."""
    return AgentState(np.zeros((n, 2)), np.zeros((n, 2, 2)), np.zeros((n, 1, 2)), np.zeros(n, dtype=np.int64))


def make_net(adjacency, **kw):
    kw.setdefault("phi", 1.0)
    kw.setdefault("d", 3.0)
    kw.setdefault("sigma", 0.0)
    kw.setdefault("w_min", 0.0)
    return AdaptiveNetwork(np.array(adjacency, dtype=float), 0.5, discovery="sampled", **kw)


def path(n, extra=0):
    a = np.zeros((n + extra, n + extra))
    for i in range(n - 1):
        a[i, i + 1] = a[i + 1, i] = 1.0
    return a


def run_update(net, seed=0):
    net.update(make_state(net.adjacency.shape[0]), 0, np.random.default_rng(seed))
    return net.adjacency


def two_components():
    """Path 0-1-2 and the pair 3-4: the only friend-of-friend pair is (0, 2), and nobody is isolated."""
    base = path(3, extra=2)
    base[3, 4] = base[4, 3] = 1.0
    return base


def test_q_one_only_friends_of_friends_gain_weight():
    base = two_components()
    for seed in range(60):
        a = run_update(make_net(base, K=3, q=1.0), seed)
        new = np.triu((a > 0) & (base == 0))
        assert {(int(i), int(k)) for i, k in zip(*np.nonzero(new))} <= {(0, 2)}
    assert (0, 2) in {(0, 2) for seed in range(60) if run_update(make_net(base, K=3, q=1.0), seed)[0, 2] > 0}


def test_q_zero_gains_come_from_strangers_across_components():
    base = two_components()
    crossed = 0
    for seed in range(60):
        a = run_update(make_net(base, K=3, q=0.0), seed)
        crossed += bool(((a > 0) & (base == 0))[:3, 3:].any())
    assert crossed > 30  # a uniform stranger lands in the other component most of the time


def test_isolated_agent_with_q_one_still_gets_candidates():
    n = 6
    a = run_update(make_net(np.zeros((n, n)), K=2, q=1.0), 0)
    assert (a > 0).any()
    # every agent looked at K = 2 candidates and was itself a candidate for others: no agent stays isolated here
    # unless all its own draws were skipped, which cannot happen for 2 draws among 5 strangers and no done pairs
    # for the first agent in the order, so at least that agent has two links
    assert (np.count_nonzero(a, axis=1) >= 1).sum() >= 3


def test_k_zero_updates_only_existing_neighbour_pairs():
    base = path(5)
    base[0, 1] = base[1, 0] = 0.4  # will move to target 1
    for seed in range(10):
        a = run_update(make_net(base, K=0, q=0.5), seed)
        assert np.array_equal(a > 0, base > 0)
        assert a[0, 1] == 1.0 and a[1, 2] == 1.0


def test_each_pair_updates_at_most_once_per_step_under_sampling():
    n = 10
    for seed in range(20):
        a = run_update(make_net(np.zeros((n, n)), phi=0.3, K=4, q=0.5), seed)
        assert set(np.unique(a)) <= {0.0, 0.3}  # a double update would give 0.51


def test_each_pair_updates_at_most_once_with_neighbours_and_candidates():
    n = 8
    base = np.ones((n, n)) - np.eye(n)  # complete graph at weight 1; target 0 for far apart agents
    state = make_state(n)
    state.beliefs[:, 0] = np.where(np.arange(n) < n // 2, -1.0, 1.0)  # two camps, delta = 2 across
    net = make_net(base, phi=0.5, d=0.5, K=5, q=0.5, w_min=0.0)
    net.update(state, 0, np.random.default_rng(1))
    cross = net.adjacency[: n // 2, n // 2 :]
    assert np.allclose(cross, 0.5)  # exactly one halving per cross pair
    within = net.adjacency[: n // 2, : n // 2]
    assert np.allclose(within[~np.eye(n // 2, dtype=bool)], 1.0)


def test_decaying_link_below_w_min_is_cut_and_growing_link_is_not():
    a = np.zeros((4, 4))
    a[0, 1] = a[1, 0] = 0.012  # decays towards 0 (far apart) -> 0.006 < w_min -> 0
    state = make_state(4)
    state.beliefs[:, 0] = [0.0, 1.5, 0.0, 0.0]
    net = make_net(a, phi=0.5, d=0.5, K=3, q=0.5, w_min=0.01)
    net.update(state, 0, np.random.default_rng(0))
    assert net.adjacency[0, 1] == net.adjacency[1, 0] == 0.0
    grown = net.adjacency[2:, 2:]
    assert (grown[~np.eye(2, dtype=bool)] <= 0.5).all()
    net2 = make_net(np.zeros((4, 4)), phi=0.005, K=3, q=0.5, w_min=0.01)
    net2.update(make_state(4), 0, np.random.default_rng(0))
    assert net2.adjacency[net2.adjacency > 0].min() == 0.005  # growth below w_min survives


@pytest.mark.parametrize("budget_null", [(False,), (True,)])
def test_invariants_hold_over_many_sampled_steps(budget_null):
    (null,) = budget_null
    n = 20
    rng = np.random.default_rng(3)
    net = AdaptiveNetwork.build(n, rng, link_prob=0.2, phi=0.3, d=0.6, sigma=0.2, K=3, q=0.5, null=null)
    state = make_state(n)
    state.beliefs[:, 0] = rng.uniform(-1, 1, n)
    for t in range(30):
        net.update(state, t, rng)
        a = net.adjacency
        assert np.array_equal(a, a.T)
        assert (np.diag(a) == 0).all()
        assert a.min() >= 0 and a.max() <= 1


def test_same_seed_same_sampled_rewiring():
    out = []
    for _ in range(2):
        rng = np.random.default_rng(4)
        net = AdaptiveNetwork.build(15, rng, link_prob=0.2, phi=0.3, K=3, q=0.5)
        state = make_state(15)
        state.beliefs[:, 0] = np.linspace(-1, 1, 15)
        net.update(state, 0, rng)
        out.append(net.adjacency)
    assert np.array_equal(*out)


def test_sampled_run_through_the_testbed_keeps_the_network_valid():
    spec = ModelSpec(
        agent=ANBAgent(beta=3.0, eps=1.0, init_w=0.2),
        network_cls=AdaptiveNetwork,
        network_kwargs={"link_prob": 0.3, "phi": 0.2, "K": 2, "q": 0.5},
        n_agents=12,
    )
    cfg = TestbedConfig(PressureSchedule(2.0, [(4, 6)]), window_len=2, recovery=3, detail=True)
    a = Testbed(spec, cfg).run(3).frame
    b = Testbed(spec, cfg).run(3).frame
    assert a.equals(b)
    assert not a.equals(Testbed(spec, cfg).run(4).frame)


@pytest.mark.slow
def test_friend_of_friend_introductions_follow_link_weight():
    # Agent 0 has a strong tie to 1 and a weak tie to 2; 1 knows 3, 2 knows 4. phi is tiny so weights hardly move,
    # and any positive entry for a non-neighbour pair is an introduction.
    base = np.zeros((5, 5))
    for i, k, w in [(0, 1, 1.0), (0, 2, 0.1), (1, 3, 1.0), (2, 4, 1.0)]:
        base[i, k] = base[k, i] = w
    hits = np.zeros(2)
    for seed in range(600):
        a = run_update(make_net(base, phi=1e-3, K=1, q=1.0), seed)
        hits += [a[0, 3] > 0, a[0, 4] > 0]
    assert hits[0] > 3 * hits[1] > 0

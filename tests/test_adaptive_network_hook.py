"""Ticket 01: the per-step network hook, `AdaptiveNetwork.build` and the static limit (φ = 0)."""

import numpy as np
import pytest

from anb.agents import ANBAgent
from anb.model import ModelSpec
from anb.networks import AdaptiveNetwork, ErdosRenyiNetwork
from anb.testbed import PressureSchedule, Testbed, TestbedConfig

N = 12


def spec_for(network_cls, **network_kwargs):
    return ModelSpec(
        agent=ANBAgent(beta=3.0, eps=1.0, init_w=0.2),
        network_cls=network_cls,
        network_kwargs={"link_prob": 0.3, **network_kwargs},
        n_agents=N,
    )


def config():
    return TestbedConfig(PressureSchedule(2.0, [(4, 6)]), window_len=2, recovery=3, detail=True)


def test_static_limit_frames_are_exactly_equal():
    static = Testbed(spec_for(ErdosRenyiNetwork), config()).run(5).frame
    adaptive = Testbed(spec_for(AdaptiveNetwork, phi=0.0), config()).run(5).frame
    assert static.equals(adaptive)


def test_static_update_is_a_noop_that_draws_nothing():
    rng = np.random.default_rng(0)
    model = spec_for(ErdosRenyiNetwork).build(rng)
    before, a0 = rng.bit_generator.state, model.network.adjacency.copy()
    model.network.update(model.state, 3, rng)
    assert rng.bit_generator.state == before
    assert np.array_equal(model.network.adjacency, a0)


def test_build_matches_erdos_renyi_draws_and_stores_initial_strength():
    er = ErdosRenyiNetwork.build(N, np.random.default_rng(2), link_prob=0.3)
    ad = AdaptiveNetwork.build(N, np.random.default_rng(2), link_prob=0.3)
    assert np.array_equal(er.adjacency, ad.adjacency)
    assert np.array_equal(ad.s0, er.adjacency.sum(axis=1))


def test_defaults_are_the_documented_ones():
    net = AdaptiveNetwork.build(N, np.random.default_rng(0), link_prob=0.3)
    assert (net.phi, net.d, net.sigma, net.w_min) == (0.05, 0.5, 0.1, 0.01)
    assert (net.discovery, net.K, net.q, net.budget, net.null, net.rewire_until) == ("sampled", 2, 0.5, "none", False, None)


@pytest.mark.parametrize(
    "bad",
    [{"phi": -0.1}, {"phi": 1.1}, {"sigma": -1.0}, {"discovery": "all"}, {"budget": "x"}, {"K": -1},
     {"d": -0.1}, {"rewire_until": -1}, {"rewire_until": -5}, {"rewire_until": 50.5}],
)
def test_invalid_values_raise_at_build(bad):
    with pytest.raises(ValueError):
        AdaptiveNetwork.build(N, np.random.default_rng(0), link_prob=0.3, **bad)


@pytest.mark.parametrize("kwargs", [{"d": 0.0}, {"rewire_until": 0}, {"rewire_until": 101}, {"rewire_until": 50.0}])
def test_boundary_values_are_accepted(kwargs):
    net = AdaptiveNetwork.build(N, np.random.default_rng(0), link_prob=0.3, **kwargs)
    assert net.rewire_until is None or isinstance(net.rewire_until, int)


def test_sigma_zero_is_accepted():
    AdaptiveNetwork.build(N, np.random.default_rng(0), link_prob=0.3, sigma=0.0)


@pytest.mark.parametrize("kwargs", [{"phi": 0.0}, {"phi": 0.5, "rewire_until": 3}])
def test_update_without_rewiring_leaves_adjacency_and_rng_alone(kwargs):
    rng = np.random.default_rng(0)
    model = spec_for(AdaptiveNetwork, **kwargs).build(rng)
    before, a0 = rng.bit_generator.state, model.network.adjacency.copy()
    t = 3 if "rewire_until" in kwargs else 1
    model.network.update(model.state, t, rng)
    assert rng.bit_generator.state == before
    assert np.array_equal(model.network.adjacency, a0)


def test_model_step_calls_network_update_after_the_sweep_with_the_same_rng():
    calls = []
    rng = np.random.default_rng(0)
    model = spec_for(ErdosRenyiNetwork).build(rng)
    model.agent.sweep = lambda *a, **k: calls.append("sweep")
    model.network.update = lambda state, t, r: calls.append(("update", state is model.state, t, r is rng))
    model.step(4, 2.0, rng)
    assert calls == ["sweep", ("update", True, 4, True)]

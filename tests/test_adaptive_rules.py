"""Adaptive network v4: one threshold `w_min` (structural floor and acquired cut-off), no tolerance, split budget or cost.

Seam 1 (`AdaptiveNetwork.update` on hand-built states). `tests/data/adaptive_defaults_golden.npz` locks the default
dynamics bit for bit; regenerate it after an intended model change with `python tests/test_adaptive_rules.py`.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from anb.agents import AgentState
from anb.networks import AdaptiveNetwork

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


def golden_arrays():
    """Run the golden configs; per config the final adjacency and the next draw of the RNG (its position)."""
    got = []
    for ci, kw in enumerate(GOLDEN_CONFIGS):
        rng = np.random.default_rng(ci)
        net = AdaptiveNetwork.build(40, rng, 0.2, **kw)
        for t in range(6):
            beliefs = np.zeros((40, 2))
            beliefs[:, 0] = rng.normal(size=40)
            state = AgentState(beliefs, np.zeros((40, 2, 2)), np.zeros((40, 1, 2)), np.zeros(40, dtype=np.int64))
            net.update(state, t, rng)
        got += [net.adjacency.copy(), np.array([rng.random()])]
    return got


def test_defaults_reproduce_the_recorded_adjacencies_and_rng_stream_bit_for_bit():
    golden = np.load(GOLDEN)
    expected = [golden[f"arr_{i}"] for i in range(len(golden.files))]
    for e, g in zip(expected, golden_arrays(), strict=True):
        if os.environ.get("NUMBA_DISABLE_JIT") == "1":  # the goldens come from compiled code: libm/FMA differ by an ulp
            np.testing.assert_allclose(e, g, rtol=1e-12, atol=1e-15)
        else:
            np.testing.assert_array_equal(e, g)


# --- the merged w_min rule ----------------------------------------------------------------------------------------

FAR = [0.0, 1.5, 1.5, 1.5]  # agent 0 far from everybody (target 0), the others together
DELTA_T01 = 0.5 + 0.001 * np.log(9)  # sigma = 1e-3, d = 0.5: T = 0.1


def test_default_w_min_is_0_1():
    assert make_net(np.zeros((3, 3))).w_min == 0.1


def test_structural_ties_stay_at_least_w_min_and_are_never_cut_even_with_target_zero():
    net = make_net(sym(3, [(0, 1, 1.0)]), phi=0.5, w_min=0.3)
    for t in range(30):
        step(net, [0.0, 1.5, 0.0], t=t)
        assert net.adjacency[0, 1] >= 0.3
    assert net.adjacency[0, 1] == net.adjacency[1, 0] == 0.3


def test_an_acquired_tie_below_w_min_is_cut_when_it_decreases():
    net = make_net(sym(3, [(0, 1, 1.0)]), phi=0.5, w_min=0.2)
    net.adjacency[0, 2] = net.adjacency[2, 0] = 0.3  # acquired: 0.3 -> 0.15 < 0.2 and decreasing
    step(net, [0.0, 0.0, 1.5])
    assert net.adjacency[0, 2] == net.adjacency[2, 0] == 0.0


def test_an_acquired_tie_that_grows_towards_a_target_below_w_min_is_cut():
    net = make_net(sym(3, [(0, 1, 1.0)]), phi=0.5, w_min=0.2)
    net.adjacency[0, 2] = net.adjacency[2, 0] = 0.01  # grows to 0.055 < 0.2 but T = 0.1 < w_min
    step(net, [0.0, 0.0, DELTA_T01])
    assert net.adjacency[0, 2] == net.adjacency[2, 0] == 0.0


def test_an_acquired_tie_grows_through_the_range_below_w_min_towards_a_similar_partner():
    net = make_net(sym(3, [(0, 1, 1.0)]), phi=0.1, w_min=0.2)
    focal = [0.0, 0.0, 0.0]
    step(net, focal)
    assert net.adjacency[0, 2] == pytest.approx(0.1)  # from 0, below w_min but heading for T = 1
    step(net, focal, t=1)
    assert net.adjacency[0, 2] == pytest.approx(0.19)
    step(net, focal, t=2)
    assert net.adjacency[0, 2] == pytest.approx(0.271)


def test_structural_mask_is_the_initial_links_and_ignores_the_null():
    a = sym(6, [(0, 1, 1.0), (2, 3, 1.0)])
    net = make_net(a, phi=0.5, null=True, w_min=0.25)
    np.testing.assert_array_equal(net.structural, a > 0)
    rng = np.random.default_rng(1)
    for t in range(40):
        net.update(make_state(rng.normal(size=6)), t, rng)
        assert net.adjacency[0, 1] >= 0.25 and net.adjacency[2, 3] >= 0.25
    np.testing.assert_array_equal(net.structural, a > 0)


def test_w_min_is_applied_before_the_budget_so_a_scaled_structural_tie_may_end_below_it():
    net = make_net(sym(3, [(0, 1, 1.0), (1, 2, 1.0)]), phi=1.0, w_min=0.3, budget="strength")
    net.s0 = np.array([0.1, 1.1, 1.0])
    step(net, [1.5, 0.0, 0.0])  # 0-1 decays to 0, is lifted to 0.3, then scaled to row 0's budget 0.1
    assert net.adjacency[0, 1] == pytest.approx(0.1, rel=0.01) and net.adjacency[0, 1] < 0.3
    assert net.adjacency[1, 2] == pytest.approx(1.0, rel=0.01)


@pytest.mark.parametrize("w_min", [0.0, -0.1, -np.inf, np.inf, np.nan, 1.5, np.array([0.1, 0.1, 0.1])])
def test_invalid_w_min_raises(w_min):
    with pytest.raises(ValueError, match="w_min"):
        make_net(np.zeros((3, 3)), w_min=w_min)


def test_w_min_one_is_accepted():
    assert make_net(np.zeros((3, 3)), w_min=1).w_min == 1


@pytest.mark.parametrize("name", ["tolerance", "cost", "floor"])
def test_removed_parameters_are_unknown_keywords(name):
    with pytest.raises(TypeError):
        make_net(np.zeros((3, 3)), **{name: 0.1})


def test_the_split_budget_is_gone_and_the_error_lists_the_remaining_budgets():
    with pytest.raises(ValueError, match="none.*strength"):
        make_net(np.zeros((3, 3)), budget="split")


if __name__ == "__main__":  # regenerate the golden file: python tests/test_adaptive_rules.py
    np.savez(GOLDEN, *golden_arrays())
    print(f"wrote {GOLDEN}")

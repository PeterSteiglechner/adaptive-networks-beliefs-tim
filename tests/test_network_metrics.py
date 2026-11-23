"""Ticket 06: per-agent network metrics (seam 1: `Testbed.run` columns vs snapshots; seam 2: metrics on a hand-built state)."""

import numpy as np
import pytest

from anb.agents import ANBAgent, AgentState
from anb.metrics import (
    NetworkHomophily,
    NetworkMaxWeight,
    NetworkStrength,
    StepContext,
    default_metrics,
    network_metrics,
)
from anb.model import ANBModel, ModelSpec
from anb.networks import AdaptiveNetwork, ErdosRenyiNetwork
from anb.testbed import PressureSchedule, Testbed, TestbedConfig

N = 12
NEW = ["soc_strength", "soc_homophily", "soc_max_w"]


def hand_model(adjacency, focal_beliefs):
    n = len(focal_beliefs)
    beliefs = np.column_stack([focal_beliefs, np.zeros(n)])
    state = AgentState(beliefs, np.zeros((n, 2, 2)), np.zeros((n, 1, 2)), np.zeros(n, dtype=np.int64))
    network = ErdosRenyiNetwork(np.asarray(adjacency, dtype=float), 0.5)
    return ANBModel(ANBAgent(), network, state, rho=1 / 3)


def ctx_for(model):
    return StepContext(model, 0, 0.0)


# A: agent 0 -- 1 (w 0.5), 0 -- 2 (w 0.25); agent 3 isolated.
A = np.array([
    [0, 0.5, 0.25, 0],
    [0.5, 0, 0, 0],
    [0.25, 0, 0, 0],
    [0, 0, 0, 0],
])
X = np.array([0.4, -0.2, 1.0, 0.7])


def test_metrics_on_a_hand_built_state():
    ctx = ctx_for(hand_model(A, X))

    np.testing.assert_allclose(NetworkStrength().compute(ctx), [0.75, 0.5, 0.25, 0.0])
    np.testing.assert_allclose(NetworkMaxWeight().compute(ctx), [0.5, 0.5, 0.25, 0.0])
    expected = [(0.5 * 0.6 + 0.25 * 0.6) / 0.75, 0.6, 0.6, np.nan]
    np.testing.assert_allclose(NetworkHomophily().compute(ctx), expected)


def test_homophily_is_nan_only_without_links():
    out = NetworkHomophily().compute(ctx_for(hand_model(A, X)))

    assert np.isnan(out[3]) and not np.isnan(out[:3]).any()


def test_helper_appends_the_three_columns_after_the_defaults():
    names = [m.name for m in network_metrics()]

    assert names == [m.name for m in default_metrics()] + NEW


def test_default_metrics_are_unchanged():
    assert not set(NEW) & {m.name for m in default_metrics()}
    assert len(default_metrics()) == 14


def spec_for(network_cls=AdaptiveNetwork, **network_kwargs):
    kwargs = {"link_prob": 0.4, **({"discovery": "dense"} if network_cls is AdaptiveNetwork else {}), **network_kwargs}
    return ModelSpec(ANBAgent(beta=3.0, eps=1.0, init_w=0.2), network_cls, kwargs, n_agents=N)


CONFIG = TestbedConfig(PressureSchedule(2.0, [(4, 6)]), window_len=2, recovery=3, detail=True)


def run(spec, metrics, seed=0):
    return Testbed(spec, CONFIG, metrics=metrics).run(seed)


@pytest.mark.parametrize("budget", ["none", "strength"])
def test_columns_match_the_snapshots(budget):
    result = run(spec_for(phi=0.4, d=0.3, budget=budget), network_metrics(), seed=3)
    frame = result.frame

    assert list(frame.columns[:2 + 14]) == ["t", "id"] + [m.name for m in default_metrics()]
    assert list(frame.columns[2 + 14:2 + 17]) == NEW
    for k, t in enumerate(result.snapshot_times):
        rows = frame[frame.t == t].sort_values("id")
        snap = result.snapshots[k]
        np.testing.assert_allclose(rows.soc_strength.to_numpy(), snap.sum(axis=1))
        np.testing.assert_allclose(rows.soc_max_w.to_numpy(), snap.max(axis=1))
        np.testing.assert_array_equal(rows.n_nbs.to_numpy(), (snap > 0).sum(axis=1))
        x = rows.x_focal.to_numpy()
        s = snap.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            expected = (snap * np.abs(x[:, None] - x[None, :])).sum(axis=1) / s
        np.testing.assert_allclose(rows.soc_homophily.to_numpy(), expected, equal_nan=True)


def test_static_runs_keep_todays_columns():
    result = Testbed(spec_for(ErdosRenyiNetwork), CONFIG).run(0)

    assert not set(NEW) & set(result.frame.columns)


def test_network_metrics_work_on_a_static_network():
    frame = run(spec_for(ErdosRenyiNetwork), network_metrics()).frame

    assert (frame.soc_strength == frame.n_nbs).all()  # 0/1 links

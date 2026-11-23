"""phi = 0 on an `AdaptiveNetwork` is the static model in the output too: same CSV bytes, no `.npz`, no parameter columns."""

import pytest

from anb.agents import ANBAgent
from anb.io import ADAPTIVE_DEFAULTS
from anb.model import ModelSpec
from anb.networks import AdaptiveNetwork, ErdosRenyiNetwork
from anb.testbed import PressureSchedule, Testbed, TestbedConfig

N = 12


def make_testbed(network_cls, detail, metrics=None, **network_kwargs):
    spec = ModelSpec(ANBAgent(beta=3.0, eps=1.0, init_w=0.2), network_cls, {"link_prob": 0.3, **network_kwargs}, n_agents=N)
    cfg = TestbedConfig(PressureSchedule(2.0, [(4, 6)]), window_len=2, recovery=3, detail=detail)
    return Testbed(spec, cfg, metrics=metrics)


@pytest.mark.parametrize("detail", [True, False])
@pytest.mark.parametrize("kwargs", [dict(phi=0.0), dict(phi=0.0, d=0.4, budget="strength", null=True, discovery="dense")])
def test_phi_zero_saves_byte_identical_csv_and_no_npz(tmp_path, detail, kwargs):
    static = make_testbed(ErdosRenyiNetwork, detail).run(3)
    adaptive = make_testbed(AdaptiveNetwork, detail, **kwargs).run(3)

    p_static, p_adaptive = static.save(tmp_path / "static"), adaptive.save(tmp_path / "adaptive")

    assert p_static.name == p_adaptive.name
    assert p_static.read_bytes() == p_adaptive.read_bytes()
    assert list((tmp_path / "adaptive").rglob("*.npz")) == []
    assert adaptive.snapshots is None and adaptive.snapshot_times is None
    assert not set(ADAPTIVE_DEFAULTS) & set(adaptive.to_frame().columns)


def test_phi_zero_params_have_no_adaptive_keys_but_phi_above_zero_has_all_defaults():
    zero = make_testbed(AdaptiveNetwork, True, phi=0.0, d=0.4).params()
    assert not set(ADAPTIVE_DEFAULTS) & set(zero)
    positive = make_testbed(AdaptiveNetwork, True, phi=0.1).params()
    assert set(ADAPTIVE_DEFAULTS) <= set(positive)
    default_built = make_testbed(AdaptiveNetwork, True).params()
    assert default_built["phi"] == ADAPTIVE_DEFAULTS["phi"]


def test_phi_above_zero_still_writes_the_npz(tmp_path):
    path = make_testbed(AdaptiveNetwork, True, phi=0.1).run(3).save(tmp_path)
    assert path.with_suffix(".npz").exists()

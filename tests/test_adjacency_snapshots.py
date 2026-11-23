"""Ticket 05: adjacency snapshots on `SimulationResult` and the `.npz` beside the CSV (seam 1: `Testbed.run`/`save`)."""

import numpy as np
import pytest

from anb.agents import ANBAgent
from anb.model import ModelSpec
from anb.networks import AdaptiveNetwork, ErdosRenyiNetwork
from anb.testbed import PressureSchedule, Testbed, TestbedConfig

N = 12


def spec_for(network_cls=AdaptiveNetwork, **network_kwargs):
    kwargs = {"link_prob": 0.4, **({"discovery": "dense"} if network_cls is AdaptiveNetwork else {}), **network_kwargs}
    return ModelSpec(ANBAgent(beta=3.0, eps=1.0, init_w=0.2), network_cls, kwargs, n_agents=N)


def config(detail=True):
    return TestbedConfig(PressureSchedule(2.0, [(4, 6)]), window_len=2, recovery=3, detail=detail)


def run(seed=0, detail=True, **network_kwargs):
    return Testbed(spec_for(**network_kwargs), config(detail)).run(seed)


@pytest.mark.parametrize("detail", [True, False])
def test_snapshot_times_are_the_tracked_steps(detail):
    cfg = config(detail)
    result = Testbed(spec_for(phi=0.3), cfg).run(1)

    assert list(result.snapshot_times) == cfg.track_times()
    assert result.snapshots.shape == (len(cfg.track_times()), N, N)


def test_detail_snapshots_cover_every_step():
    assert list(run(phi=0.3).snapshot_times) == list(range(10))


def test_snapshots_match_the_frame_at_the_same_step():
    result = run(phi=0.3)
    frame = result.frame
    for k, t in enumerate(result.snapshot_times):
        rows = frame[frame.t == t].sort_values("id")
        np.testing.assert_allclose(rows.n_nbs.to_numpy(), (result.snapshots[k] > 0).sum(axis=1))


def test_snapshots_are_symmetric_zero_diagonal_and_in_unit_range():
    snaps = run(seed=2, phi=0.5, d=0.3).snapshots

    assert np.array_equal(snaps, snaps.transpose(0, 2, 1))
    assert (snaps.diagonal(axis1=1, axis2=2) == 0).all()
    assert snaps.min() >= 0 and snaps.max() <= 1
    assert not np.array_equal(snaps[0], snaps[-1])  # the network did change


def test_snapshots_are_copies_not_views_of_the_live_adjacency():
    snaps = run(phi=0.5).snapshots

    assert not np.array_equal(snaps[0], snaps[-1])


def test_snapshots_stop_changing_after_rewire_until():
    result = run(phi=0.5, d=0.3, rewire_until=5)
    snaps, times = result.snapshots, list(result.snapshot_times)

    # step t = 4 is the last rewired step; snapshots from there on are identical
    assert not np.array_equal(snaps[times.index(1)], snaps[times.index(4)])
    for t in range(5, 10):
        assert np.array_equal(snaps[times.index(t)], snaps[times.index(4)])


def test_phi_zero_records_no_snapshots():
    result = run(phi=0.0)

    assert result.snapshots is None and result.snapshot_times is None


def test_same_seed_identical_and_different_seeds_differ():
    a, b, c = run(seed=3, phi=0.4), run(seed=3, phi=0.4), run(seed=4, phi=0.4)

    assert a.frame.equals(b.frame)
    assert np.array_equal(a.snapshots, b.snapshots)
    assert not np.array_equal(a.snapshots, c.snapshots)
    assert not a.frame.equals(c.frame)


def test_static_run_has_no_snapshots():
    result = Testbed(spec_for(ErdosRenyiNetwork), config()).run(0)

    assert result.snapshots is None and result.snapshot_times is None


def test_save_writes_npz_beside_the_csv_with_the_same_stem(tmp_path):
    result = run(phi=0.3)
    csv = result.save(tmp_path)

    npz = csv.with_suffix(".npz")
    assert npz.exists()
    with np.load(npz) as data:
        assert set(data.files) == {"times", "adjacency"}
        assert list(data["times"]) == list(range(10))
        assert np.array_equal(data["adjacency"], result.snapshots)


def test_save_without_legacy_names_also_writes_npz(tmp_path):
    csv = run(phi=0.3).save(tmp_path, legacy_names=False)

    assert csv.name == "seed0.csv" and (tmp_path / "seed0.npz").exists()


def test_static_save_writes_no_npz(tmp_path):
    Testbed(spec_for(ErdosRenyiNetwork), config()).run(0).save(tmp_path)

    assert list(tmp_path.rglob("*.npz")) == []


def test_ensemble_mode_save_writes_one_npz_per_seed(tmp_path):
    tb = Testbed(spec_for(phi=0.3), config(detail=False))
    paths = tb.save_ensemble([0, 1, 2], tmp_path, n_jobs=2)

    npzs = [p.with_suffix(".npz") for p in paths]
    assert all(p.exists() for p in npzs) and len({p.name for p in npzs}) == 3
    assert len(list(tmp_path.rglob("*.npz"))) == 3
    with np.load(npzs[0]) as data:
        assert list(data["times"]) == config(detail=False).track_times()


@pytest.mark.parametrize("discovery", ["dense", "sampled"])
def test_snapshot_invariants_and_save_hold_for_both_discovery_modes(tmp_path, discovery):
    result = run(seed=2, phi=0.5, d=0.3, discovery=discovery)
    snaps = result.snapshots

    assert snaps.shape == (10, N, N)
    assert np.array_equal(snaps, snaps.transpose(0, 2, 1))
    assert (snaps.diagonal(axis1=1, axis2=2) == 0).all()
    assert snaps.min() >= 0 and snaps.max() <= 1
    assert not np.array_equal(snaps[0], snaps[-1])
    csv = result.save(tmp_path)
    with np.load(csv.with_suffix(".npz")) as data:
        assert np.array_equal(data["adjacency"], snaps)


def test_default_discovery_ensemble_save_writes_npz(tmp_path):
    spec = ModelSpec(ANBAgent(beta=3.0, eps=1.0, init_w=0.2), AdaptiveNetwork, {"link_prob": 0.4, "phi": 0.5}, n_agents=N)
    paths = Testbed(spec, config(detail=False)).save_ensemble([0, 1], tmp_path)

    assert all(p.with_suffix(".npz").exists() for p in paths)


def test_failed_npz_write_leaves_no_csv_so_resume_reruns_the_seed(tmp_path, monkeypatch):
    result = run(phi=0.3)

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez_compressed", boom)
    with pytest.raises(OSError):
        result.save(tmp_path)

    assert list(tmp_path.rglob("*.csv")) == []

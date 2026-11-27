"""`anb.analysis.adaptive.static_network`: a static run's real network, borrowed from an adaptive run or rebuilt."""

import shutil

import numpy as np
import pandas as pd
import pytest

import sim_folder
from anb.analysis import extract, index_folder
from anb.analysis.adaptive import NetworkMismatch, static_adjacency
from anb.analysis.adaptive.static_network import check_degrees, find_partner, rebuild_adjacency


@pytest.fixture(scope="module")
def dirs(tmp_path_factory):
    return sim_folder.build_adaptive(tmp_path_factory.mktemp("static_network"))


def static_rows(baseline):
    index = index_folder(baseline)
    return index[index.eps == 1].to_dict("records")


def n_nbs_at_0(path):
    csv = pd.read_csv(path)
    return csv[csv.t == 0].sort_values("id").n_nbs.to_numpy()


def test_a_matching_adaptive_run_is_found_whatever_the_pressure(dirs):
    main, baseline = dirs
    adaptive_index = index_folder(main)
    for row in static_rows(baseline):
        partner = find_partner(row, adaptive_index)
        assert partner is not None and partner.suffix == ".npz" and partner.exists()
        assert f"seed{row['seed']}_" in partner.name


def test_no_partner_for_other_parameters(dirs):
    main, baseline = dirs
    adaptive_index = index_folder(main)
    row = static_rows(baseline)[0]
    assert find_partner({**row, "seed": 99}, adaptive_index) is None
    assert find_partner({**row, "init_w": 0.8}, adaptive_index) is None
    assert find_partner(row, None) is None
    assert find_partner(row, adaptive_index.iloc[0:0]) is None


def test_borrowed_degrees_equal_n_nbs(dirs):
    main, baseline = dirs
    adaptive_index = index_folder(main)
    for row in static_rows(baseline):
        a = static_adjacency(row, adaptive_index)
        assert a.shape == (40, 40) and (a.sum(1) == n_nbs_at_0(row["path"])).all() and (a == a.T).all()


def test_the_fallback_rebuild_gives_the_borrowed_adjacency(dirs):
    main, baseline = dirs
    adaptive_index = index_folder(main)
    for row in static_rows(baseline):
        borrowed = static_adjacency(row, adaptive_index)
        assert np.array_equal(rebuild_adjacency(row), borrowed)
        assert np.array_equal(static_adjacency(row), borrowed)  # no index: the fallback


def test_a_mismatched_pairing_raises_and_names_the_run(dirs, tmp_path):
    main, baseline = dirs
    row = next(r for r in static_rows(baseline) if r["seed"] == 0 and r["s"] == 0)
    swapped = tmp_path / "swapped"  # a folder whose "seed 0" adaptive run really holds seed 1's network
    swapped.mkdir()
    for path in main.glob("*ext_strength0_seed[01]_*phi0.05*"):
        if not any(tag in path.name for tag in ("_budget", "_null", "_split")):
            shutil.copy(path, swapped / path.name)
    shutil.copy(next(swapped.glob("*seed1_*.npz")), next(swapped.glob("*seed0_*.npz")))
    with pytest.raises(NetworkMismatch, match=row["path"].name):
        static_adjacency(row, index_folder(swapped))


def test_check_degrees_raises_on_other_degrees_and_other_sizes(dirs):
    _, baseline = dirs
    row = next(r for r in static_rows(baseline) if r["seed"] == 0)
    other = next(r for r in static_rows(baseline) if r["seed"] == 1)
    with pytest.raises(NetworkMismatch, match="x.csv"):
        check_degrees(rebuild_adjacency(row), n_nbs_at_0(other["path"]), "x.csv")
    with pytest.raises(NetworkMismatch, match="agents against"):
        check_degrees(np.zeros((3, 3)), np.zeros(4), "y.csv")
    check_degrees(rebuild_adjacency(row), n_nbs_at_0(row["path"]), "ok.csv")


def test_static_rows_of_the_extract_carry_real_network_measures(dirs):
    main, baseline = dirs
    runs, agents = extract(baseline, adaptive_index=index_folder(main))
    row = runs[(runs.s == 4) & (runs.seed == 1) & (runs.eps == 1)].iloc[0]
    csv = pd.read_csv(baseline / row.file)
    x = csv[csv.t == 100].sort_values("id").x_focal.to_numpy()
    a = rebuild_adjacency(row)
    opposite = np.sign(x)[:, None] * np.sign(x)[None, :] < 0

    assert row.cross_share_100 == pytest.approx((a * opposite).sum() / a.sum())
    assert row.strength_100 == pytest.approx(a.sum(1).mean()) and row.maxw_all == 1.0
    assert row.components_100 >= 1 and np.isfinite(row.assort_100) and row.budget_dev_100 == 0
    assert row.density_150 == pytest.approx(row.density_100)
    assert {"cross_share_0", "cross_share_1", "cross_share_200"} <= set(runs.columns)
    mine = agents[agents.file == row.file]
    assert mine.field100.to_numpy() == pytest.approx(((1 / 3) * (a @ x))[mine.id.astype(int).to_numpy()])


def test_extract_without_an_adaptive_index_falls_back_to_the_same_numbers(dirs):
    main, baseline = dirs
    borrowed = extract(baseline, adaptive_index=index_folder(main))
    rebuilt = extract(baseline)
    pd.testing.assert_frame_equal(borrowed.runs, rebuilt.runs)
    pd.testing.assert_frame_equal(borrowed.agents, rebuilt.agents)


def test_extract_raises_loudly_when_a_static_run_is_not_its_seeds_network(dirs, tmp_path):
    _, baseline = dirs
    folder = tmp_path / "bad"
    folder.mkdir()
    path = next(p for p in sorted(baseline.glob("*ext_strength0_seed1_*.csv")) if "eps1.00" in p.name)
    frame = pd.read_csv(path)
    frame.loc[frame.t == 0, "n_nbs"] += 1
    frame.to_csv(folder / path.name, index=False)
    with pytest.raises(NetworkMismatch, match=path.name):
        extract(folder)

"""Adaptive-network names (`_phi…_d…_sig…_K…_q…`), their parameter columns and their place in `anb.analysis`."""

import pandas as pd
import pytest

from anb.analysis import PAPER, index_folder, runs
from anb.io import ADAPTIVE_DEFAULTS, is_detailed, legacy_filename, parameter_columns, parse_filename

BASE = dict(link_prob=0.1, init_w=0.2, beta=3.0, rho=0.33, eps=1.0, mu=0.0, fixedBNat100=False, ext_strength=4,
            seed=3, lam=0.0, n_events=1)
ADAPTIVE = dict(phi=0.05, d=0.5, sigma=0.1, K=2, q=0.5)
STATIC_NAME = legacy_filename(BASE, False)


def adaptive(**changes) -> dict:
    return {**BASE, **ADAPTIVE, **changes}


def test_adaptive_name_appends_the_five_suffixes_after_the_existing_ones():
    assert legacy_filename(adaptive(), False) == STATIC_NAME + "_phi0.05_d0.50_sig0.10_K2_q0.50"
    name = legacy_filename(adaptive(M=5, n_events=2, lam=0.05), True)
    assert name == "detailed/" + STATIC_NAME + "_M5.00_2events_lambda0.0500_phi0.05_d0.50_sig0.10_K2_q0.50"


@pytest.mark.parametrize("changes, tail", [
    (dict(budget="strength"), "_budget"),
    (dict(null=True), "_null"),
    (dict(budget="strength", null=True), "_budget_null"),
    (dict(w_min=0.02), "_wmin0.020"),
    (dict(discovery="dense"), "_dense"),
    (dict(rewire_until=101), "_rewire101"),
    (dict(budget="strength", null=True, w_min=0.005, discovery="dense", rewire_until=50),
     "_budget_null_wmin0.005_dense_rewire50"),
])
def test_flags_and_non_default_options_add_their_suffix(changes, tail):
    assert legacy_filename(adaptive(**changes), False) == STATIC_NAME + "_phi0.05_d0.50_sig0.10_K2_q0.50" + tail


def test_default_options_add_no_suffix():
    p = adaptive(budget="none", null=False, w_min=0.01, discovery="sampled", rewire_until=None)
    assert legacy_filename(p, False) == STATIC_NAME + "_phi0.05_d0.50_sig0.10_K2_q0.50"


def test_missing_adaptive_parameters_take_the_network_defaults():
    assert legacy_filename({**BASE, "phi": 0.1}, False) == STATIC_NAME + "_phi0.10_d0.50_sig0.10_K2_q0.50"


@pytest.mark.parametrize("extra", [dict(), dict(phi=0.0), dict(phi=0.0, d=0.3, budget="strength", null=True)])
def test_phi_zero_or_a_static_network_gives_todays_name(extra):
    assert legacy_filename({**BASE, **extra}, False) == STATIC_NAME


@pytest.mark.parametrize("detail", [False, True])
@pytest.mark.parametrize("changes", [
    dict(), dict(budget="strength"), dict(null=True), dict(w_min=0.02), dict(discovery="dense"),
    dict(rewire_until=101), dict(phi=1.0, d=0.25, sigma=0.0, K=0, q=1.0),
    dict(budget="strength", null=True, w_min=0.005, discovery="dense", rewire_until=50, M=5, lam=0.05, n_events=2),
])
def test_parse_filename_inverts_legacy_filename_for_adaptive_cells(changes, detail):
    p = adaptive(**changes)
    name = legacy_filename(p, detail)

    for written in (name, name + ".csv", name + ("_detailed.csv" if detail else ".csv")):
        cell, seed = parse_filename(written)
        assert seed == p["seed"]
        expected = {**ADAPTIVE_DEFAULTS, **{k: p[k] for k in ADAPTIVE_DEFAULTS if k in p}}
        assert {k: cell[k] for k in ADAPTIVE_DEFAULTS} == pytest.approx(expected)
        assert is_detailed(written) is detail
        assert legacy_filename({**cell, "seed": seed}, detail) == name


def test_names_without_the_suffixes_have_no_adaptive_keys():
    cell, _ = parse_filename(STATIC_NAME)

    assert not set(ADAPTIVE_DEFAULTS) & set(cell)


def test_adaptive_names_that_are_not_well_formed_do_not_parse():
    for bad in (STATIC_NAME + "_phi0.05", STATIC_NAME + "_phi0.05_d0.50_sig0.10_K2.5_q0.50",
                STATIC_NAME + "_budget"):
        with pytest.raises(ValueError):
            parse_filename(bad)


def test_per_agent_adaptive_parameters_have_no_name():
    with pytest.raises(ValueError, match="uniform"):
        legacy_filename(adaptive(phi=[0.1, 0.2]), False)


def test_parameter_columns_append_the_adaptive_ones_in_a_fixed_order():
    p = {**BASE, "learning_until": 50, "rewire_until": None, "q": 0.5, "phi": 0.05, "null": False}

    cols = parameter_columns(p)

    assert cols[:9] == ["link_prob", "init_w", "beta", "rho", "eps", "mu", "fixedBNat100", "ext_strength", "seed"]
    assert cols[-4:] == ["phi", "q", "null", "rewire_until"]
    assert cols[9:] == ["learning_until", "phi", "q", "null", "rewire_until"]
    assert parameter_columns(BASE) == cols[:9]  # static columns are unchanged


# anb.analysis

def touch(folder, p, detail=False):
    name = legacy_filename(p, detail) + ("_detailed" if detail else "")
    path = folder / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"t": [0.0]}).to_csv(path)
    return path


def test_index_folder_mixes_static_and_adaptive_runs_and_gives_adaptive_cell_dimensions(tmp_path):
    touch(tmp_path, {**BASE, "ext_strength": 4, "seed": 0})
    touch(tmp_path, adaptive(seed=1))
    touch(tmp_path, adaptive(seed=2, phi=0.2, budget="strength", null=True, rewire_until=101))

    index = index_folder(tmp_path).sort_values("seed").reset_index(drop=True)

    assert list(index.columns[-len(ADAPTIVE_DEFAULTS):]) == list(ADAPTIVE_DEFAULTS)
    assert index.phi.tolist() == [0.0, 0.05, 0.2]
    assert index.budget.tolist() == ["none", "none", "strength"]
    assert index.null.tolist() == [False, False, True]
    assert index.rewire_until.tolist() == [-1, -1, 101]


def test_runs_selects_static_by_default_and_adaptive_cells_by_their_parameters(tmp_path):
    touch(tmp_path, {**BASE, "seed": 0})
    touch(tmp_path, adaptive(seed=1))
    touch(tmp_path, adaptive(seed=2, phi=0.2))
    touch(tmp_path, adaptive(seed=3, phi=0.2, budget="strength"))
    touch(tmp_path, adaptive(seed=4, phi=0.2, d=0.3))
    index = index_folder(tmp_path)
    base = PAPER.__class__(eps=1.0)

    assert runs(index, base).seed.tolist() == [0]
    assert runs(index, base.__class__(phi=0.05)).seed.tolist() == [1]
    assert runs(index, base.__class__(phi=0.2)).seed.tolist() == [2]
    assert runs(index, base.__class__(phi=0.2, budget="strength")).seed.tolist() == [3]
    assert runs(index, base.__class__(phi=0.2, d=0.3)).seed.tolist() == [4]
    assert base.__class__(phi=0.2, budget="strength").suffix().endswith("_phi0.20_d0.50_sig0.10_K2_q0.50_budget")
    assert PAPER.suffix() == ""


def test_a_folder_of_static_runs_has_no_adaptive_columns_and_static_bases_still_find_them(tmp_path):
    touch(tmp_path, {**BASE, "seed": 0})
    touch(tmp_path, {**BASE, "phi": 0.0, "seed": 1})
    index = index_folder(tmp_path)

    assert not set(ADAPTIVE_DEFAULTS) & set(index.columns)
    assert runs(index, PAPER).seed.tolist() == [0, 1]
    assert runs(index, PAPER.__class__(phi=0.05)).empty


# Testbed: the run's frame and file

def adaptive_run(**network_kwargs):
    from anb.agents import ANBAgent
    from anb.model import ModelSpec
    from anb.networks import AdaptiveNetwork, ErdosRenyiNetwork
    from anb.testbed import PressureSchedule, Testbed, TestbedConfig

    def spec(cls, kwargs):
        return ModelSpec(ANBAgent(beta=3.0, eps=1.0, init_w=0.2), cls, kwargs, n_agents=12)

    config = TestbedConfig(PressureSchedule(2.0, [(4, 6)]), window_len=2, recovery=3, detail=True)
    static = Testbed(spec(ErdosRenyiNetwork, {"link_prob": 0.3}), config).run(1)
    adapt = Testbed(spec(AdaptiveNetwork, {"link_prob": 0.3, **network_kwargs}), config).run(1)
    return static, adapt


def test_an_adaptive_runs_frame_gains_the_parameters_as_appended_columns_and_static_frames_do_not(tmp_path):
    static, adapt = adaptive_run(phi=0.1, d=0.4, budget="strength", null=True)

    frame, base = adapt.to_frame(), static.to_frame()
    assert list(frame.columns)[:len(base.columns)] == list(base.columns)
    assert list(frame.columns)[len(base.columns):] == list(ADAPTIVE_DEFAULTS)
    assert (frame.d == 0.4).all() and (frame.budget == "strength").all() and frame.null.all()
    assert not set(ADAPTIVE_DEFAULTS) & set(base.columns)


def test_saving_an_adaptive_run_with_phi_zero_uses_todays_name(tmp_path):
    static, adapt = adaptive_run(phi=0.0, d=0.4)

    assert adapt.save(tmp_path / "a").name == static.save(tmp_path / "s").name


def test_a_default_built_adaptive_network_is_named_and_columned_as_adaptive(tmp_path):
    from anb.agents import ANBAgent
    from anb.model import ModelSpec
    from anb.networks import AdaptiveNetwork

    params = ModelSpec(ANBAgent(beta=3.0), AdaptiveNetwork, {"link_prob": 0.1}).params()
    assert {k: params[k] for k in ADAPTIVE_DEFAULTS} == ADAPTIVE_DEFAULTS
    assert legacy_filename({**BASE, **params}, False).endswith("_phi0.05_d0.50_sig0.10_K2_q0.50")


def test_saving_an_adaptive_run_with_phi_above_zero_names_it_and_the_index_reads_it_back(tmp_path):
    static, adapt = adaptive_run(phi=0.1, d=0.4, budget="strength", discovery="dense")
    adapt.save(tmp_path)
    static.save(tmp_path)

    index = index_folder(tmp_path)
    assert sorted(index.phi) == [0.0, 0.1]
    row = index[index.phi == 0.1].iloc[0]
    assert (row.d, row.budget, row.rewire_until) == (0.4, "strength", -1)
    assert "_phi0.10_d0.40_sig0.10_K2_q0.50_budget_dense" in adapt.save(tmp_path / "x").name
    frame = pd.read_csv(adapt.save(tmp_path / "y"))
    assert (frame.rewire_until == -1).all() and frame.phi.eq(0.1).all()


def test_a_phi_too_small_to_name_is_rejected_not_named_as_static():
    with pytest.raises(ValueError, match="phi"):
        legacy_filename(adaptive(phi=0.004), False)


def test_w_min_name_round_trips_when_it_rounds_to_the_default():
    p = adaptive(w_min=0.0104)
    name = legacy_filename(p, False)
    cell, seed = parse_filename(name)
    assert legacy_filename({**cell, "seed": seed}, False) == name

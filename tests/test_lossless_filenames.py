"""Lossless names: each formatted field gets the legacy precision when exact, else the fewest exact decimals (max 8).
Only rho = 1/3 is written lossy (`rho0.33`). A sweep whose configurations share a name raises before writing."""

import pytest

from anb.agents import ANBAgent
from anb.io import is_rho_one_third, legacy_filename, parse_filename
from anb.model import ModelSpec
from anb.networks import ErdosRenyiNetwork
from anb.testbed import PressureSchedule, Testbed, TestbedConfig, check_unique_names

BASE = dict(link_prob=0.1, init_w=0.2, beta=3.0, rho=0.5, eps=1.0, mu=0.0, fixedBNat100=False, ext_strength=4,
            seed=3, lam=0.0, n_events=1)
ADAPT = dict(phi=0.05, d=0.5, sigma=0.1, K=2, q=0.5)


def name(**changes):
    return legacy_filename({**BASE, **changes}, False)


def test_mu_0005_and_0001_have_different_names_and_the_index_reads_both_back():
    a, b = name(mu=0.0005), name(mu=0.001)
    assert a != b
    assert "_mu0.0005_" in a and "_mu0.001_" in b
    assert parse_filename(a)[0]["mu"] == 0.0005
    assert parse_filename(b)[0]["mu"] == 0.001


@pytest.mark.parametrize("field, value, token", [
    ("link_prob", 0.125, "link_prob0.125"), ("init_w", 0.205, "init_w0.205"), ("beta", 2.5, "beta2.50"),
    ("rho", 0.125, "rho0.125"), ("eps", 0.375, "eps0.375"), ("mu", 0.00005, "mu0.00005"),
    ("mu", 0.025, "mu0.025"), ("mu", 0.12345678, "mu0.12345678"),
])
def test_values_that_the_legacy_precision_would_change_get_the_fewest_exact_decimals(field, value, token):
    assert token in name(**{field: value})
    assert parse_filename(name(**{field: value}))[0][field] == pytest.approx(value, abs=1e-9)


def test_lam_and_size_suffixes_are_lossless_too():
    assert name(lam=0.05).endswith("_lambda0.0500")
    assert name(lam=0.00005).endswith("_lambda0.00005")
    assert name(M=5).endswith("_M5.00")
    cell, _ = parse_filename(name(lam=0.00005))
    assert cell["lam"] == 0.00005


@pytest.mark.parametrize("field, value", [("mu", 0.123456785), ("eps", 3e-9 + 0.5), ("link_prob", 0.1234567855),
                                          ("lam", 0.123456785)])
def test_a_value_without_an_exact_name_within_8_decimals_raises(field, value):
    with pytest.raises(ValueError, match=field):
        name(**{field: value})


def test_rho_one_third_is_the_documented_lossy_exception():
    n = name(rho=1 / 3)
    assert "_rho0.33_" in n
    assert parse_filename(n)[0]["rho"] == 1 / 3
    assert legacy_filename({**parse_filename(n)[0], "seed": 3}, False) == n


def test_other_rho_that_two_decimals_would_change_gets_the_longer_name():
    assert "_rho0.335_" in name(rho=0.335)
    assert "_rho0.3333_" in name(rho=0.3333)
    assert parse_filename(name(rho=0.335))[0]["rho"] == 0.335
    assert parse_filename(name(rho=0.3333))[0]["rho"] == 0.3333


@pytest.mark.parametrize("changes", [
    dict(), dict(mu=0.0005), dict(rho=1 / 3), dict(rho=0.125), dict(eps=0.375, beta=2.25), dict(lam=0.00005, M=5),
    dict(fixedBNat100=True, link_prob=0.0625), dict(n_events=2, init_w=0.2125),
])
@pytest.mark.parametrize("detail", [False, True])
def test_every_name_round_trips(changes, detail):
    p = {**BASE, **changes}
    n = legacy_filename(p, detail)
    cell, seed = parse_filename(n + ".csv")
    assert legacy_filename({**cell, "seed": seed}, detail) == n


@pytest.mark.parametrize("changes, tail", [
    (dict(w_min=0.0004), "_wmin0.0004"), (dict(w_min=-0.0004), "_wmin-0.0004"), (dict(w_min=-0.12345), "_wmin-0.12345"),
    (dict(w_min=0.02), "_wmin0.020"), (dict(w_min=0.0104), "_wmin0.0104"),
    (dict(tolerance=0.123), "_tol0.123"), (dict(tolerance=0.3), "_tol0.30"),
    (dict(floor=0.123), "_floor0.123"), (dict(floor=0.05), "_floor0.05"),
    (dict(cost=0.0123), "_cost0.0123"), (dict(cost=0.1), "_cost0.100"),
    (dict(d=0.125), "_d0.125_sig0.10"), (dict(sigma=0.075), "_sig0.075_K2"), (dict(q=0.625), "_q0.625"),
    (dict(phi=0.055), "_phi0.055_d"),
])
def test_adaptive_suffix_fields_use_the_same_lossless_rule(changes, tail):
    p = {**BASE, **ADAPT, **changes}
    n = legacy_filename(p, False)
    assert tail in n + ("_" if not n.endswith(tail) else "")
    cell, seed = parse_filename(n)
    for k, v in changes.items():
        assert cell[k] == pytest.approx(v, abs=1e-9)
    assert legacy_filename({**cell, "seed": seed}, False) == n


@pytest.mark.parametrize("changes", [dict(w_min=0.1234567855), dict(tolerance=0.1234567855),
                                     dict(floor=0.1234567855), dict(cost=0.1234567855), dict(w_min=float("inf"))])
def test_adaptive_values_without_an_exact_name_raise(changes):
    with pytest.raises(ValueError, match=next(iter(changes))):
        legacy_filename({**BASE, **ADAPT, **changes}, False)


def test_phi_keeps_its_guard():
    with pytest.raises(ValueError, match="phi"):
        legacy_filename({**BASE, **ADAPT, "phi": 0.001}, False)


def make_testbed(mu=0.0):
    spec = ModelSpec(ANBAgent(beta=3.0, eps=1.0, init_w=0.2, mu=mu), ErdosRenyiNetwork, {"link_prob": 0.3},
                     n_agents=6, rho=0.5)
    return Testbed(spec, TestbedConfig(PressureSchedule(4, [(4, 6)]), window_len=2, recovery=3))


def test_check_unique_names_accepts_distinct_configurations():
    paths = check_unique_names([make_testbed(0.0005), make_testbed(0.001)], [1, 2], "out")
    assert len(set(paths)) == 4


def test_check_unique_names_raises_on_two_configurations_with_one_name():
    # mu = 1e-9 away from each other both name to the same file only when lossy; use a duplicate configuration
    with pytest.raises(ValueError, match="same file"):
        check_unique_names([make_testbed(0.001), make_testbed(0.001)], [1, 2], "out")


def test_check_unique_names_raises_on_the_rho_exception_collision():
    a, b = make_testbed(), make_testbed()
    a.spec.rho = 1 / 3
    b.spec.rho = 0.33
    with pytest.raises(ValueError, match="same file"):
        check_unique_names([a, b], [1], "out")


def test_save_ensemble_with_duplicate_seeds_raises_before_writing(tmp_path):
    with pytest.raises(ValueError, match="same file"):
        make_testbed().save_ensemble([1, 1], tmp_path)
    assert not any(tmp_path.iterdir())


def test_save_ensemble_with_an_unnameable_value_raises_before_writing(tmp_path):
    with pytest.raises(ValueError, match="mu"):
        make_testbed(0.123456785).save_ensemble([1], tmp_path)
    assert not any(tmp_path.iterdir())


# The round-trip guard: a name that parse_filename can't read back as the same parameters is refused

_BASE = dict(link_prob=0.1, init_w=0.2, beta=3.0, rho=1 / 3, eps=1.0, mu=0.0, fixedBNat100=False, ext_strength=2,
             seed=1, lam=0.0, n_events=1)


@pytest.mark.parametrize("change", [
    dict(mu=-0.5), dict(ext_strength=1e-5), dict(phi=0.05, rewire_until=-1), dict(phi=0.05, floor=-0.2),
    dict(phi=0.05, floor=1e-12), dict(phi=0.05, cost=-0.05), dict(phi=0.05, tolerance=-0.1),
    dict(phi=0.05, w_min=1e-12, floor=0.2, tolerance=0.3, budget="other"),
], ids=lambda c: ",".join(f"{k}={v}" for k, v in c.items()))
def test_legacy_filename_refuses_a_name_that_does_not_read_back(change):
    with pytest.raises(ValueError):
        legacy_filename({**_BASE, **change}, False)


def test_legacy_filename_says_which_value_is_the_problem():
    with pytest.raises(ValueError, match="mu"):
        legacy_filename({**_BASE, "mu": -0.5}, False)
    with pytest.raises(ValueError, match="floor"):
        legacy_filename({**_BASE, "phi": 0.05, "floor": 1e-12}, False)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_rewire_until_without_an_integer_has_a_clear_error(bad):
    with pytest.raises(ValueError, match="rewire_until"):
        legacy_filename({**_BASE, "phi": 0.05, "rewire_until": bad}, False)


def test_rho_one_third_and_its_rounded_name_value_are_the_documented_exception():
    assert legacy_filename({**_BASE, "rho": 0.33}, False) == legacy_filename(_BASE, False)
    assert is_rho_one_third(1 / 3) and is_rho_one_third(0.33) and not is_rho_one_third(0.34)

"""Names and columns of the v3 adaptive-network parameters (`_split`, `_tol`, `_floor`, `_cost`, any-float `_wmin`)."""

import numpy as np
import pytest

from anb.io import ADAPTIVE_DEFAULTS, legacy_filename, parameter_columns, parse_filename

BASE = dict(link_prob=0.1, init_w=0.2, beta=3.0, rho=0.33, eps=1.0, mu=0.0, fixedBNat100=False, ext_strength=4,
            seed=3, lam=0.0, n_events=1)
HEAD = legacy_filename(BASE, False) + "_phi0.05_d0.50_sig0.10_K2_q0.50"


def adaptive(**changes):
    return {**BASE, "phi": 0.05, **changes}


@pytest.mark.parametrize("changes, tail", [
    (dict(budget="split", tolerance=0.3), "_split_tol0.30"),
    (dict(tolerance=0.1), "_tol0.10"),
    (dict(tolerance=0.0), "_tol0.00"),
    (dict(floor=0.2), "_floor0.20"),
    (dict(cost=0.05), "_cost0.050"),
    (dict(w_min=0.0), "_wmin0.000"),
    (dict(w_min=-0.5), "_wmin-0.500"),
    (dict(w_min=-np.inf), "_wmin-inf"),
    (dict(budget="strength", null=True, w_min=-np.inf, discovery="dense", rewire_until=50, tolerance=0.3,
          floor=0.2, cost=0.05), "_budget_null_wmin-inf_dense_rewire50_tol0.30_floor0.20_cost0.050"),
])
def test_non_default_values_add_their_token_and_round_trip(changes, tail):
    name = legacy_filename(adaptive(**changes), False)
    assert name == HEAD + tail
    cell, seed = parse_filename(name)
    assert seed == 3
    for k, v in changes.items():
        assert cell[k] == v
    assert {k: cell[k] for k in ADAPTIVE_DEFAULTS if k not in changes} == \
           {k: v for k, v in {**ADAPTIVE_DEFAULTS, "phi": 0.05}.items() if k not in changes}


def test_defaults_add_no_token_and_old_names_parse_to_the_defaults():
    p = adaptive(tolerance=None, floor=0.0, cost=0.0, budget="none")
    assert legacy_filename(p, False) == HEAD
    cell, _ = parse_filename(HEAD)
    assert (cell["tolerance"], cell["floor"], cell["cost"], cell["budget"]) == (None, 0.0, 0.0, "none")


def test_detailed_name_keeps_the_tokens_before_detailed():
    cell, _ = parse_filename(legacy_filename(adaptive(budget="split", tolerance=0.3, cost=0.1), True) + ".csv")
    assert (cell["budget"], cell["tolerance"], cell["cost"]) == ("split", 0.3, 0.1)


@pytest.mark.parametrize("changes", [dict(tolerance=0.123), dict(floor=0.123), dict(cost=0.0123), dict(w_min=-0.0004), dict(w_min=np.inf),
                                     dict(w_min=-0.12345)])
def test_values_that_would_not_round_trip_raise(changes):
    with pytest.raises(ValueError, match=next(iter(changes))):
        legacy_filename(adaptive(**changes), False)


@pytest.mark.parametrize("name", ["tolerance", "floor", "cost"])
def test_per_agent_values_raise(name):
    with pytest.raises(ValueError, match="per-agent"):
        legacy_filename(adaptive(**{name: np.array([0.1, 0.2])}), False)


def test_columns_are_appended_after_rewire_until():
    cols = parameter_columns(adaptive(tolerance=0.3, floor=0.2, cost=0.1, rewire_until=None))
    assert cols[-4:] == ["rewire_until", "tolerance", "floor", "cost"]
    assert list(ADAPTIVE_DEFAULTS)[-4:] == ["rewire_until", "tolerance", "floor", "cost"]


def test_static_names_are_unchanged_when_phi_is_zero():
    assert legacy_filename(adaptive(phi=0.0, tolerance=0.3), False) == legacy_filename(BASE, False)

"""Names and columns of the adaptive-network parameters (`_budget`, `_null`, `_wmin`, `_dense`, `_rewire`)."""

import numpy as np
import pytest

from anb.io import ADAPTIVE_DEFAULTS, legacy_filename, parameter_columns, parse_filename

BASE = dict(link_prob=0.1, init_w=0.2, beta=3.0, rho=0.33, eps=1.0, mu=0.0, fixedBNat100=False, ext_strength=4,
            seed=3, lam=0.0, n_events=1)
HEAD = legacy_filename(BASE, False) + "_phi0.05_d0.50_sig0.10_K2_q0.50"


def adaptive(**changes):
    return {**BASE, "phi": 0.05, **changes}


@pytest.mark.parametrize("changes, tail", [
    (dict(w_min=0.2), "_wmin0.200"),
    (dict(w_min=1.0), "_wmin1.000"),
    (dict(w_min=0.0104), "_wmin0.0104"),
    (dict(budget="strength", null=True, w_min=0.05, discovery="dense", rewire_until=50),
     "_budget_null_wmin0.050_dense_rewire50"),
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


def test_the_default_w_min_adds_no_token_and_is_read_back_as_the_default():
    assert ADAPTIVE_DEFAULTS["w_min"] == 0.1
    assert legacy_filename(adaptive(w_min=0.1, budget="none"), False) == HEAD
    cell, _ = parse_filename(HEAD)
    assert (cell["w_min"], cell["budget"]) == (0.1, "none")


def test_detailed_name_keeps_the_tokens_before_detailed():
    cell, _ = parse_filename(legacy_filename(adaptive(budget="strength", w_min=0.2), True) + ".csv")
    assert (cell["budget"], cell["w_min"]) == ("strength", 0.2)


@pytest.mark.parametrize("changes", [dict(w_min=0.1234567855), dict(w_min=np.inf)])
def test_values_with_no_exact_name_raise(changes):
    with pytest.raises(ValueError, match="w_min"):
        legacy_filename(adaptive(**changes), False)


def test_per_agent_values_raise():
    with pytest.raises(ValueError, match="per-agent"):
        legacy_filename(adaptive(w_min=np.array([0.1, 0.2])), False)


@pytest.mark.parametrize("tokens", ["_split", "_tol0.30", "_floor0.20", "_cost0.050", "_wmin-0.500", "_wmin-inf",
                                    "_budget_tol0.30"])
def test_names_with_a_removed_token_are_not_adaptive_runs(tokens):
    with pytest.raises(ValueError, match="not a legacy simulation file name"):
        parse_filename(HEAD + tokens)


def test_columns_end_with_rewire_until():
    cols = parameter_columns(adaptive(rewire_until=None))
    assert cols[-1] == "rewire_until" and list(ADAPTIVE_DEFAULTS)[-1] == "rewire_until"
    assert not {"tolerance", "floor", "cost"} & set(cols)


def test_static_names_are_unchanged_when_phi_is_zero():
    assert legacy_filename(adaptive(phi=0.0, w_min=0.2), False) == legacy_filename(BASE, False)

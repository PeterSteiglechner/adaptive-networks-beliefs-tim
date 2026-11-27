"""Variant names and their order: `variant_label` names a run's network from its parameters."""

import numpy as np

from anb.io import ADAPTIVE_DEFAULTS

STATIC = "static"
SEP = "·"


def _missing(value) -> bool:
    return value is None or (isinstance(value, float) and np.isnan(value))


def _parameter(params, name):
    """`params[name]` (a dict or a row), the `AdaptiveNetwork` default when it's absent or missing."""
    value = params.get(name, None)
    return ADAPTIVE_DEFAULTS[name] if _missing(value) and name != "tolerance" else (None if _missing(value) else value)


def variant_label(params) -> str:
    """The name of a run's network variant, from its parameters (a dict or an index row).

    `"static"` for a static network (`phi` absent or 0). An adaptive one is its rule, `homophilic` (no budget),
    `strength` or `split` (the budget), then the non-default settings joined with `·`: `tol{θ}`, `floor{f}`,
    `cost{c}`, the other parameters (`phi`, `d`, `sig`, `K`, `q`, `wmin`, `dense`, `rewire{t}`), and `null` for the
    permutation null: `split·tol0.3·null`. A missing parameter (an index without the columns of `tolerance`,
    `floor` and `cost`) has its default, `None` and NaN are no tolerance.
    """
    phi = params.get("phi", 0.0)
    if _missing(phi) or phi == 0:
        return STATIC
    value = {name: _parameter(params, name) for name in ADAPTIVE_DEFAULTS}
    tokens = [value["budget"] if value["budget"] in ("strength", "split") else "homophilic"]

    def add(name, token, default):
        if not np.isclose(float(value[name]), default, rtol=0, atol=1e-9):
            tokens.append(f"{token}{value[name]:g}")

    if value["tolerance"] is not None:
        tokens.append(f"tol{value['tolerance']:g}")
    add("floor", "floor", 0.0)
    add("cost", "cost", 0.0)
    add("phi", "phi", ADAPTIVE_DEFAULTS["phi"])
    add("d", "d", ADAPTIVE_DEFAULTS["d"])
    add("sigma", "sig", ADAPTIVE_DEFAULTS["sigma"])
    add("K", "K", ADAPTIVE_DEFAULTS["K"])
    add("q", "q", ADAPTIVE_DEFAULTS["q"])
    if value["w_min"] != ADAPTIVE_DEFAULTS["w_min"]:
        tokens.append(f"wmin{value['w_min']:g}")
    if value["discovery"] == "dense":
        tokens.append("dense")
    if value["rewire_until"] is not None and value["rewire_until"] >= 0:
        tokens.append(f"rewire{int(value['rewire_until'])}")
    if value["null"] is True or (not _missing(value["null"]) and bool(value["null"])):
        tokens.append("null")
    return SEP.join(tokens)


def _is_null(label: str) -> bool:
    return label.endswith(SEP + "null")


def _ordered(labels) -> list[str]:
    """Static first, then the rules in the order homophilic, strength, split, others, each null after its rule."""
    rank = {"homophilic": 0, "strength": 1, "split": 2}

    def key(label):
        rule = label.split(SEP)[0]
        stem = label.removesuffix(SEP + "null")
        return label != STATIC, rank.get(rule, len(rank)), stem, _is_null(label)

    return sorted(set(labels), key=key)


def _latex_label(label: str) -> str:
    return label.replace(SEP, r"$\cdot$")

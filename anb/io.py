"""Output naming and parameter columns compatible with the legacy `analyse_*.py` scripts."""

import re
from pathlib import Path

import numpy as np

# The parameters legacy `run_one` appends as columns, in its order. Also the order of its filename tokens.
LEGACY_PARAM_COLUMNS = ("link_prob", "init_w", "beta", "rho", "eps", "mu", "fixedBNat100", "ext_strength", "seed")

# Parameters legacy encodes only in the filename. They become columns only when they are per-agent.
FILENAME_ONLY_PARAMS = ("lam", "n_events", "M", "N", "tau")

# The `AdaptiveNetwork` parameters (`network_kwargs`) with its defaults, in the order they are appended as columns.
# A run is adaptive when any of them is in the parameters and `phi` (default 0.05) is not 0; only then are they named.
ADAPTIVE_DEFAULTS = dict(phi=0.05, d=0.5, sigma=0.1, K=2, q=0.5, budget="none", null=False, w_min=0.01,
                         discovery="sampled", rewire_until=None, tolerance=None, floor=0.0, cost=0.0)

# Beliefs, agents and memory length of the paper's setup. `legacy_filename` writes `_M`/`_N`/`_tau` only for others.
SIZE_DEFAULTS = {"M": 10, "N": 100, "tau": 1}

# The `learning_until` that legacy's `fixedBNat100` flag stands for. Any other gate has no legacy name.
LEGACY_LEARNING_UNTIL = 101


def parameter_columns(params: dict) -> list[str]:
    """The output columns for `params`: the legacy ones in legacy order, then any others in `params` order, then the
    adaptive-network parameters (`ADAPTIVE_DEFAULTS`) in that order.

    A scalar `lam`, `n_events`, `M`, `N` or `tau` gets no column (legacy writes them only into the filename).
    """
    extra = [
        k for k in params
        if k not in LEGACY_PARAM_COLUMNS and k not in ADAPTIVE_DEFAULTS
        and not (k in FILENAME_ONLY_PARAMS and np.ndim(params[k]) == 0)
    ]
    return [k for k in LEGACY_PARAM_COLUMNS if k in params] + extra + [k for k in ADAPTIVE_DEFAULTS if k in params]


def _unformatted(v) -> str:
    """`v` as legacy's unformatted f-string writes it. Legacy passes ints, so an integral float (4.0) is written 4."""
    return str(int(v)) if float(v).is_integer() else str(v)


# A formatted field is exact when its name parses back to within this of the value. Also the longest name's precision.
NAME_TOLERANCE = 1e-9
MAX_DECIMALS = 8

# The one sanctioned lossy name: rho = 1/3 is written `rho0.33` (the paper's folders) and read back as 1/3.
RHO_ONE_THIRD = 1 / 3


def is_rho_one_third(v) -> bool:
    """Whether `v` is the paper's rho: 1/3, or 0.33 as its file name rounds it (both are named `rho0.33`)."""
    v = float(v)
    return abs(v - RHO_ONE_THIRD) < 1e-12 or abs(v - 0.33) < 1e-12


def lossless(v, places: int, name: str) -> str:
    """`v` with `places` decimals if that is exact to `NAME_TOLERANCE`, else the fewest more decimals (up to
    `MAX_DECIMALS`) that are. `ValueError` when no such name exists. `-inf` is written `-inf`; `+inf`, NaN raise."""
    v = float(v)
    if v == -np.inf:
        return "-inf"
    if not np.isfinite(v):
        raise ValueError(f"{name}={v} has no filename (the name parser reads -inf, not inf or nan)")
    for p in range(places, MAX_DECIMALS + 1):
        text = f"{v:.{p}f}"
        if abs(float(text) - v) < NAME_TOLERANCE:
            return text
    raise ValueError(f"{name}={v} has no exact file name within {MAX_DECIMALS} decimals; use a rounder value")


def _rho_text(v) -> str:
    return "0.33" if is_rho_one_third(v) else lossless(v, 2, "rho")


def adaptive_suffix(params: dict) -> str:
    """The name suffix of the adaptive-network parameters in `params`, `""` when there are none or `phi` is 0.

    `_phi{.2f}_d{.2f}_sig{.2f}_K{int}_q{.2f}`, then `_budget` for `budget="strength"` (`_split` for `"split"`),
    `_null` for `null=True`, and `_wmin{.3f}`, `_dense`, `_rewire{int}`, `_tol{.2f}`, `_floor{.2f}`, `_cost{.3f}`
    only for a non-default `w_min` (compared as rounded to 3 places; values <= 0 and `-inf` are named too; `+inf` raises), `discovery`, `rewire_until`, `tolerance`, `floor`, `cost`. `0 < phi < 0.005` has no
    distinct name and raises `ValueError`, as does any `w_min`, `tolerance`, `floor` or `cost` the name's
    precision would change. Missing parameters take the `AdaptiveNetwork` defaults.
    """
    if not any(k in params for k in ADAPTIVE_DEFAULTS):
        return ""
    per_agent = [k for k in ADAPTIVE_DEFAULTS if k in params and np.ndim(params[k]) != 0]
    if per_agent:
        raise ValueError(f"legacy filenames need uniform parameters; per-agent: {', '.join(per_agent)}")
    a = {k: params.get(k, default) for k, default in ADAPTIVE_DEFAULTS.items()}
    if a["phi"] == 0:
        return ""
    if abs(a["phi"]) < 0.005:
        raise ValueError(f"phi={a['phi']} would be named _phi0.00, the name of a static run; use phi=0 or >= 0.005")
    out = (f"_phi{lossless(a['phi'], 2, 'phi')}_d{lossless(a['d'], 2, 'd')}_sig{lossless(a['sigma'], 2, 'sigma')}"
           f"_K{int(a['K'])}_q{lossless(a['q'], 2, 'q')}")
    out += {"strength": "_budget", "split": "_split"}.get(a["budget"], "")
    out += "_null" if a["null"] else ""
    if a["w_min"] != ADAPTIVE_DEFAULTS["w_min"]:
        out += f"_wmin{lossless(a['w_min'], 3, 'w_min')}"
    out += "_dense" if a["discovery"] == "dense" else ""
    if a["rewire_until"] is not None:
        try:
            out += f"_rewire{int(a['rewire_until'])}"
        except (ValueError, OverflowError):
            raise ValueError(f"rewire_until={a['rewire_until']} has no filename (it must be a finite step count)") from None
    out += f"_tol{lossless(a['tolerance'], 2, 'tolerance')}" if a["tolerance"] is not None else ""
    out += f"_floor{lossless(a['floor'], 2, 'floor')}" if a["floor"] != 0 else ""
    out += f"_cost{lossless(a['cost'], 3, 'cost')}" if a["cost"] != 0 else ""
    return out


def legacy_filename(params: dict, detail: bool) -> str:
    """The path (without `.csv`) that legacy `run_one` writes for `params`, relative to its output folder.

    `params` holds the nine `run_one` keys (`link_prob`, `init_w`, `beta`, `rho`, `eps`, `mu`,
    `fixedBNat100`, `ext_strength`, `seed`) plus `lam` and `n_events`, all scalars, and optionally `M`, `N` and
    `tau`. Each of those three that differs from `SIZE_DEFAULTS` adds a `_M{M:.2f}`/`_N{N:.2f}`/`_tau{tau:.2f}`
    suffix right after the seed, the names `analyse_sensitivity.py` reads (legacy itself never writes them, known
    issue #4). Detail-mode files additionally end in
    `_detailed` before `.csv`; that suffix is not part of this name, as in `run_one`'s return value. Legacy's
    `simOut_old_model/` prefix is left off too, so `SimulationResult.save` picks the folder (`simOut/` by default).

    An adaptive network's parameters (`ADAPTIVE_DEFAULTS`) add `adaptive_suffix` after `_lambda…` (before
    `_detailed`); with `phi = 0` they add nothing, so the name is the static run's.

    Raises `ValueError` for parameters legacy can't name: a missing key (any network but Erdős–Rényi), an
    extra one (`learning_until` ≠ 101, a `fixed` mask, other network kwargs) or a per-agent value. Also for a name
    `parse_filename` would not read back as the same parameters (a negative `mu`, `floor`, `cost` or `tolerance`,
    `rewire_until` < 0, an `ext_strength` or `seed` that prints in exponent form, a `floor` that rounds to 0 ...): the
    name is parsed and must give back every numeric parameter to within `NAME_TOLERANCE` (rho = 1/3 as 0.33 aside) and
    the same name again.
    """
    name = _legacy_filename(params, detail)
    _check_round_trip(name, params, detail)
    return name


def _check_round_trip(name: str, params: dict, detail: bool) -> None:
    """`ValueError` unless `parse_filename(name)` gives back `params` (numbers within `NAME_TOLERANCE`, rho = 1/3 aside)
    and naming the parsed parameters again gives `name`."""
    try:
        cell, seed = parse_filename(name)
    except ValueError:
        raise ValueError(f"{name!r} is not read back by parse_filename; check the values of {_values(params)}") from None
    wanted = {**SIZE_DEFAULTS, **ADAPTIVE_DEFAULTS, **params}
    for k, got in {**cell, "seed": seed}.items():
        want = wanted[k]
        if k == "rho" and is_rho_one_third(want):
            ok = got == RHO_ONE_THIRD
        elif isinstance(got, (str, bool)) or got is None or want is None:
            ok = got == want
        else:
            ok = got == want or abs(float(got) - float(want)) < NAME_TOLERANCE
        if not ok:
            raise ValueError(f"{k}={want!r} is named {name!r}, which reads back as {k}={got!r}")
    if _legacy_filename({**cell, "seed": seed}, detail) != name:
        raise ValueError(f"{name!r} does not read back as the same name; check the values of {_values(params)}")


def _values(params: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in params.items())


def _legacy_filename(params: dict, detail: bool) -> str:
    """`legacy_filename` without the round-trip check."""
    known = (*LEGACY_PARAM_COLUMNS, *FILENAME_ONLY_PARAMS)
    adaptive = adaptive_suffix(params)
    params = {**SIZE_DEFAULTS, **{k: v for k, v in params.items() if k not in ADAPTIVE_DEFAULTS}}
    missing = [k for k in known if k not in params]
    extra = [k for k in params if k not in known]
    if missing or extra:
        problems = ([f"missing: {', '.join(missing)}"] if missing else []) + \
                   ([f"no legacy token for: {', '.join(extra)}"] if extra else [])
        raise ValueError(f"legacy filenames only exist for the paper's setup ({'; '.join(problems)}); "
                         "save with legacy_names=False")
    per_agent = [k for k in known if np.ndim(params[k]) != 0]
    if per_agent:
        raise ValueError(f"legacy filenames need uniform parameters; per-agent: {', '.join(per_agent)}")
    parts = []
    for k in LEGACY_PARAM_COLUMNS:
        v = params[k]
        if k in ("seed", "ext_strength"):
            parts.append(f"{k}{_unformatted(v)}")
        elif k == "mu":
            parts.append(f"{k}{lossless(v, 3, k)}")
        elif k == "rho":
            parts.append(f"{k}{_rho_text(v)}")
        elif k == "fixedBNat100":
            parts.append(k if v else "")
        else:
            parts.append(f"{k}{lossless(v, 2, k)}")
    name = ("detailed/" if detail else "") + "sim_" + "_".join(parts)
    name = name.replace("__", "_")
    for k, default in SIZE_DEFAULTS.items():
        if params[k] != default:
            name += f"_{k}{lossless(params[k], 2, k)}"
    if params["n_events"] == 2:
        name += "_2events"
    if params["lam"] > 0:
        name += f"_lambda{lossless(params['lam'], 4, 'lam')}"
    return name + adaptive


_FILENAME = re.compile(
    r"sim_link_prob(?P<link_prob>[\d.]+)_init_w(?P<init_w>[\d.]+)_beta(?P<beta>[\d.]+)_rho(?P<rho>[\d.]+)"
    r"_eps(?P<eps>[\d.]+)_mu(?P<mu>[\d.]+)(?P<fixed>_fixedBNat100)?_ext_strength(?P<ext_strength>[\d.]+)"
    r"_seed(?P<seed>\d+)(?:_M(?P<M>[\d.]+))?(?:_N(?P<N>[\d.]+))?(?:_tau(?P<tau>[\d.]+))?"
    r"(?P<events>_2events)?(?:_lambda(?P<lam>[\d.]+))?"
    r"(?:_phi(?P<phi>[\d.]+)_d(?P<d>[\d.]+)_sig(?P<sigma>[\d.]+)_K(?P<K>\d+)_q(?P<q>[\d.]+)(?P<budget>_budget|_split)?"
    r"(?P<null>_null)?(?:_wmin(?P<w_min>-?[\d.]+|-inf))?(?P<dense>_dense)?(?:_rewire(?P<rewire_until>\d+))?"
    r"(?:_tol(?P<tolerance>[\d.]+))?(?:_floor(?P<floor>[\d.]+))?(?:_cost(?P<cost>[\d.]+))?)?(?:_detailed)?")


def _parse_rho(text: str) -> float:
    return RHO_ONE_THIRD if text == "0.33" else float(text)


def _stem(name) -> str:
    return Path(name).name.removesuffix(".csv")


def parse_filename(name) -> tuple[dict, int]:
    """Inverse of `legacy_filename`: a file name or path (with or without `.csv`) → (cell parameters, seed).

    The cell holds every parameter except the seed, as `legacy_filename` takes them, with `M`, `N` and `tau` at
    `SIZE_DEFAULTS` when their suffix is absent. An adaptive name (`adaptive_suffix`) adds all of `ADAPTIVE_DEFAULTS`
    (absent optional suffixes at their defaults); a name without it has none of those keys. Values are as rounded in the name (`rho = 0.33`). Detailed names
    (in `detailed/`, ending in `_detailed`) parse too; `is_detailed` tells them apart. Raises `ValueError` for any
    other name.
    """
    match = _FILENAME.fullmatch(_stem(name))
    if match is None:
        raise ValueError(f"not a legacy simulation file name: {name}")
    g = match.groupdict()
    ext = float(g["ext_strength"])
    cell = dict(link_prob=float(g["link_prob"]), init_w=float(g["init_w"]), beta=float(g["beta"]),
                rho=_parse_rho(g["rho"]), eps=float(g["eps"]), mu=float(g["mu"]), fixedBNat100=g["fixed"] is not None,
                ext_strength=int(ext) if ext.is_integer() else ext, lam=float(g["lam"] or 0.0),
                n_events=2 if g["events"] else 1,
                **{k: default if g[k] is None else float(g[k]) for k, default in SIZE_DEFAULTS.items()})
    sizes = [k for k in SIZE_DEFAULTS if not float(cell[k]).is_integer()]
    if sizes:
        raise ValueError(f"not a legacy simulation file name ({', '.join(sizes)} must be whole): {name}")
    cell.update({k: int(cell[k]) for k in SIZE_DEFAULTS})
    if g["phi"] is not None:
        w_min = ADAPTIVE_DEFAULTS["w_min"] if g["w_min"] is None else float(g["w_min"])
        cell.update(phi=float(g["phi"]), d=float(g["d"]), sigma=float(g["sigma"]), K=int(g["K"]), q=float(g["q"]),
                    budget={None: "none", "_budget": "strength", "_split": "split"}[g["budget"]], null=g["null"] is not None,
                    w_min=w_min, tolerance=None if g["tolerance"] is None else float(g["tolerance"]),
                    floor=0.0 if g["floor"] is None else float(g["floor"]),
                    cost=0.0 if g["cost"] is None else float(g["cost"]),
                    discovery="dense" if g["dense"] else "sampled",
                    rewire_until=None if g["rewire_until"] is None else int(g["rewire_until"]))
    return cell, int(g["seed"])


def is_detailed(name) -> bool:
    """Whether a file name or path is a detail-mode run's: under a `detailed/` folder or ending in `_detailed`."""
    return Path(name).parent.name == "detailed" or _stem(name).endswith("_detailed")

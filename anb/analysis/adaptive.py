"""The adaptive network's analysis: per-run and per-agent extracts, variant labels, comparisons, responses, figures.

Ports `analyse_adaptive_extract.py` and `analyse_adaptive_network.py` (see `docu/adaptive-network-analysis.md`) onto
the folder index, `FigureResult` and `make_all`. A sweep of `AdaptiveNetwork` runs (`phi > 0`, each with an `.npz` of
adjacency snapshots) is read together with a **baseline** folder of static runs of the same setup. Each run becomes
one row of numbers at t = 0 / 1 / 100 / 200 (`extract`, cached); the variants are named from their parameters
(`variant_label`), compared with Mann–Whitney tests (`compare`, `default_comparisons`) and shown in two tables and
two figures.

What the ensemble output stores decides two things:

- t = 91–100 is **not** in an ensemble CSV: it holds t = 0, 100, 200 and the window means 95.5 / 145.5 / 195.5. (The
  `.npz` has the adjacency at every tracked step, the beliefs don't.) A run is `unsettled` when the focal sign of
  at least `unsettled` agents differs between the 95.5 window mean and t = 100 (`unsettled_agents`): the t = 91
  against t = 100 comparison of the spec, with the window mean for t = 91. Changes the mean doesn't show are missed.
- The static runs have no snapshots. Their strengths and densities are the degrees (weight 1 per link), and their
  social field is rebuilt from `Hsoc` (exact for x_i = ±1, NaN for x_i = 0); `hsoc` says whether the runs recorded the
  neighbour sum (`"sum"`, `SocialEnergy`'s default) or the old neighbour mean (`"mean"`).
"""

import hashlib
import warnings
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse.csgraph import connected_components
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

from anb.io import ADAPTIVE_DEFAULTS

from .index import index_folder
from .output import FigureResult, LatexTable
from .select import CONFIG_FIELDS, PAPER, Baseline, FigureNotApplicable
from .style import SCRIPT_RC, figure_style

STATIC = "static"
SEP = "·"
CONSENSUS = 0.95  # focal majority share at t = 100 from which a run counts as in consensus
UNSETTLED = 1  # agents whose focal sign changes in the before window for a run to count as unsettled
SETUP_FIELDS = ("link_prob", "beta", "rho", "lam", "n_events", "M", "N", "tau")  # what a `Baseline` fixes here
HSOC = ("sum", "mean")
RESPONSES = ("compliant", "resilient", "resistant")
MISALIGNED = ("compliant", "resilient", "resistant", "latecompliant")
COLUMNS = ["t", "id", "n_nbs", "Hsoc", "Hpers", "Hpersfoc", "x_focal", "compliant", "resilient", "resistant",
           "latecompliant", "persistPos", "nonpersistPos"]
RESPONSE_COLUMNS = ["compliant", "resilient", "resistant", "latecompliant", "persistPos", "nonpersistPos"]
SNAPSHOTS = (0, 1, 100, 200)
BEFORE, ONSET, T_END = 95.5, 100.0, 200.0
CACHE_VERSION = 1
# Default tests (column → the lowest pressure it is tested at): the response shares need a pressure, the state doesn't.
TESTED = {"resistant_sh": 1, "resilient_sh": 1, "compliant_sh": 1, "cross_share_100": 0, "consensus_100": 0,
          "extreme_100": 0}
STATE_LABELS = {
    "cross_share_100": "cross-camp weight share", "strength_100": "mean strength", "density_100": "density",
    "components_100": "components", "assort_100": "belief assortativity", "extreme_100": "extreme share",
    "consensus_100": "consensus", "Hsoc_100": r"$H_{\mathrm{soc}}$", "maxw_all": "maximum weight",
}
# The dataviz default slots; the first four are the old script's colours of static, homophilic, budget, null.
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8e5bd6", "#d6457a", "#3aa8c4", "#7a7a7a")


class Extract(NamedTuple):
    """The per-run frame (one row per ensemble run) and the per-agent frame (one row per misaligned agent)."""

    runs: pd.DataFrame
    agents: pd.DataFrame


# Variant labels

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


# Extracting a run

def _belief_stats(x, tag):
    return {f"pos_{tag}": np.mean(x > 0), f"neg_{tag}": np.mean(x < 0), f"extreme_{tag}": np.mean(np.abs(x) >= 0.9),
            f"consensus_{tag}": max(np.mean(x > 0), np.mean(x < 0)), f"var_{tag}": np.var(x)}


def _net_stats(a, x, tag):
    """The network numbers of the adjacency `a` with focal beliefs `x` (the camps are x's signs)."""
    n = len(x)
    s = a.sum(1)
    sx = np.sign(x)
    opposite = (sx[:, None] * sx[None, :]) < 0
    total = a.sum()
    out = {f"density_{tag}": (a > 0).sum() / (n * (n - 1)), f"strength_{tag}": s.mean(), f"maxw_{tag}": a.max(),
           f"cross_share_{tag}": (a * opposite).sum() / total if total > 0 else np.nan,
           f"isolated_{tag}": np.mean(s == 0), f"assort_{tag}": np.nan}
    if total > 0:  # Newman's weighted assortativity of x across the links
        mean = (s @ x) / total
        covariance = (a * np.outer(x - mean, x - mean)).sum() / total
        variance = (s * (x - mean) ** 2).sum() / total
        out[f"assort_{tag}"] = covariance / variance if variance > 0 else np.nan
    out[f"components_{tag}"] = connected_components(a > 0, directed=False)[0]
    return out


def _snapshot(adjacency, times, t):
    return adjacency[times.index(t)] if t in times else None


def _extract_run(row: dict, hsoc: str):
    """One run's record and its misaligned agents' rows; `None` when its snapshots are missing.

    `row` is an index row (`index_folder`). Static runs (`phi` 0) have no `.npz`.
    """
    path = Path(row["path"])
    label = variant_label(row)
    static = label == STATIC
    npz = path.with_suffix(".npz")
    if not static and not npz.exists():
        return None
    frame = pd.read_csv(path, usecols=lambda c: c in COLUMNS)
    by_t = {t: g.sort_values("id") for t, g in frame.groupby("t")}
    missing = [t for t in (0.0, BEFORE, ONSET, T_END) if t not in by_t]
    if missing:
        raise ValueError(f"{path.name} has no row at t = {', '.join(map(str, missing))}; the adaptive analysis "
                         "reads ensemble output on the paper's time structure")
    record = {k: v for k, v in row.items() if k not in ("path", "detailed")}
    record.update(file=path.name, variant=label)
    x = {t: by_t[t].x_focal.to_numpy() for t in (0.0, ONSET, T_END)}
    for t in (0.0, ONSET, T_END):
        tag = int(t)
        record.update(_belief_stats(x[t], tag))
        record[f"n_nbs_{tag}"] = by_t[t].n_nbs.mean()
        record[f"Hsoc_{tag}"] = by_t[t].Hsoc.mean()
        record[f"Hpers_{tag}"] = by_t[t].Hpers.mean()
    before, at100 = by_t[BEFORE], by_t[ONSET]
    for k in RESPONSE_COLUMNS:
        record[k] = int(before[k].sum())
    record["misaligned"] = int(before[list(MISALIGNED)].sum().sum())
    x100 = x[ONSET]
    # focal signs that differ between the t = 91-100 window mean and t = 100 (the window rows themselves aren't stored)
    record["unsettled_agents"] = int((np.sign(before.x_focal.to_numpy()) * np.sign(x100) < 0).sum())
    if static:
        degree = at100.n_nbs.to_numpy().astype(float)  # a weight of 1 per link
        rho = 1 / 3 if round(float(row["rho"]), 2) == 0.33 else float(row["rho"])
        with np.errstate(divide="ignore", invalid="ignore"):
            neighbour_sum = np.where(x100 != 0, -at100.Hsoc.to_numpy() / (rho * x100), np.nan)  # rho * sum A x / rho
            if hsoc == "mean":  # the old metric divided by the degree
                neighbour_sum = neighbour_sum * degree
            field = rho * neighbour_sum
            mean_neighbour = neighbour_sum / np.where(degree > 0, degree, np.nan)
            cross = degree * (1 - np.sign(x100) * mean_neighbour) / 2  # opposite-sign weight, exact for x = +-1
            cross_share = cross / np.where(degree > 0, degree, np.nan)
        n = len(x100)
        record.update(strength_100=degree.mean(), density_100=degree.mean() / (n - 1), maxw_all=1.0,
                      isolated_100=np.mean(degree == 0), components_100=np.nan, assort_100=np.nan,
                      cross_share_100=np.nansum(cross) / degree.sum() if degree.sum() > 0 else np.nan)
        strength = degree
    else:
        with np.load(npz) as z:
            times, adjacency = [int(t) for t in z["times"]], z["adjacency"]
        a100 = adjacency[times.index(100)]
        strength = a100.sum(1)
        field = (1 / 3 if round(float(row["rho"]), 2) == 0.33 else float(row["rho"])) * (a100 @ x100)
        camp = np.sign(x100)
        cross_weight = (a100 * ((camp[:, None] * camp[None, :]) < 0)).sum(1)
        cross_share = np.where(strength > 0, cross_weight / np.where(strength > 0, strength, 1), np.nan)
        for t in SNAPSHOTS:
            snapshot = _snapshot(adjacency, times, t)
            if snapshot is not None:
                record.update(_net_stats(snapshot, x[float(t)] if float(t) in x else x[0.0], str(t)))
        density150 = _snapshot(adjacency, times, 150)
        record["density_150"] = np.nan if density150 is None else (density150 > 0).sum() / (len(x100) * (len(x100) - 1))
        record["maxw_all"] = adjacency.max()
        s0 = adjacency[0].sum(1)
        ok = s0 > 0
        record["budget_dev_100"] = np.max(np.abs(strength[ok] - s0[ok]) / s0[ok]) if ok.any() else np.nan
    misaligned = before[list(MISALIGNED)].sum(axis=1).to_numpy() > 0
    ids = before.id.to_numpy()
    if not (ids == at100.id.to_numpy()).all():
        raise ValueError(f"{path.name}: the agents of the t = 95.5 and t = 100 rows differ")
    response = np.select([before[k] == 1 for k in MISALIGNED], list(MISALIGNED), "aligned")
    agents = pd.DataFrame({
        "file": path.name, "variant": label, "init_w": row["init_w"], "eps": row["eps"], "mu": row["mu"],
        "fixedBNat100": row["fixedBNat100"], "s": row["s"], "seed": row["seed"], "id": ids, "x100": x100,
        "strength100": strength, "field100": field, "cross_share100": cross_share,
        "Hpersfoc100": at100.Hpersfoc.to_numpy(), "resp": response})[misaligned]
    return record, agents


def _fingerprint(rows: list[dict], hsoc: str) -> str:
    """A hash of the extract's inputs: each run's file (and snapshot file) name, size and mtime, and the way it's read."""
    digest = hashlib.sha1(f"{CACHE_VERSION}|{hsoc}".encode())
    for row in rows:
        path = Path(row["path"])
        for file in (path, path.with_suffix(".npz")):
            if file.exists():
                stat = file.stat()
                digest.update(f"|{file.name}|{stat.st_size}|{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def _cache_file(sim_dir, cache_dir) -> Path:
    where = hashlib.sha1(str(Path(sim_dir).resolve()).encode()).hexdigest()[:10]
    return Path(cache_dir) / f"adaptive_{Path(sim_dir).resolve().name}_{where}.pkl"


def extract(sim_dir, *, cache_dir=None, index=None, hsoc="sum", n_jobs=1) -> Extract:
    """The per-run and per-agent frames of every ensemble run in `sim_dir`; cached in `cache_dir` when given.

    One row of the run frame per indexed ensemble CSV: the index's parameter columns, `file`, the `variant` label
    (`variant_label`), belief statistics at t = 0 / 100 / 200 (`pos_`, `neg_`, `extreme_`, `consensus_`, `var_`,
    `n_nbs_`, `Hsoc_`, `Hpers_` + the time), network statistics of the snapshots at t = 0 / 1 / 100 / 200
    (`density_`, `strength_`, `maxw_`, `cross_share_`, `isolated_`, `assort_`, `components_`; for static runs the
    t = 100 ones from the degrees), `density_150`, `maxw_all` (the largest weight in any snapshot), `budget_dev_100`,
    the response counts, `misaligned` and `unsettled_agents`. The agent frame has the misaligned agents (`resp` is
    their response type) with the t = 100 state: belief, strength, the social `field100` (ρ Σ A x) and the opposite-sign
    weight share. `hsoc` is the form of the `Hsoc` column the static runs recorded (`"sum"` or `"mean"`), the
    way their field is rebuilt. Adaptive runs without their `.npz` are left out with a warning. `n_jobs` > 1 reads
    the CSVs in parallel (joblib).

    The cache is one file per folder, valid while the names, sizes and mtimes of all the files and `hsoc` are the same;
    a changed folder is read again and the file replaced.
    """
    if hsoc not in HSOC:
        raise ValueError(f"hsoc must be one of {', '.join(HSOC)}, got {hsoc!r}")
    index = index_folder(sim_dir) if index is None else index
    rows = index[~index.detailed.to_numpy(bool)].to_dict("records")
    cache = None if cache_dir is None else _cache_file(sim_dir, cache_dir)
    fingerprint = _fingerprint(rows, hsoc) if cache is not None else None
    if cache is not None and cache.exists():
        try:
            stored = pd.read_pickle(cache)
            if stored["fingerprint"] == fingerprint:
                return Extract(stored["runs"], stored["agents"])
        except Exception:  # an unreadable cache is a missing one
            pass
    if n_jobs == 1:
        results = [_extract_run(row, hsoc) for row in rows]
    else:
        results = Parallel(n_jobs=n_jobs, batch_size=16)(delayed(_extract_run)(row, hsoc) for row in rows)
    skipped = [row["path"] for row, result in zip(rows, results) if result is None]
    if skipped:
        warnings.warn(f"{len(skipped)} adaptive run(s) in {sim_dir} have no .npz snapshots and are left out, e.g. "
                      f"{Path(skipped[0]).name}", UserWarning, stacklevel=2)
    results = [result for result in results if result is not None]
    runs = pd.DataFrame([record for record, _ in results])
    agents = pd.concat([frame for _, frame in results], ignore_index=True) if results else pd.DataFrame()
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(dict(fingerprint=fingerprint, runs=runs, agents=agents), cache)
    return Extract(runs, agents)


# Flags and shares

def flag_runs(runs: pd.DataFrame, *, consensus: float = CONSENSUS, unsettled: int = UNSETTLED) -> pd.DataFrame:
    """`runs` with the flags `consensus` and `unsettled` and the response shares of the other runs.

    A run is in `consensus` when its focal majority share at t = 100 (`consensus_100`) is at least `consensus`, and
    `unsettled` when `unsettled_agents` (focal signs that differ between the t = 91–100 window mean and t = 100) is at
    least `unsettled`. `compliant_sh`, `resilient_sh`, `resistant_sh` (of the misaligned agents) and `changed_sh`
    (compliant + resilient) are NaN for flagged runs and for runs without a misaligned agent.
    """
    out = runs.copy()
    out["consensus"] = out.consensus_100 >= consensus
    out["unsettled"] = out.unsettled_agents >= unsettled
    usable = ~(out.consensus | out.unsettled) & (out.misaligned > 0)
    for name in RESPONSES:
        out[f"{name}_sh"] = (out[name] / out.misaligned.where(out.misaligned > 0)).where(usable)
    out["changed_sh"] = out.compliant_sh + out.resilient_sh
    return out


# The adaptive runs of a base

def _cell_name(row) -> str:
    if row.eps == 0:
        return f"static BN (ω0={row.init_w:g})"
    if row.fixedBNat100:
        return "BN frozen at 100"
    return f"μ={row.mu:g}" + (f", ω0={row.init_w:g}" if row.init_w != 0.2 else "")


def _in_setup(frame: pd.DataFrame, base: Baseline) -> pd.Series:
    """The rows of `frame` in the base's setup (`SETUP_FIELDS`), as file names round it."""
    wanted = base.rounded()
    mask = pd.Series(True, index=frame.index)
    for name in SETUP_FIELDS:
        mask &= np.isclose(frame[name].to_numpy(float), float(wanted[name]), rtol=0, atol=1e-9)
    return mask


def _is_adaptive(index: pd.DataFrame) -> pd.Series:
    if "phi" not in index.columns:
        return pd.Series(False, index=index.index)
    return index.phi.fillna(0).to_numpy(float) > 0


def _not_applicable(item, why):
    warnings.warn(f"{item} not applicable: {why}", FigureNotApplicable, stacklevel=4)


def adaptive_runs(sim_dir, *, baseline=None, base: Baseline = PAPER, cache_dir=None, index=None, baseline_index=None,
                  hsoc="sum", n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED,
                  item="adaptive analysis") -> Extract | None:
    """The `extract` of `sim_dir` and of the static `baseline` folder, in the setup of `base`, flagged and with cells.

    The base fixes `SETUP_FIELDS` (link probability, β, ρ, λ, events, M, N, τ); the BN cell, the pressures and every
    adaptive parameter stay free. The run frame has `flag_runs`' columns and `cell` (the BN config's name); the agent
    frame only the agents of those runs. `None`, with a `FigureNotApplicable`, without a baseline folder, without
    adaptive runs (`phi > 0`) in `sim_dir`'s setup, or without static ones in the baseline's. Both folders are
    extracted with `cache_dir` as `extract` does; `item` names the caller in the warnings.
    """
    if baseline is None:
        _not_applicable(item, "needs a baseline folder of static runs (baseline=..., --baseline)")
        return None
    index = index_folder(sim_dir) if index is None else index
    baseline_index = index_folder(baseline) if baseline_index is None else baseline_index
    ensemble = ~index.detailed.to_numpy(bool)
    if not (_is_adaptive(index) & _in_setup(index, base) & ensemble).any():
        _not_applicable(item, f"no adaptive-network runs (phi > 0) of the base setup in {sim_dir}")
        return None
    if not (~_is_adaptive(baseline_index) & _in_setup(baseline_index, base) & ~baseline_index.detailed.to_numpy(bool)).any():
        _not_applicable(item, f"no static runs of the base setup in the baseline folder {baseline}")
        return None
    folders = [(sim_dir, index), (baseline, baseline_index)]
    if Path(sim_dir).resolve() == Path(baseline).resolve():  # the same folder as both: its runs count once
        folders = folders[:1]
    parts = [extract(folder, cache_dir=cache_dir, index=folder_index, hsoc=hsoc, n_jobs=n_jobs)
             for folder, folder_index in folders]
    runs = pd.concat([part.runs for part in parts], ignore_index=True)
    agents = pd.concat([part.agents for part in parts], ignore_index=True)
    runs = runs[_in_setup(runs, base)]
    agents = agents[agents.file.isin(runs.file)]
    cell = _base_cell(runs, base)
    for kind, present in (("adaptive-network (phi > 0)", cell.variant != STATIC), ("static", cell.variant == STATIC)):
        if not present.any():
            _not_applicable(item, f"no {kind} runs of the base setup in the base's BN cell (init_w {base.init_w:g}, "
                                  f"eps {base.eps:g}, mu {base.mu:g}, fixedBNat100 {base.fixedBNat100})")
            return None
    runs = flag_runs(runs, consensus=consensus, unsettled=unsettled)
    runs["cell"] = runs.apply(_cell_name, axis=1)
    return Extract(runs.reset_index(drop=True), agents.reset_index(drop=True))


def _base_cell(frame: pd.DataFrame, base: Baseline) -> pd.DataFrame:
    """The rows of `frame` (runs or agents) in the base's BN cell (ω0, ε, μ, fixedBNat100)."""
    mask = np.ones(len(frame), dtype=bool)
    for name in CONFIG_FIELDS:
        value = getattr(base, name)
        mask &= (frame[name].to_numpy(bool) == bool(value)) if name == "fixedBNat100" else \
            np.isclose(frame[name].to_numpy(float), float(value), rtol=0, atol=1e-9)
    return frame[mask]


def _name(stem: str, base: Baseline) -> str:
    """`stem` and the base's suffix, the BN cell fields (which the items select on) included."""
    return stem + base.suffix()


def _table(latex: str, name: str, data: pd.DataFrame) -> LatexTable:
    table = LatexTable(latex, name)
    table.data = data
    return table


# Comparisons

def compare(a: pd.DataFrame, b: pd.DataFrame, column: str, *, by=("cell", "s"), min_runs: int = 5) -> pd.DataFrame:
    """Mann–Whitney tests of `column` between two sets of runs, per group of `by`, with Holm's correction.

    `a` and `b` are run frames (e.g. two variants). For each value of `by` both have, with at least `min_runs` non-NaN
    values each: the means, the two-sided Mann–Whitney p and Cliff's δ = 2U/(n_a n_b) − 1 (positive when `a` tends
    to be larger). `p_holm` corrects over the groups of this call. Constant data have p = 1 and δ = 0. Columns: the
    `by` columns, `n_a`, `n_b`, `mean_a`, `mean_b`, `cliffs_delta`, `p`, `p_holm`.
    """
    by = list(by)
    groups_a = dict(tuple(a.groupby(by))) if by else {(): a}
    groups_b = dict(tuple(b.groupby(by))) if by else {(): b}
    rows = []
    for key in sorted(set(groups_a) & set(groups_b)) if by else [()]:
        x = groups_a.get(key, a.iloc[:0])[column].dropna().to_numpy(float)
        y = groups_b.get(key, b.iloc[:0])[column].dropna().to_numpy(float)
        if len(x) < min_runs or len(y) < min_runs:
            continue
        if np.ptp(np.r_[x, y]) == 0:
            u, p = len(x) * len(y) / 2, 1.0
        else:
            u, p = mannwhitneyu(x, y, alternative="two-sided")
        rows.append({**dict(zip(by, key)), "n_a": len(x), "n_b": len(y), "mean_a": x.mean(), "mean_b": y.mean(),
                     "cliffs_delta": 2 * u / (len(x) * len(y)) - 1, "p": p})
    out = pd.DataFrame(rows, columns=[*by, "n_a", "n_b", "mean_a", "mean_b", "cliffs_delta", "p"])
    out["p_holm"] = multipletests(out.p, method="holm")[1] if len(out) else pd.Series(dtype=float)
    return out


def _default_pairs(labels) -> list[tuple[str, str]]:
    pairs = [(v, STATIC) for v in labels if v != STATIC and STATIC in labels]
    pairs += [(v, v + SEP + "null") for v in labels if not _is_null(v) and v + SEP + "null" in labels]
    if "strength" in labels:
        pairs += [(v, "strength") for v in labels if v.split(SEP)[0] == "split" and not _is_null(v)]
    return pairs


def default_comparisons(runs: pd.DataFrame, *, columns=None, by=("cell", "s"), min_runs: int = 5) -> pd.DataFrame:
    """`compare` for the standard pairs of the variants in `runs`: the tests of the first sweep, from what is present.

    The pairs: each adaptive variant against `static`, each rule against its matched `·null`, and each `split` rule
    against `strength`. `columns` maps the tested columns to the lowest pressure they are tested at (default
    `TESTED`: the response shares of the unflagged runs at s ≥ 1, the cross-camp share, consensus and extremity at
    t = 100 for all s). Holm's correction runs within each pair and column. Columns: `comparison`, `a`, `b`, `column`,
    then `compare`'s.
    """
    columns = TESTED if columns is None else columns
    parts = []
    for a_label, b_label in _default_pairs(set(runs.variant)):
        a, b = runs[runs.variant == a_label], runs[runs.variant == b_label]
        for column, s_min in columns.items():
            result = compare(a[a.s >= s_min], b[b.s >= s_min], column, by=by, min_runs=min_runs)
            result.insert(0, "column", column)
            result.insert(0, "b", b_label)
            result.insert(0, "a", a_label)
            result.insert(0, "comparison", f"{a_label} vs {b_label}")
            parts.append(result)
    if not parts:
        return pd.DataFrame(columns=["comparison", "a", "b", "column", *by, "n_a", "n_b", "mean_a", "mean_b",
                                     "cliffs_delta", "p", "p_holm"])
    return pd.concat(parts, ignore_index=True)


# Tables

def _state(runs: pd.DataFrame, base: Baseline) -> pd.DataFrame:
    """The state before the pressure per variant (rows) and statistic (columns `(statistic, mean | sd)`): the base cell
    at the lowest pressure, where t = 100 doesn't depend on the pressure yet."""
    cell = _lowest(_base_cell(runs, base))
    columns = list(STATE_LABELS)
    grouped = cell.groupby("variant")[columns]
    mean, sd = grouped.mean(), grouped.std()
    out = pd.concat({"runs": cell.groupby("variant").size().to_frame("n"), **{
        column: pd.DataFrame({"mean": mean[column], "sd": sd[column]}) for column in columns}}, axis=1)
    return out.reindex(_ordered(out.index))


def _lowest(frame: pd.DataFrame, positive: bool = False) -> pd.DataFrame:
    """The rows of `frame` at each variant's own lowest pressure (the lowest above 0 with `positive`, where it has one)."""
    s = frame.s.where(frame.s > 0) if positive else frame.s
    lowest = s.groupby(frame.variant).transform("min")
    lowest = lowest.fillna(frame.s.groupby(frame.variant).transform("min"))
    return frame[frame.s == lowest]


def _pm(mean, sd, digits=3) -> str:
    if not np.isfinite(mean):
        return "--"
    return f"${mean:.{digits}f}$" if not np.isfinite(sd) else f"${mean:.{digits}f} \\pm {sd:.{digits}f}$"


def adaptive_state(sim_dir, *, baseline=None, base: Baseline = PAPER, cache_dir=None, index=None, baseline_index=None,
                   hsoc="sum", n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED) -> LatexTable | None:
    """The state before the pressure (t = 100) of every variant: mean ± sd over the runs of the base's BN cell.

    Cross-camp weight share, mean strength, density, components, belief assortativity, extreme share, consensus,
    H_soc and the maximum weight ever (`STATE_LABELS`), from the lowest pressure present (t = 100 doesn't depend on
    the pressure). Static runs have strength and density from their degrees and no components or assortativity.
    The other parameters are `adaptive_runs`'. `data`: the DataFrame
    (variants × `(statistic, "mean" | "sd")`). The name is `adaptive_state` plus the base suffix.
    """
    extracted = adaptive_runs(sim_dir, baseline=baseline, base=base, item="adaptiveState",
                              cache_dir=cache_dir, index=index, baseline_index=baseline_index, hsoc=hsoc,
                              n_jobs=n_jobs, consensus=consensus, unsettled=unsettled)
    if extracted is None:
        return None
    data = _state(extracted.runs, base)
    lines = ["\\begin{table}[ht]", "\\centering",
             "\\caption{State of the network before the pressure (t = 100), mean $\\pm$ sd over runs}",
             f"\\begin{{tabular}}{{l{'c' * len(data)}}}", "\\toprule",
             " & " + " & ".join(_latex_label(v) for v in data.index) + " \\\\", "\\midrule"]
    for column, label in STATE_LABELS.items():
        lines.append(f"{label} & " + " & ".join(_pm(data.loc[v, (column, "mean")], data.loc[v, (column, "sd")])
                                                 for v in data.index) + " \\\\")
    lines += ["\\midrule", "runs & " + " & ".join(f"{int(data.loc[v, ('runs', 'n')])}" for v in data.index) + " \\\\",
              "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return _table("\n".join(lines), _name("adaptive_state", base), data)


def _responses(runs: pd.DataFrame, base: Baseline) -> pd.DataFrame:
    """Per (variant, s > 0) of the base cell: the runs, the flagged ones, those the shares come from and the shares."""
    cell = _base_cell(runs, base)
    cell = cell[cell.s > 0]
    rows = []
    for (variant, s), group in cell.groupby(["variant", "s"]):
        rows.append({"variant": variant, "s": s, "runs": len(group), "consensus": int(group.consensus.sum()),
                     "unsettled": int(group.unsettled.sum()), "used": int(group.resistant_sh.notna().sum()),
                     **{name: group[f"{name}_sh"].mean() for name in RESPONSES},
                     **{f"{name}_sem": group[f"{name}_sh"].sem() for name in RESPONSES}})
    out = pd.DataFrame(rows, columns=["variant", "s", "runs", "consensus", "unsettled", "used", *RESPONSES,
                                      *(f"{name}_sem" for name in RESPONSES)])
    order = {v: i for i, v in enumerate(_ordered(out.variant))}
    out = out.sort_values(["variant", "s"], key=lambda col: col.map(order) if col.name == "variant" else col,
                          kind="stable")
    return out.set_index(["variant", "s"])


def adaptive_response_table(sim_dir, *, baseline=None, base: Baseline = PAPER, cache_dir=None, index=None, baseline_index=None,
                            hsoc="sum", n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED) -> LatexTable | None:
    """The response shares per variant and pressure s > 0, with the runs that were left out counted next to them.

    A run in consensus (`consensus_100` ≥ `consensus`, default 0.95) or unsettled (see the module's note) is counted
    but not in the shares; so is one without a misaligned agent. The columns are `runs`, `consensus`, `unsettled`,
    `used` (the runs the shares are the mean of) and the mean shares of the misaligned agents that complied, were
    resilient or resisted (`data` also has their `_sem`). The other parameters are `adaptive_runs`'. The name is `adaptive_responses_table` plus the base suffix.
    """
    extracted = adaptive_runs(sim_dir, baseline=baseline, base=base, item="adaptiveResponseTable",
                              cache_dir=cache_dir, index=index, baseline_index=baseline_index, hsoc=hsoc,
                              n_jobs=n_jobs, consensus=consensus, unsettled=unsettled)
    if extracted is None:
        return None
    data = _responses(extracted.runs, base)
    lines = ["\\begin{table}[ht]", "\\centering",
             "\\caption{Response shares of the misaligned agents; runs in consensus or unsettled are counted but "
             "not in the shares}", "\\begin{tabular}{lcccccccc}", "\\toprule",
             "variant & $s$ & runs & consensus & unsettled & used & compliant & resilient & resistant \\\\",
             "\\midrule"]
    for (variant, s), row in zip(data.index, data.to_dict("records")):  # not iterrows: it would upcast the counts
        shares = " & ".join("--" if np.isnan(row[name]) else f"{row[name]:.3f}" for name in RESPONSES)
        lines.append(f"{_latex_label(variant)} & {s:g} & {row['runs']} & {row['consensus']} & {row['unsettled']} & "
                     f"{row['used']} "
                     f"& {shares} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return _table("\n".join(lines), _name("adaptive_responses_table", base), data)


# Figures

def _style(ax):
    ax.grid(alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _colours(variants) -> dict[str, str]:
    return {v: PALETTE[i % len(PALETTE)] for i, v in enumerate(variants)}


def adaptive_responses(sim_dir, *, baseline=None, base: Baseline = PAPER, cache_dir=None, index=None, baseline_index=None,
                       hsoc="sum", n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED) -> FigureResult | None:
    """The response shares (compliant, resilient, resistant) over the pressure, one line per variant.

    Each point is the mean over the base cell's runs that are neither in consensus nor unsettled, with its 95 % interval
    (1.96 × the standard error); `data` also has the run counts. The other parameters are `adaptive_runs`'. The name
    is `adaptive_responses` plus the base suffix.
    """
    extracted = adaptive_runs(sim_dir, baseline=baseline, base=base, item="adaptiveResponses",
                              cache_dir=cache_dir, index=index, baseline_index=baseline_index, hsoc=hsoc,
                              n_jobs=n_jobs, consensus=consensus, unsettled=unsettled)
    if extracted is None:
        return None
    table = _responses(extracted.runs, base).reset_index()
    long = pd.concat([pd.DataFrame({
        "variant": table.variant, "response": name, "s": table.s, "share": table[name], "sem": table[f"{name}_sem"],
        "n_runs": table.runs, "n_consensus": table.consensus, "n_unsettled": table.unsettled, "n_used": table.used})
        for name in RESPONSES], ignore_index=True)
    variants = _ordered(table.variant)
    colours = _colours(variants)
    levels = sorted(table.s.unique())
    with figure_style(SCRIPT_RC):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
        for ax, name in zip(axes, RESPONSES):
            for variant in variants:
                part = long[(long.variant == variant) & (long.response == name)]
                ax.errorbar(part.s, part.share, yerr=1.96 * part["sem"].fillna(0), color=colours[variant], lw=2,
                            marker="o", ms=5, capsize=0, label=variant)
            ax.set_xscale("log", base=2)
            ax.set_xticks(levels, [f"{s:g}" for s in levels])
            ax.minorticks_off()
            ax.set_title(name)
            ax.set_xlabel("pressure s")
            _style(ax)
        axes[0].set_ylabel("share of misaligned agents")
        axes[-1].legend(frameon=False)
        fig.suptitle("Responses to pressure of runs neither in consensus nor unsettled, mean ± 95 % CI", fontsize=9)
        fig.tight_layout()
    return FigureResult(fig, long, _name("adaptive_responses", base))


def adaptive_pull(sim_dir, *, baseline=None, base: Baseline = PAPER, cache_dir=None, index=None, baseline_index=None,
                  hsoc="sum", n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED) -> FigureResult | None:
    """The social pull on the misaligned agents against the pressure, and the cross-camp ties left before it.

    Left: per variant, the box plot of −ρ Σ A x at t = 100 (the pull to the old side; one copy of each agent, from
    the lowest pressure present; symlog axis) with the pressure levels as vertical lines. Right: the mean share of
    link weight that crosses the camps at t = 100. `data` is long: `panel` is `pull` (one row per agent: `seed`,
    `id`, `s`) or `cross_share` (one row per run), `value` the plotted number. The other parameters are `adaptive_runs`'. The name is `adaptive_pull` plus the base suffix.
    """
    extracted = adaptive_runs(sim_dir, baseline=baseline, base=base, item="adaptivePull",
                              cache_dir=cache_dir, index=index, baseline_index=baseline_index, hsoc=hsoc,
                              n_jobs=n_jobs, consensus=consensus, unsettled=unsettled)
    if extracted is None:
        return None
    runs, agents = _base_cell(extracted.runs, base), _base_cell(extracted.agents, base)
    agents = _lowest(agents[np.isfinite(agents.field100)], positive=True)
    state = _state(extracted.runs, base)
    variants = list(state.index)
    colours = _colours(variants)
    cell = _lowest(runs)
    data = pd.concat([
        pd.DataFrame({"panel": "pull", "variant": agents.variant, "value": -agents.field100, "seed": agents.seed,
                      "id": agents.id, "s": agents.s}),
        pd.DataFrame({"panel": "cross_share", "variant": cell.variant, "value": cell.cross_share_100,
                      "seed": cell.seed, "id": np.nan, "s": cell.s})], ignore_index=True)
    with figure_style(SCRIPT_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.4, 1]})
        pulls = [-agents.loc[agents.variant == v, "field100"].to_numpy() for v in variants]
        boxes = ax1.boxplot([p if len(p) else np.array([np.nan]) for p in pulls], orientation="horizontal",
                            tick_labels=[v for v in variants], widths=0.5, showfliers=False,
                            patch_artist=True, medianprops={"color": "black", "lw": 1.5})
        for patch, variant in zip(boxes["boxes"], variants):
            patch.set_facecolor(colours[variant])
            patch.set_alpha(0.85)
        for s in sorted(runs.s[runs.s > 0].unique()):
            ax1.axvline(s, color="0.5", lw=1, ls="--")
            ax1.text(s * 1.06, 0.45, f"s={s:g}", ha="left", fontsize=7, color="0.35")
        ax1.set_xscale("symlog", linthresh=1)
        ax1.axvline(0, color="0.2", lw=0.8)
        ax1.invert_yaxis()
        ax1.set_xlabel("social pull to the old side, −ρ Σ A x at t = 100 (symlog)")
        ax1.set_title("Misaligned agents: social pull vs. pressure levels")
        cross = state[("cross_share_100", "mean")].reindex(variants)
        ax2.barh(range(len(variants)), cross.fillna(0).to_numpy(), color=[colours[v] for v in variants], height=0.5)
        ax2.set_yticks(range(len(variants)), [v for v in variants])
        for i, value in enumerate(cross.to_numpy()):
            if np.isfinite(value):
                ax2.text(value + 0.01, i, f"{value:.3f}", va="center", fontsize=8)
        ax2.invert_yaxis()
        ax2.set_xlim(0, max(0.5, np.nanmax(cross.to_numpy(float), initial=0) * 1.2))
        ax2.set_xlabel("opposite-sign share of link weight, t = 100")
        ax2.set_title("Cross-camp ties left before the pressure")
        for ax in (ax1, ax2):
            _style(ax)
        fig.tight_layout()
    return FigureResult(fig, data, _name("adaptive_pull", base))

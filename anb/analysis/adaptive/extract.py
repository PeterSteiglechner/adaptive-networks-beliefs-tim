"""The single-time extract: one row per ensemble run and one per agent, cached per folder.

`adaptive_runs` joins the extracts of the adaptive folder and the static baseline in a base's setup (the static runs'
network is `static_network.static_adjacency`: borrowed from an adaptive run's t = 0 snapshot, or rebuilt from the seed). The two names the tests patch, `extract` and `_extract_run`, are
looked up on the subpackage when they are called, so a patch of `anb.analysis.adaptive.<name>` takes effect.
"""

import hashlib
import sys
import warnings
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ...io import RHO_ONE_THIRD, is_rho_one_third
from ..index import index_folder
from ..select import CONFIG_FIELDS, PAPER, Baseline, FigureNotApplicable
from . import measures as _measures
from .labels import STATIC, variant_label
from .static_network import ADAPTIVE_COLUMNS, static_adjacency
from .measures import (CONSENSUS, MISALIGNED, UNSETTLED, _belief_stats, _net_stats, _snapshot, belief_frustration,
                       flag_runs, isolated, local_homophily, relative_change, sorting_measures, strength,
                       tertiles)

_pkg = sys.modules[__package__]  # the subpackage, where a monkeypatched `extract` / `_extract_run` lives

SETUP_FIELDS = ("link_prob", "beta", "rho", "lam", "n_events", "M", "N", "tau")  # what a `Baseline` fixes here
HSOC = ("sum", "mean")
COLUMNS = ["t", "id", "n_nbs", "Hsoc", "Hpers", "Hpersfoc", "x_focal", "compliant", "resilient", "resistant",
           "latecompliant", "persistPos", "nonpersistPos"]
RESPONSE_COLUMNS = ["compliant", "resilient", "resistant", "latecompliant", "persistPos", "nonpersistPos"]
SNAPSHOTS = (0, 1, 100, 200)
BEFORE, ONSET, T_END = 95.5, 100.0, 200.0
DURING = 145.5  # the window mean of t = 141-150: the ensemble CSV's only rows between t = 100 and t = 200
AGENT_TIMES = {100: ONSET, 150: DURING, 200: T_END}  # the agent measures' times -> the CSV row their beliefs come from
CACHE_VERSION = 4  # 4: the run frame's sorting measures at t = 100/150/200; 3: every agent in the frame, its t = 100/150/200 measures; 2: static runs' real network

MEASURE_SETTINGS = ("NULL_SHUFFLES", "LEIDEN_RUNS", "SORTING_SEED", "FRUSTRATION_MIN_WEIGHT")  # `measures` constants the cached columns depend on


class Extract(NamedTuple):
    """The per-run frame (one row per ensemble run) and the per-agent frame (one row per misaligned agent)."""

    runs: pd.DataFrame
    agents: pd.DataFrame


def _extract_run(row: dict, hsoc: str, adaptive_index=None):
    """One run's record and its misaligned agents' rows; `None` when its snapshots are missing.

    `row` is an index row (`index_folder`). Static runs (`phi` 0) have no `.npz`; their network is
    `static_adjacency(row, adaptive_index)` (`hsoc` no longer matters: the field comes from the adjacency).
    """
    path = Path(row["path"])
    label = variant_label(row)
    static = label == STATIC
    npz = path.with_suffix(".npz")
    if not static and not npz.exists():
        return None
    frame = pd.read_csv(path, usecols=lambda c: c in COLUMNS or c.isdigit() or _is_edge(c))
    by_t = {t: g.sort_values("id") for t, g in frame.groupby("t")}
    missing = [t for t in (0.0, BEFORE, ONSET, DURING, T_END) if t not in by_t]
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
    rho = RHO_ONE_THIRD if is_rho_one_third(row["rho"]) else float(row["rho"])
    if static:  # the real network, constant over time: the same numbers as an adaptive run's
        times = [*SNAPSHOTS[:3], 150, SNAPSHOTS[3]]
        adjacency = np.broadcast_to(static_adjacency(row, adaptive_index, n_nbs=by_t[0.0].n_nbs.to_numpy(float)),
                                    (len(times), len(x100), len(x100)))
    else:
        with np.load(npz) as z:
            times, adjacency = [int(t) for t in z["times"]], z["adjacency"]
    a100 = adjacency[times.index(100)]
    s100 = a100.sum(1)
    field = rho * (a100 @ x100)
    camp = np.sign(x100)
    cross_weight = (a100 * ((camp[:, None] * camp[None, :]) < 0)).sum(1)
    cross_share = np.where(s100 > 0, cross_weight / np.where(s100 > 0, s100, 1), np.nan)
    for t in SNAPSHOTS:
        snapshot = _snapshot(adjacency, times, t)
        if snapshot is not None:
            record.update(_net_stats(snapshot, x[float(t)] if float(t) in x else x[0.0], str(t)))
    snapshot150 = _snapshot(adjacency, times, 150)  # t = 150's beliefs are the window mean of t = 141-150
    if snapshot150 is not None:
        record.update(_net_stats(snapshot150, by_t[DURING].x_focal.to_numpy(float), "150"))
    for tag, stored in AGENT_TIMES.items():  # sorting of the network by the beliefs of that time (`measures.sorting_measures`)
        rows = by_t[stored]
        beliefs = rows[[c for c in rows.columns if c.isdigit()]].to_numpy(float)
        edges = rows[[c for c in rows.columns if _is_edge(c)]].to_numpy(float)
        record.update({f"{name}_{tag}": value for name, value in sorting_measures(
            adjacency[times.index(tag)], rows.x_focal.to_numpy(float), beliefs, edges).items()})
        if tag != 100:
            record[f"rel_change_{tag}"] = relative_change(a100, adjacency[times.index(tag)])
    record["maxw_all"] = adjacency.max()
    s0 = adjacency[0].sum(1)
    ok = s0 > 0
    record["budget_dev_100"] = np.max(np.abs(s100[ok] - s0[ok]) / s0[ok]) if ok.any() else np.nan
    ids = before.id.to_numpy()
    if not (ids == at100.id.to_numpy()).all():
        raise ValueError(f"{path.name}: the agents of the t = 95.5 and t = 100 rows differ")
    response = np.select([before[k] == 1 for k in MISALIGNED], list(MISALIGNED), "aligned")
    agents = pd.DataFrame({
        "file": path.name, "variant": label, "init_w": row["init_w"], "eps": row["eps"], "mu": row["mu"],
        "fixedBNat100": row["fixedBNat100"], "s": row["s"], "seed": row["seed"], "id": ids,
        "field100": field, "cross_share100": cross_share,
        "Hpersfoc100": at100.Hpersfoc.to_numpy(), "resp": response})
    for tag, stored in AGENT_TIMES.items():
        agents = agents.join(_agent_measures(tag, adjacency[times.index(tag)], by_t[stored], ids, path.name))
    return record, agents


def _is_edge(column: str) -> bool:
    return column.startswith("w") and column[1:].isdigit()


def _agent_measures(tag: int, a, rows: pd.DataFrame, ids, name: str) -> pd.DataFrame:
    """Each agent's measures at time `tag`: the snapshot `a` (network position) and the CSV `rows` (beliefs, belief network).

    `x{tag}` focal belief, `strength`, `homophily` (own-camp share of the tie weight; camps are the focal signs of
    `x{tag}`), `isolated`, `frustration` (share of belief-network edges against the sign of their beliefs'
    product), `frustration_w` (the same by weight) and `Hpers`. At t = 150 the beliefs and edges are the window mean
    of t = 141-150, the only ones the ensemble CSV stores there.
    """
    if not (rows.id.to_numpy() == ids).all():
        raise ValueError(f"{name}: the agents of the t = 95.5 and t = {tag} rows differ")
    x = rows.x_focal.to_numpy(float)
    beliefs = rows[[c for c in rows.columns if c.isdigit()]].to_numpy(float)
    edges = rows[[c for c in rows.columns if _is_edge(c)]].to_numpy(float)
    return pd.DataFrame({
        f"x{tag}": x, f"strength{tag}": strength(a), f"homophily{tag}": local_homophily(a, x),
        f"isolated{tag}": isolated(a), f"frustration{tag}": belief_frustration(edges, beliefs),
        f"frustration_w{tag}": belief_frustration(edges, beliefs, weighted=True), f"Hpers{tag}": rows.Hpers.to_numpy(float)})


def _partners(adaptive_index):
    """The rows of `adaptive_index` that can lend a static run its network (adaptive, `.npz` present), as few columns as needed."""
    if adaptive_index is None or "phi" not in adaptive_index.columns:
        return None
    adaptive = adaptive_index[_is_adaptive(adaptive_index)]
    return adaptive[[c for c in ADAPTIVE_COLUMNS if c in adaptive.columns]].reset_index(drop=True)


def _fingerprint(rows: list[dict], hsoc: str) -> str:
    """A hash of the extract's inputs: each run's file (and snapshot file) name, size and mtime, the way it's read and the
    measure settings the cached columns depend on (`MEASURE_SETTINGS`, read when called, so an edited constant
    invalidates the cache; `MINORITY_HOMOPHILY` isn't cached here)."""
    settings = "|".join(f"{name}={getattr(_measures, name)}" for name in MEASURE_SETTINGS)
    digest = hashlib.sha1(f"{CACHE_VERSION}|{hsoc}|{settings}".encode())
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


def extract(sim_dir, *, cache_dir=None, index=None, adaptive_index=None, hsoc="sum", n_jobs=1) -> Extract:
    """The per-run and per-agent frames of every ensemble run in `sim_dir`; cached in `cache_dir` when given.

    One row of the run frame per indexed ensemble CSV: the index's parameter columns, `file`, the `variant` label
    (`variant_label`), belief statistics at t = 0 / 100 / 200 (`pos_`, `neg_`, `extreme_`, `consensus_`, `var_`,
    `n_nbs_`, `Hsoc_`, `Hpers_` + the time), network statistics of the snapshots at t = 0 / 1 / 100 / 200
    (`density_`, `strength_`, `maxw_`, `cross_share_`, `isolated_`, `assort_`, `components_`; a static run's are its
    real network's, the same at every time), `density_150`, `maxw_all` (the largest weight in any snapshot), `budget_dev_100`,
    the response counts, `misaligned` and `unsettled_agents`. The agent frame has the misaligned agents (`resp` is
    their response type) with the t = 100 state: belief, strength, the social `field100` (ρ Σ A x) and the opposite-sign
    weight share. A static run's network is borrowed from the t = 0 snapshot of the matching
    run in `adaptive_index` (an `index_folder` frame; the adaptive folder), else rebuilt from the seed
    (`static_adjacency`); its degrees must equal its `n_nbs` or `NetworkMismatch` is raised. `hsoc` (`"sum"` or
    `"mean"`) names the form of the `Hsoc` column and no longer changes anything. Adaptive runs without their `.npz` are left out with a warning. `n_jobs` > 1 reads
    the CSVs in parallel (joblib).

    The cache is one file per folder, valid while the names, sizes and mtimes of all the files, `hsoc` and the measure
    settings (`MEASURE_SETTINGS`) are the same;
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
    partners = _partners(adaptive_index)
    if n_jobs == 1:
        results = [_pkg._extract_run(row, hsoc, partners) for row in rows]
    else:
        results = Parallel(n_jobs=n_jobs, batch_size=16)(delayed(_pkg._extract_run)(row, hsoc, partners) for row in rows)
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
    parts = [_pkg.extract(folder, cache_dir=cache_dir, index=folder_index, adaptive_index=index, hsoc=hsoc, n_jobs=n_jobs)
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
    agents = agents.assign(cell=agents.file.map(runs.drop_duplicates("file").set_index("file").cell)).reset_index(drop=True)
    _add_tertiles(agents)
    return Extract(runs.reset_index(drop=True), agents)


def _add_tertiles(agents: pd.DataFrame) -> None:
    """`frustration_tertile100` and `Hpers_tertile100` (`low` / `mid` / `high`, `None` where missing), the thirds of
    the t = 100 values within each (variant, cell), over all pressures and seeds of the group."""
    for column in ("frustration", "Hpers"):
        labels = pd.Series(None, index=agents.index, dtype=object)
        for _, group in agents.groupby(["variant", "cell"]):
            labels.loc[group.index] = tertiles(group[f"{column}100"])
        agents[f"{column}_tertile100"] = labels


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

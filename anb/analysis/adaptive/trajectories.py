"""Trajectories: the measures of a detailed run at every step, cached per run.

A detailed run (`detail=True`) stores every step t = 0…T: its CSV has the beliefs and the belief-network edges of
every agent, its `.npz` the adjacency (an adaptive run), and a static run's network is `static_network.static_adjacency`
(constant). `run_trajectory` turns one run into

- a **run frame**, one row per step: the cheap measures (`step_measures`, every step, vectorised over the steps) and the
  expensive ones (`sorting_measures`: Leiden modularity, NMI, the shuffle-null similarities) at the planned steps
  only (`expensive_steps`: every 5th step plus every step of the three windows), NaN elsewhere;
- an **agent frame**, one row per (step, agent): belief, `Hpers`, local homophily, strength, frustration.

`adaptive_trajectories` does this for the detailed runs of a folder in a base's setup and cell. The cache is one pickle
per run in `cache_dir/trajectories/` (never in the simulation folder), valid while the names, sizes and mtimes of the run's
files and the measure settings are the same, as the extract's.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ..index import index_folder
from ..select import PAPER, Baseline
from .extract import _base_cell, _in_setup, _is_edge, _not_applicable, _partners
from .labels import STATIC, variant_label
from .measures import (LEIDEN_RUNS, MINORITY_HOMOPHILY, NULL_SHUFFLES, SORTING_SEED, belief_frustration,
                       sorting_measures)
from .static_network import find_partner, static_adjacency

TRAJECTORY_VERSION = 1  # bump when what a trajectory holds changes: old caches are then read again
EVERY = 5  # the expensive measures every this many steps ...
WINDOWS = ((91, 100), (141, 150), (191, 200))  # ... and at every step of these (inclusive): the paper's windows
CHEAP_MEASURES = ("cross_share", "assort", "homophily_mean", "homophily_median", "minority_share", "strength_mean",
                  "Hpers_mean", "frustration_mean", "frustration_w_mean", "focal_polarization")
EXPENSIVE_MEASURES = ("modularity", "nmi", "content_sim", "structure_sim", "assort_excess", "assort_null_sd",
                      "content_excess", "content_null_sd", "structure_excess", "structure_null_sd")
AGENT_MEASURES = ("homophily", "strength", "frustration")


@dataclass(frozen=True)
class TrajectorySettings:
    """What the measures of a trajectory depend on (and so the cache): the expensive steps and the sorting settings."""

    every: int = EVERY
    windows: tuple = WINDOWS
    n_shuffles: int = NULL_SHUFFLES
    n_leiden: int = LEIDEN_RUNS
    seed: int = SORTING_SEED


class Trajectory(NamedTuple):
    """One run's frames: `run` (a row per step `t`) and `agents` (a row per step and agent `id`)."""

    run: pd.DataFrame
    agents: pd.DataFrame


class Trajectories(NamedTuple):
    """The `Trajectory` frames of several runs, stacked, with `file`, `variant`, `s` and `seed` identifying the run."""

    runs: pd.DataFrame
    agents: pd.DataFrame


def expensive_steps(times, every: int = EVERY, windows=WINDOWS) -> list[int]:
    """The steps of `times` that get the expensive measures: multiples of `every`, and every step inside a window
    (`windows`: inclusive `(first, last)` pairs). Sorted."""
    return sorted(int(t) for t in times if t % every == 0 or any(first <= t <= last for first, last in windows))


def _nanmean(values, axis=1):
    """The mean over the finite entries along `axis`; NaN (no warning) where there is none."""
    values = np.asarray(values, float)
    finite = np.isfinite(values)
    count = finite.sum(axis)
    return np.where(count > 0, np.where(finite, values, 0.0).sum(axis) / np.maximum(count, 1), np.nan)


def _nanmedian(values):
    return np.array([np.median(row[np.isfinite(row)]) if np.isfinite(row).any() else np.nan for row in values])


def step_measures(adjacency, x, beliefs, edges, hpers) -> tuple[pd.DataFrame, dict]:
    """The cheap measures of every step at once.

    The arrays have a leading step axis: `adjacency` `(T, N, N)`, focal beliefs `x` `(T, N)`, `beliefs` `(T, N, M)`,
    belief-network `edges` `(T, N, M(M-1)/2)` and `hpers` `(T, N)`. Returns `(frame, agents)`: a frame of
    `CHEAP_MEASURES` with a row per step and a dict of the per-agent arrays `homophily`, `strength` and `frustration`
    (each `(T, N)`). The numbers are those of `weighted_assortativity`, `local_homophily`, `strength` and
    `belief_frustration` per step (the camps are the signs of the focal beliefs); a step without tie weight has NaN
    `cross_share`, `assort` and homophily summaries, a network of one camp NaN `assort`, never an error.
    `minority_share` is the share of the agents with a homophily whose homophily is below 0.5.
    """
    a, x = np.asarray(adjacency, float), np.asarray(x, float)
    beliefs, edges, hpers = np.asarray(beliefs, float), np.asarray(edges, float), np.asarray(hpers, float)
    steps, n = x.shape
    camp = np.sign(x)
    s = a.sum(2)
    total = a.sum((1, 2))
    has_ties = total > 0
    safe_total = np.where(has_ties, total, 1.0)
    same = (camp[:, :, None] == camp[:, None, :]) & (camp[:, None, :] != 0)
    opposite = (camp[:, :, None] * camp[:, None, :]) < 0
    cross = np.where(has_ties, (a * opposite).sum((1, 2)) / safe_total, np.nan)
    mean = (s * x).sum(1) / safe_total
    centred = x - mean[:, None]
    covariance = ((a @ centred[:, :, None])[:, :, 0] * centred).sum(1) / safe_total
    variance = (s * centred ** 2).sum(1) / safe_total
    assort = np.where(has_ties & (variance > 1e-15), covariance / np.where(variance > 1e-15, variance, 1.0), np.nan)
    ok = (s > 0) & (camp != 0)
    homophily = np.where(ok, (a * same).sum(2) / np.where(ok, s, 1.0), np.nan)
    m = beliefs.shape[2]
    frustration = belief_frustration(edges.reshape(steps * n, -1), beliefs.reshape(steps * n, m)).reshape(steps, n)
    weighted = belief_frustration(edges.reshape(steps * n, -1), beliefs.reshape(steps * n, m),
                                  weighted=True).reshape(steps, n)
    finite = np.isfinite(homophily)
    n_finite = finite.sum(1)
    minority = np.where(n_finite > 0, (finite & (homophily < MINORITY_HOMOPHILY)).sum(1) / np.maximum(n_finite, 1),
                        np.nan)
    frame = pd.DataFrame({
        "cross_share": cross, "assort": assort, "homophily_mean": _nanmean(homophily), "homophily_median": _nanmedian(homophily),
        "minority_share": minority, "strength_mean": s.mean(1), "Hpers_mean": _nanmean(hpers),
        "frustration_mean": _nanmean(frustration), "frustration_w_mean": _nanmean(weighted),
        "focal_polarization": x.std(1)})
    return frame, {"homophily": homophily, "strength": s, "frustration": frustration}


def _read(row, adaptive_index):
    """A detailed run's arrays: `(times, x, beliefs, edges, hpers, adjacency)`, all with the step axis first, agents by id."""
    path = Path(row["path"])
    frame = pd.read_csv(path, usecols=lambda c: c in ("t", "id", "x_focal", "Hpers", "n_nbs") or c.isdigit() or _is_edge(c))
    frame = frame.sort_values(["t", "id"], kind="stable")
    times = np.sort(frame.t.unique())
    counts = frame.groupby("t").size()
    if counts.nunique() != 1:
        raise ValueError(f"{path.name}: the steps have different numbers of agents")
    n = int(counts.iloc[0])
    beliefs = frame[[c for c in frame.columns if c.isdigit()]].to_numpy(float).reshape(len(times), n, -1)
    edges = frame[[c for c in frame.columns if _is_edge(c)]].to_numpy(float).reshape(len(times), n, -1)
    x, hpers = (frame[c].to_numpy(float).reshape(len(times), n) for c in ("x_focal", "Hpers"))
    ids = frame.id.to_numpy().reshape(len(times), n)
    if not (ids == ids[0]).all():
        raise ValueError(f"{path.name}: the agents differ between steps")
    if variant_label(row) == STATIC:
        t0 = frame[frame.t == times[0]]
        network = static_adjacency(row, adaptive_index, n_nbs=t0.n_nbs.to_numpy(float))
        adjacency = np.broadcast_to(network, (len(times), n, n))
    else:
        npz = path.with_suffix(".npz")
        if not npz.exists():
            raise FileNotFoundError(f"{path.name} has no .npz of adjacency snapshots")
        with np.load(npz) as z:
            stored, snapshots = [int(t) for t in z["times"]], z["adjacency"]
        missing = [int(t) for t in times if int(t) not in stored]
        if missing:
            raise ValueError(f"{path.name}: the .npz has no adjacency at t = {missing[0]} (a detailed run stores every step)")
        adjacency = snapshots[[stored.index(int(t)) for t in times]]
    return times, x, beliefs, edges, hpers, ids[0], adjacency


def _compute(row, adaptive_index, settings: TrajectorySettings) -> Trajectory:
    times, x, beliefs, edges, hpers, ids, adjacency = _read(row, adaptive_index)
    cheap, per_agent = step_measures(adjacency, x, beliefs, edges, hpers)
    run = pd.concat([pd.DataFrame({"t": times.astype(int)}), cheap], axis=1)
    for name in EXPENSIVE_MEASURES:
        run[name] = np.nan
    planned = set(expensive_steps(times, settings.every, settings.windows))
    for k, t in enumerate(times):
        if int(t) in planned:
            values = sorting_measures(adjacency[k], x[k], beliefs[k], edges[k], n_shuffles=settings.n_shuffles,
                                      n_leiden=settings.n_leiden, seed=settings.seed)
            for name in EXPENSIVE_MEASURES:
                run.loc[k, name] = values[name]
    steps, n = x.shape
    agents = pd.DataFrame({"t": np.repeat(times.astype(int), n), "id": np.tile(ids, steps), "x": x.ravel(),
                           "Hpers": hpers.ravel(), **{name: per_agent[name].ravel() for name in AGENT_MEASURES}})
    return Trajectory(run, agents)


def _fingerprint(row, adaptive_index, settings: TrajectorySettings) -> str:
    """A hash of a trajectory's inputs: the run's CSV and snapshot file (a static run's: the partner's) by name, size
    and mtime, and the measure settings."""
    path = Path(row["path"])
    files = [path, path.with_suffix(".npz")] if variant_label(row) != STATIC else [path, find_partner(row, adaptive_index)]
    digest = hashlib.sha1(f"{TRAJECTORY_VERSION}|{settings!r}".encode())
    for file in files:
        if file is not None and Path(file).exists():
            stat = Path(file).stat()
            digest.update(f"|{Path(file).name}|{stat.st_size}|{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def _cache_file(row, cache_dir) -> Path:
    path = Path(row["path"])
    return Path(cache_dir) / "trajectories" / f"{path.stem}_{hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:10]}.pkl"


def run_trajectory(row, adaptive_index=None, *, settings: TrajectorySettings = TrajectorySettings(),
                   cache_dir=None) -> Trajectory:
    """The `Trajectory` of the detailed run `row` (an `index_folder` row; `phi = 0` is a static run).

    `adaptive_index` (an `index_folder` frame) lends a static run its network (`static_adjacency`). With `cache_dir`
    the result is stored in `cache_dir/trajectories/` and read back while the run's files and the `settings` are the
    same (names, sizes, mtimes); an unreadable cache is a missing one.
    """
    cache = None if cache_dir is None else _cache_file(row, cache_dir)
    fingerprint = _fingerprint(row, adaptive_index, settings) if cache is not None else None
    if cache is not None and cache.exists():
        try:
            stored = pd.read_pickle(cache)
            if stored["fingerprint"] == fingerprint:
                return Trajectory(stored["run"], stored["agents"])
        except Exception:
            pass
    result = _compute(row, adaptive_index, settings)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(dict(fingerprint=fingerprint, run=result.run, agents=result.agents), cache)
    return result


def _detailed_rows(sim_dir, index, baseline, baseline_index, base: Baseline, s=None) -> pd.DataFrame:
    """The detailed runs of `sim_dir` and the baseline folder in the base's setup and BN cell (at pressure `s` if given)."""
    parts = []
    folders = [(sim_dir, index)]
    if baseline is not None and Path(baseline).resolve() != Path(sim_dir).resolve():
        folders.append((baseline, index_folder(baseline) if baseline_index is None else baseline_index))
    for _, folder_index in folders:
        detailed = folder_index[folder_index.detailed.to_numpy(bool)]
        detailed = detailed[_in_setup(detailed, base)] if len(detailed) else detailed
        parts.append(_base_cell(detailed, base) if len(detailed) else detailed)
    rows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if s is not None and len(rows):
        rows = rows[np.isclose(rows.s.to_numpy(float), float(s), rtol=0, atol=1e-9)]
    return rows


def adaptive_trajectories(sim_dir, *, baseline=None, base: Baseline = PAPER, cache_dir=None, index=None,
                          baseline_index=None, n_jobs=1, s=None, settings: TrajectorySettings = TrajectorySettings(),
                          item="adaptive trajectories") -> Trajectories | None:
    """The trajectories of the detailed runs in `sim_dir/detailed` (and the baseline folder's) in the base's setup and BN cell.

    One `run_trajectory` per run (cached in `cache_dir`), stacked: `runs` has a row per run and step, `agents` a row per run,
    step and agent, both with `file`, `variant` (`variant_label`), `s` and `seed`. `s` keeps one pressure. Static
    detailed runs take their network from the adaptive runs of `sim_dir`. `None`, with a `FigureNotApplicable`
    naming `item`, when there is no detailed run (at `s`). `n_jobs` > 1 computes the runs in parallel.
    """
    index = index_folder(sim_dir) if index is None else index
    rows = _detailed_rows(sim_dir, index, baseline, baseline_index, base, s)
    if len(rows) == 0:
        where = "" if s is None else f" at pressure s = {s:g}"
        _not_applicable(item, f"no detailed runs (sim_dir/detailed, every step) of the base setup{where} in {sim_dir}"
                        + ("" if baseline is None else f" or {baseline}"))
        return None
    partners = _partners(index)
    records = rows.to_dict("records")
    if n_jobs == 1:
        results = [run_trajectory(row, partners, settings=settings, cache_dir=cache_dir) for row in records]
    else:
        results = Parallel(n_jobs=n_jobs)(delayed(run_trajectory)(row, partners, settings=settings, cache_dir=cache_dir)
                                          for row in records)
    runs, agents = [], []
    for row, result in zip(records, results):
        ident = {"file": Path(row["path"]).name, "variant": variant_label(row), "s": row["s"], "seed": row["seed"]}
        runs.append(result.run.assign(**ident))
        agents.append(result.agents.assign(**ident))
    first = ["file", "variant", "s", "seed"]
    runs, agents = pd.concat(runs, ignore_index=True), pd.concat(agents, ignore_index=True)
    return Trajectories(runs[[*first, *[c for c in runs.columns if c not in first]]],
                        agents[[*first, *[c for c in agents.columns if c not in first]]])

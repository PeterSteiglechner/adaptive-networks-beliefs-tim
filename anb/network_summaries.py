"""Population summaries of the adaptive network's evolution, computed from a saved snapshot file.

These are post-processing functions, not metrics: nothing here runs during a simulation. A run saved by
`SimulationResult.save` leaves `<stem>.csv` and `<stem>.npz`; `load_snapshots` reads the latter and
`focal_beliefs` reads the focal belief of every agent at the snapshot times from the former. Each summary takes
the loaded `Snapshots` (plus the focal beliefs where it needs them) and returns one value per snapshot time.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


@dataclass(frozen=True)
class Snapshots:
    """A loaded `.npz`: `times` is `(n_times,)`, `adjacency` the stacked `(n_times, N, N)` weight matrices."""

    times: np.ndarray
    adjacency: np.ndarray


def load_snapshots(path) -> Snapshots:
    """Load the adjacency snapshots of a run from its `.npz`, or from the run's CSV path (same stem)."""
    path = Path(path).with_suffix(".npz")
    with np.load(path) as f:
        return Snapshots(f["times"], f["adjacency"])


def focal_beliefs(frame: pd.DataFrame, snapshots: Snapshots) -> np.ndarray:
    """Focal belief per agent at each snapshot time, `(n_times, N)`, from the run's CSV frame (`x_focal`).

    A detail run has a raw row per agent for every step. An ensemble CSV keeps raw rows only at the config's
    snapshot times (t = 0, 1, the step before the pressure, the end of each recovery), plus one mean row per window
    labelled with the window's midpoint. A raw row is trusted when no mean row can be mistaken for it: the labels
    are fractional (an even `window_len`: 95.5, 145.5, ...), so every integer time is raw if present. With integer
    labels (an odd `window_len`) the raw rows cannot be told from the means, and only t = 0 is read. Every other
    snapshot time is NaN, and a `UserWarning` says so.
    """
    steps = np.sort(frame.t.unique())
    detailed = len(steps) == int(steps[-1]) + 1 and bool((steps == np.arange(len(steps))).all())
    times = snapshots.times
    if detailed:
        usable = times
    else:
        fractional_labels = bool((steps != np.round(steps)).any())
        usable = times if fractional_labels else times[times == 0]
        missing = [t for t in times if t not in usable or t not in steps]
        if missing:
            warnings.warn(
                f"focal_beliefs: this CSV is not a detail run, so the instantaneous beliefs are only there at "
                f"the config's snapshot times; {len(missing)} of {len(times)} snapshot times are NaN. Run with "
                "detail=True to get assortativity at every step.",
                UserWarning,
                stacklevel=2,
            )
    rows = frame[frame.t.isin(usable)]
    wide = rows.pivot(index="t", columns="id", values="x_focal").sort_index(axis=1)
    n = snapshots.adjacency.shape[1]
    out = np.full((len(times), n), np.nan)
    for k, t in enumerate(times):
        if t in wide.index:
            out[k] = wide.loc[t].to_numpy()
    return out


def total_weight(snapshots: Snapshots) -> np.ndarray:
    """Sum of link weights over pairs, $\\sum_{i<k} A_{ik}$."""
    return snapshots.adjacency.sum(axis=(1, 2)) / 2


def density(snapshots: Snapshots) -> np.ndarray:
    """Fraction of the N(N-1)/2 possible pairs that carry a link (weight > 0)."""
    n = snapshots.adjacency.shape[1]
    return (snapshots.adjacency > 0).sum(axis=(1, 2)) / (n * (n - 1))


def components(snapshots: Snapshots) -> np.ndarray:
    """Number of connected components (links are weight > 0). Isolated agents count as components of their own."""
    return np.array([connected_components(csr_matrix(a > 0), directed=False)[0] for a in snapshots.adjacency])


def assortativity(snapshots: Snapshots, focal: np.ndarray) -> np.ndarray:
    """Weighted correlation of the focal belief across links (Newman's r; > 0 means like links to like).

    NaN where there are no links or the focal belief has no variance across link ends.
    """
    out = np.full(len(snapshots.adjacency), np.nan)
    for k, (a, x) in enumerate(zip(snapshots.adjacency, np.asarray(focal, dtype=float))):
        total = a.sum()
        if total <= 0:
            continue
        mean = (a.sum(axis=1) @ x) / total
        dx = x - mean
        var = (a.sum(axis=1) @ dx**2) / total
        if var > 0:
            out[k] = (dx @ a @ dx) / total / var
    return out


def modularity(snapshots: Snapshots, seed: int = 0) -> np.ndarray:
    """Weighted modularity of the Louvain partition (deterministic given `seed`). NaN where there are no links."""
    out = np.full(len(snapshots.adjacency), np.nan)
    for k, a in enumerate(snapshots.adjacency):
        if a.sum() <= 0:
            continue
        g = nx.from_numpy_array(a)
        parts = nx.community.louvain_communities(g, weight="weight", seed=seed)
        out[k] = nx.community.modularity(g, parts, weight="weight")
    return out


def budget_deviation(snapshots: Snapshots, s0: np.ndarray | None = None) -> np.ndarray:
    """max_i |s_i - s0_i| / s0_i over agents with a budget (s0_i > 0).

    `s0` is each agent's initial strength; by default the row sums of the first snapshot (recorded at t = 0,
    before any rewiring). Returns 0 if no agent has a budget.
    """
    s = snapshots.adjacency.sum(axis=2)
    s0 = s[0] if s0 is None else np.asarray(s0, dtype=float)
    live = s0 > 0
    if not live.any():
        return np.zeros(len(s))
    return (np.abs(s[:, live] - s0[live]) / s0[live]).max(axis=1)


def summarise(
    snapshots: Snapshots, focal: np.ndarray | None = None, s0: np.ndarray | None = None, seed: int = 0
) -> pd.DataFrame:
    """All summaries as a frame with one row per snapshot time (`assortativity` only if `focal` is given).

    `seed` is the Louvain seed passed to `modularity`."""
    cols = {
        "t": snapshots.times,
        "components": components(snapshots),
        "density": density(snapshots),
        "total_weight": total_weight(snapshots),
        "modularity": modularity(snapshots, seed=seed),
        "budget_deviation": budget_deviation(snapshots, s0),
    }
    if focal is not None:
        cols["assortativity"] = assortativity(snapshots, focal)
    return pd.DataFrame(cols)

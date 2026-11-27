"""The social network of a static run: borrowed from an adaptive run of the same seed, or rebuilt from the seed.

A static run (`phi = 0`, an `ErdosRenyiNetwork`) writes no snapshots, only the degrees (`n_nbs`). Its adjacency is still
known: `ModelSpec.build` draws the agent state and then the Erdős–Rényi graph from one `default_rng(seed)`, and
`AdaptiveNetwork.build` draws that same graph, so an adaptive run of the same seed, N, link probability and agent
parameters starts from exactly the static run's network, and its t = 0 snapshot is the static run's adjacency.
`static_adjacency` takes that snapshot (borrowing) or, without such a run, builds the graph from the seed with the
package's own builders (fallback). Either way the degrees are checked against the static CSV's `n_nbs` at t = 0 and a
mismatch raises `NetworkMismatch`.

A static network never changes, so the adjacency holds at every time point of the run.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from anb.agents import ANBAgent
from anb.io import LEGACY_LEARNING_UNTIL
from anb.model import ModelSpec
from anb.networks import ErdosRenyiNetwork

# What fixes an adaptive run's t = 0 network: the draws depend on the seed, N, M (the belief draw comes first) and the
# link probability; the agent parameters are matched too, so the partner really is the same simulation setup.
MATCH_FIELDS = ("seed", "N", "link_prob", "init_w", "eps", "mu", "beta", "M", "tau", "fixedBNat100")


ADAPTIVE_COLUMNS = (*MATCH_FIELDS, "phi", "detailed", "path")  # what `find_partner` reads of the index


class NetworkMismatch(ValueError):
    """The degrees of a static run's adjacency differ from the run's `n_nbs` at t = 0."""


def find_partner(row, adaptive_index: pd.DataFrame | None) -> Path | None:
    """The `.npz` of an adaptive run matching the static run `row` (`MATCH_FIELDS`), or `None`.

    `adaptive_index` is an `index_folder` frame; rows with `phi > 0` and an existing `.npz` are candidates, ensemble
    runs before detailed ones, then by path. The pressure is free: the t = 0 network doesn't depend on it.
    """
    if adaptive_index is None or "phi" not in adaptive_index.columns or len(adaptive_index) == 0:
        return None
    mask = adaptive_index.phi.fillna(0).to_numpy(float) > 0
    for name in MATCH_FIELDS:
        column = adaptive_index[name].to_numpy()
        if name == "fixedBNat100":
            mask &= column.astype(bool) == bool(row[name])
        elif name in ("seed", "N", "M", "tau"):
            mask &= column.astype(int) == int(row[name])
        else:
            mask &= np.isclose(column.astype(float), float(row[name]), rtol=0, atol=1e-9)
    candidates = adaptive_index[mask].sort_values(["detailed", "path"])
    for path in candidates.path:
        npz = Path(path).with_suffix(".npz")
        if npz.exists():
            return npz
    return None


def rebuild_adjacency(row) -> np.ndarray:
    """The static run's adjacency rebuilt from its seed: `default_rng(seed)`, the agent state, then the ER graph."""
    agent = ANBAgent(beta=float(row["beta"]), eps=float(row["eps"]), mu=float(row["mu"]), init_w=float(row["init_w"]),
                     learning_until=LEGACY_LEARNING_UNTIL if bool(row["fixedBNat100"]) else None,
                     tau=int(row["tau"]), n_beliefs=int(row["M"]))
    spec = ModelSpec(agent, ErdosRenyiNetwork, {"link_prob": float(row["link_prob"])}, n_agents=int(row["N"]))
    return spec.build(np.random.default_rng(int(row["seed"]))).network.adjacency


def _initial_degrees(path) -> np.ndarray:
    frame = pd.read_csv(path, usecols=["t", "id", "n_nbs"])
    return frame[frame.t == 0].sort_values("id").n_nbs.to_numpy(float)


def check_degrees(adjacency: np.ndarray, n_nbs, name: str) -> None:
    """Raise `NetworkMismatch` unless the row sums of `adjacency` equal `n_nbs` (the agents' t = 0 degrees, by id)."""
    degrees = (np.asarray(adjacency) > 0).sum(1)
    n_nbs = np.asarray(n_nbs, float)
    if degrees.shape != n_nbs.shape:
        detail = f"{degrees.shape[0]} agents against {n_nbs.shape[0]}"
    elif not np.array_equal(degrees, n_nbs):
        detail = f"{int((degrees != n_nbs).sum())} of {len(n_nbs)} agents differ"
    else:
        return
    raise NetworkMismatch(f"{name}: the adjacency's degrees differ from the run's n_nbs at t = 0 ({detail}); the "
                          "adaptive run borrowed for it, or the seed rebuild, is not this run's network")


def static_adjacency(row, adaptive_index: pd.DataFrame | None = None, *, n_nbs=None) -> np.ndarray:
    """The `(N, N)` adjacency of the static run `row` (an `index_folder` row), the same at every time point.

    Borrowed from the t = 0 snapshot of the matching adaptive run in `adaptive_index` (`find_partner`), else rebuilt
    from the seed. The degrees are checked against `n_nbs` at t = 0, read from the run's CSV unless `n_nbs` (by id) is
    given; `NetworkMismatch` names the run when they differ.
    """
    path = Path(row["path"])
    partner = find_partner(row, adaptive_index)
    if partner is None:
        adjacency = rebuild_adjacency(row)
    else:
        with np.load(partner) as z:
            adjacency = z["adjacency"][list(z["times"]).index(0)]
    check_degrees(adjacency, _initial_degrees(path) if n_nbs is None else n_nbs, path.name)
    return adjacency

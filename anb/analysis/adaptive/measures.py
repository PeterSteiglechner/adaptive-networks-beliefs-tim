"""The numbers of a run: belief and network statistics of a state, the shares and flags of a run frame.

Per-agent measures (`local_homophily`, `strength`, `isolated`, `belief_frustration`, `tertiles`) are pure functions of
arrays; degenerate input (an empty network, an isolated agent, an agent without usable belief-network edges) gives NaN
instead of an error.
"""

import random

import igraph
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

CONSENSUS = 0.95  # focal majority share at t = 100 from which a run counts as in consensus
UNSETTLED = 1  # agents whose focal sign changes in the before window for a run to count as unsettled
RESPONSES = ("compliant", "resilient", "resistant")
MISALIGNED = ("compliant", "resilient", "resistant", "latecompliant")
STATE_LABELS = {
    "cross_share_100": "cross-camp weight share", "strength_100": "mean strength", "density_100": "density",
    "components_100": "components", "assort_100": "belief assortativity", "extreme_100": "extreme share",
    "consensus_100": "consensus", "Hsoc_100": r"$H_{\mathrm{soc}}$", "maxw_all": "maximum weight",
}


def _belief_stats(x, tag):
    return {f"pos_{tag}": np.mean(x > 0), f"neg_{tag}": np.mean(x < 0), f"extreme_{tag}": np.mean(np.abs(x) >= 0.9),
            f"consensus_{tag}": max(np.mean(x > 0), np.mean(x < 0)), f"var_{tag}": np.var(x)}


def weighted_assortativity(a, x) -> float:
    """Newman's weighted assortativity of the values `x` across the ties `a`; NaN without tie weight or without variance."""
    a, x = np.asarray(a, float), np.asarray(x, float)
    total = a.sum()
    if not total > 0:
        return np.nan
    s = a.sum(1)
    mean = (s @ x) / total
    covariance = (a * np.outer(x - mean, x - mean)).sum() / total
    variance = (s * (x - mean) ** 2).sum() / total
    return float(covariance / variance) if variance > 1e-15 else np.nan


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
    out[f"assort_{tag}"] = weighted_assortativity(a, x)
    out[f"components_{tag}"] = connected_components(a > 0, directed=False)[0]
    return out


FRUSTRATION_MIN_WEIGHT = 0.05  # belief-network edges weaker than this are left out of the frustration
MINORITY_HOMOPHILY = 0.5  # an agent with less than this share of its tie weight in its own camp at t = 100 is a minority


def strength(a) -> np.ndarray:
    """Each agent's strength: the sum of its tie weights (row sums of the adjacency `a`)."""
    return np.asarray(a, float).sum(1)


def isolated(a) -> np.ndarray:
    """Whether each agent has no tie weight at all (no ties, or only zero weights)."""
    return strength(a) <= 0


def local_homophily(a, x) -> np.ndarray:
    """Each agent's own-camp share of its tie weight: the weight to neighbours of the same focal sign over its strength.

    The camps are the signs of the focal beliefs `x`. A neighbour with belief 0 has no camp, so its tie counts in the
    strength but is nobody's own camp. NaN for an agent without tie weight and for an agent whose own belief is 0. In a
    single camp every agent with ties has 1.
    """
    a, camp = np.asarray(a, float), np.sign(np.asarray(x, float))
    own = a * ((camp[:, None] == camp[None, :]) & (camp[None, :] != 0))
    total = a.sum(1)
    ok = (total > 0) & (camp != 0)
    return np.where(ok, own.sum(1) / np.where(ok, total, 1), np.nan)


def minority_agents(homophily, threshold: float = MINORITY_HOMOPHILY) -> np.ndarray:
    """Whether each agent is a minority: its local homophily is below `threshold` (default 0.5, less than half of its tie
    weight in its own camp). NaN (an isolated agent, or one without a camp) is nobody's minority."""
    return np.asarray(homophily, float) < threshold


def converted(before, after) -> np.ndarray:
    """Whether each agent's focal sign flipped from `before` to `after`. A belief of exactly 0 has no camp, so an agent
    that is 0 at either time has not converted."""
    return np.sign(np.asarray(before, float)) * np.sign(np.asarray(after, float)) < 0


def strength_change(before, after) -> np.ndarray:
    """Each agent's strength change relative to its strength `before`: (after − before) / before; NaN where `before` is 0."""
    before, after = np.asarray(before, float), np.asarray(after, float)
    ok = before > 0
    return np.where(ok, (after - before) / np.where(ok, before, 1), np.nan)


def belief_frustration(omega, x, *, weighted: bool = False, threshold: float = FRUSTRATION_MIN_WEIGHT):
    """The frustration of belief networks: how many edges disagree in sign with the product of their two beliefs.

    `omega` holds the M(M-1)/2 edge weights in the order `w01, w02, …, w(M-2)(M-1)` (the CSV's), `x` the M beliefs;
    both 1-D (one agent, a float back) or 2-D with a row per agent (an array back). An edge is frustrated when
    sign(ω_mn) · sign(x_m x_n) < 0. Only edges with |ω| ≥ `threshold` between two non-zero beliefs count. The result
    is the share of those edges (`weighted=False`) or the frustrated |ω| over the total |ω| of those edges; NaN
    when an agent has no such edge.
    """
    omega, x = np.asarray(omega, float), np.asarray(x, float)
    single = omega.ndim == 1
    omega, x = np.atleast_2d(omega), np.atleast_2d(x)
    m = x.shape[1]
    if omega.shape[1] != m * (m - 1) // 2 or omega.shape[0] != x.shape[0]:
        raise ValueError(f"{omega.shape[1]} edges per agent do not fit {m} beliefs (expected {m * (m - 1) // 2})")
    i, j = np.triu_indices(m, 1)
    product = np.sign(x[:, i]) * np.sign(x[:, j])
    usable = (np.abs(omega) >= threshold) & (product != 0)
    frustrated = usable & (np.sign(omega) * product < 0)
    weight = np.abs(omega) if weighted else np.ones_like(omega)
    total = (weight * usable).sum(1)
    value = np.where(total > 0, (weight * frustrated).sum(1) / np.where(total > 0, total, 1), np.nan)
    return float(value[0]) if single else value


def tertiles(values) -> np.ndarray:
    """`"low"`, `"mid"` or `"high"` for each value by its place among the others (the lowest, middle or highest third).

    The place is the mean rank (ties share it), so equal values always get one label and a constant is all `"mid"`.
    Missing values stay `None`. The caller applies it within each group it wants the thirds of.
    """
    values = np.asarray(values, float)
    out = np.full(len(values), None, dtype=object)
    ok = ~np.isnan(values)
    if ok.any():
        place = (pd.Series(values[ok]).rank(method="average").to_numpy() - 0.5) / ok.sum()
        out[ok] = np.where(place < 1 / 3, "low", np.where(place < 2 / 3, "mid", "high"))
    return out


def _snapshot(adjacency, times, t):
    return adjacency[times.index(t)] if t in times else None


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


# Run-level sorting: communities, tie similarity, the shuffle null

SORTING_SEED = 0  # the seed of the Leiden runs and of the shuffles (the run's time is added for the shuffles)
LEIDEN_RUNS = 10  # Leiden is run this often per network; the best modularity is kept
NULL_SHUFFLES = 20


def leiden_communities(a, *, n_runs: int = LEIDEN_RUNS, seed: int = SORTING_SEED):
    """`(modularity, membership)` of the best of `n_runs` Leiden runs (igraph, modularity objective) on the weighted network `a`.

    The modularity is Newman's weighted one of the returned partition. The runs share one generator seeded with `seed`
    (igraph draws from its own; afterwards it is reset to igraph's default, the `random` module, not to a generator the caller had set), so the result is reproducible for one igraph
    version; Leiden is not deterministic across versions. `(NaN, one community)` for a network without tie weight.
    """
    a = np.asarray(a, float)
    n = len(a)
    if n == 0 or not (a > 0).any():
        return np.nan, np.zeros(n, dtype=int)
    graph = igraph.Graph.Weighted_Adjacency(np.where(a > 0, a, 0.0).tolist(), mode="max", attr="weight", loops=False)
    generator = random.Random(seed)
    igraph.set_random_number_generator(generator)
    try:
        best, best_q = None, -np.inf
        for _ in range(n_runs):
            membership = graph.community_leiden(objective_function="modularity", weights="weight", n_iterations=-1).membership
            q = graph.modularity(membership, weights="weight")
            if q > best_q + 1e-12:
                best, best_q = membership, q
    finally:
        igraph.set_random_number_generator(random)  # igraph's default: the `random` module
    return float(best_q), np.asarray(best, dtype=int)


def _entropy(labels) -> float:
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def nmi(u, v) -> float:
    """Normalised mutual information of two labelings, 2 I(u; v) / (H(u) + H(v)); NaN when either has a single label."""
    u, v = np.asarray(u), np.asarray(v)
    if len(u) == 0 or len(u) != len(v):
        return np.nan
    hu, hv = _entropy(u), _entropy(v)
    if hu <= 0 or hv <= 0:
        return np.nan
    _, ui = np.unique(u, return_inverse=True)
    _, vi = np.unique(v, return_inverse=True)
    joint = np.zeros((ui.max() + 1, vi.max() + 1))
    np.add.at(joint, (ui, vi), 1)
    joint /= joint.sum()
    pu, pv = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nonzero = joint > 0
    mutual = float((joint[nonzero] * np.log(joint[nonzero] / (pu @ pv)[nonzero])).sum())
    return float(np.clip(2 * mutual / (hu + hv), 0.0, 1.0))


def camp_nmi(membership, x, a=None) -> float:
    """NMI between the communities `membership` and the focal-sign camps of `x`.

    Agents without a camp (belief 0) and, when the adjacency `a` is given, agents without tie weight are left out.
    NaN when one camp or one community is left.
    """
    membership, camp = np.asarray(membership), np.sign(np.asarray(x, float))
    keep = camp != 0
    if a is not None:
        keep &= np.asarray(a, float).sum(1) > 0
    return nmi(membership[keep], camp[keep])


def _weighted_tie_mean(a, similarity) -> float:
    """The tie weights' average of the pairwise `similarity` matrix over the ties; NaN pairs are left out, NaN if none is left."""
    a = np.asarray(a, float)
    weight = np.where(np.triu(np.ones(a.shape, bool), 1) & (a > 0) & np.isfinite(similarity), a, 0.0)
    total = weight.sum()
    return float((weight * np.nan_to_num(similarity)).sum() / total) if total > 0 else np.nan


def _cosine_matrix(v) -> np.ndarray:
    norm = np.linalg.norm(v, axis=1)
    unit = v / np.where(norm > 0, norm, np.nan)[:, None]
    return unit @ unit.T


def _correlation_matrix(v) -> np.ndarray:
    centred = v - v.mean(1, keepdims=True)
    norm = np.linalg.norm(centred, axis=1)
    norm = np.where(norm > 1e-12, norm, np.nan)
    unit = centred / norm[:, None]
    return unit @ unit.T


def tie_similarity_content(a, beliefs) -> float:
    """The tie weights' average of the cosine of the two agents' belief vectors (`beliefs`: a row of M beliefs per agent).

    Ties with an all-zero belief vector at an end are left out; NaN without tie weight or without a usable tie.
    """
    return _weighted_tie_mean(a, _cosine_matrix(np.asarray(beliefs, float))) if len(a) else np.nan


def tie_similarity_structure(a, edges) -> float:
    """The tie weights' average of the Pearson correlation of the two agents' belief-network edge weights (`edges`: a row of
    the M(M-1)/2 weights per agent). Ties with an agent whose edge weights are all equal are left out; NaN without a usable tie."""
    edges = np.asarray(edges, float)
    return _weighted_tie_mean(a, _correlation_matrix(edges)) if len(a) and edges.shape[1] > 1 else np.nan


def _sorting_values(a, x, beliefs, edges):
    return (weighted_assortativity(a, x), tie_similarity_content(a, beliefs), tie_similarity_structure(a, edges))


NULL_MEASURES = ("assort", "content", "structure")


def shuffle_null(a, x, beliefs, edges, *, n_shuffles: int = NULL_SHUFFLES, seed: int = SORTING_SEED) -> dict:
    """Assortativity and the two tie similarities against the null of beliefs shuffled over the fixed network.

    The agents' focal beliefs `x`, belief vectors `beliefs` and belief-network edges `edges` are permuted together
    (a belief network goes with its beliefs) over the nodes of `a`, `n_shuffles` times, from `np.random.default_rng(seed)`.
    For each of `assort`, `content` (`tie_similarity_content`) and `structure` (`tie_similarity_structure`) the dict has
    `<name>_observed`, `<name>_null_mean`, `<name>_null_sd` (sample sd over the shuffles) and `<name>_excess`
    (observed minus the null mean). NaN where the measure is NaN for the observed network or for every shuffle.
    """
    x, beliefs, edges = (np.asarray(v, float) for v in (x, beliefs, edges))
    rng = np.random.default_rng(seed)
    observed = _sorting_values(a, x, beliefs, edges)
    null = np.full((n_shuffles, 3), np.nan)
    for k in range(n_shuffles):
        order = rng.permutation(len(x))
        null[k] = _sorting_values(a, x[order], beliefs[order], edges[order])
    out = {}
    for j, name in enumerate(NULL_MEASURES):
        finite = null[np.isfinite(null[:, j]), j]
        mean = float(finite.mean()) if len(finite) else np.nan
        sd = float(finite.std(ddof=1)) if len(finite) > 1 else np.nan
        out.update({f"{name}_observed": observed[j], f"{name}_null_mean": mean, f"{name}_null_sd": sd,
                    f"{name}_excess": observed[j] - mean})
    return out


def sorting_measures(a, x, beliefs, edges, *, n_shuffles: int = NULL_SHUFFLES, n_leiden: int = LEIDEN_RUNS,
                     seed: int = SORTING_SEED) -> dict:
    """The run-level sorting of one network state: `modularity`, `nmi`, `content_sim`, `structure_sim`, and for assortativity
    and both similarities `<name>_excess` and `<name>_null_sd` (`shuffle_null`; names `assort`, `content`, `structure`).
    """
    modularity, membership = leiden_communities(a, n_runs=n_leiden, seed=seed)
    null = shuffle_null(a, x, beliefs, edges, n_shuffles=n_shuffles, seed=seed)
    out = {"modularity": modularity, "nmi": camp_nmi(membership, x, a),
           "content_sim": null["content_observed"], "structure_sim": null["structure_observed"]}
    for name in NULL_MEASURES:
        out[f"{name}_excess"], out[f"{name}_null_sd"] = null[f"{name}_excess"], null[f"{name}_null_sd"]
    return out


def relative_change(a_before, a_after) -> float:
    """‖A_after − A_before‖ / ‖A_before‖ (Frobenius norms); NaN when the network before has no tie weight."""
    a_before, a_after = np.asarray(a_before, float), np.asarray(a_after, float)
    norm = np.linalg.norm(a_before)
    return float(np.linalg.norm(a_after - a_before) / norm) if norm > 0 else np.nan

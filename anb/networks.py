"""Social networks as `(N, N)` adjacency matrices (0/1 or weighted)."""

import warnings
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

if TYPE_CHECKING:
    from .agents import AgentState


class Network(ABC):
    """A social network. Subclasses implement `build`, and `update` if the network changes over time."""

    def __init__(self, adjacency: np.ndarray):
        self.adjacency = adjacency

    @property
    def n_agents(self) -> int:
        return self.adjacency.shape[0]

    def neighbours(self, i: int) -> np.ndarray:
        return np.flatnonzero(self.adjacency[i])

    def degree(self) -> np.ndarray:
        """Number of neighbours per agent (unweighted)."""
        return np.count_nonzero(self.adjacency, axis=1)

    def update(self, state: "AgentState", t: int, rng: np.random.Generator) -> None:
        """Per-step hook, called by `ANBModel.step` after the belief sweep with the run's RNG.

        The base implementation does nothing and draws no random numbers, so static networks behave as before.
        A network may change `self.adjacency` but never writes to `state`.
        """

    @classmethod
    @abstractmethod
    def build(cls, n_agents: int, rng: np.random.Generator, **kwargs) -> "Network": ...


class ErdosRenyiNetwork(Network):
    """G(N, p): each pair is linked independently with probability `link_prob`."""

    def __init__(self, adjacency, link_prob: float):
        super().__init__(adjacency)
        self.link_prob = link_prob

    @classmethod
    def build(cls, n_agents, rng, link_prob):
        upper = np.triu(rng.random((n_agents, n_agents)) <= link_prob, k=1)
        return cls((upper | upper.T).astype(float), link_prob)


class AdaptiveNetwork(Network):
    """Erdős–Rényi start, then links drift towards a similarity target of the focal-belief distance.

    Parameters and defaults follow `docu/adaptive-network.md` §3. `s0` is each agent's initial strength (its
    initial degree), the target of `budget="strength"`. With `phi = 0`, `update` returns at once and draws no
    random numbers, so a run is bit-identical to `ErdosRenyiNetwork` with the same seed.
    """

    DISCOVERY = ("sampled", "dense")
    BUDGET = ("none", "strength")

    def __init__(
        self,
        adjacency,
        link_prob: float,
        phi: float = 0.05,
        d: float = 0.5,
        sigma: float = 0.1,
        w_min: float = 0.1,
        discovery: str = "sampled",
        K: int = 2,
        q: float = 0.5,
        budget: str = "none",
        null: bool = False,
        rewire_until: int | None = None,
    ):
        adjacency = np.asarray(adjacency, dtype=float)  # the kernel writes in place; int/bool would truncate
        super().__init__(adjacency)
        if not 0 <= phi <= 1:
            raise ValueError(f"phi must be in [0, 1], got {phi}")
        if sigma < 0:
            raise ValueError(f"sigma must be >= 0, got {sigma}")
        if np.ndim(w_min) != 0 or not (np.isfinite(w_min) and 0 < w_min <= 1):
            raise ValueError(f"w_min must be a single finite number with 0 < w_min <= 1, got {w_min}")
        if discovery not in self.DISCOVERY:
            raise ValueError(f"discovery must be one of {self.DISCOVERY}, got {discovery!r}")
        if budget not in self.BUDGET:
            raise ValueError(f"budget must be one of {self.BUDGET}, got {budget!r}")
        if d < 0:
            raise ValueError(f"d must be >= 0, got {d}")
        if rewire_until is not None and (rewire_until < 0 or int(rewire_until) != rewire_until):
            raise ValueError(f"rewire_until must be None or an integer >= 0, got {rewire_until}")
        if K < 0 or int(K) != K:
            raise ValueError(f"K must be an integer >= 0, got {K}")
        if not 0 <= q <= 1:
            raise ValueError(f"q must be in [0, 1], got {q}")
        self.link_prob = link_prob
        self.phi, self.d, self.sigma, self.w_min = phi, d, sigma, w_min
        self.discovery, self.K, self.q = discovery, int(K), q
        self.budget, self.null = budget, bool(null)
        self.rewire_until = None if rewire_until is None else int(rewire_until)
        self.s0 = adjacency.sum(axis=1)
        self.structural = adjacency > 0  # the initial links; `w_min` protects exactly these

    @classmethod
    def build(cls, n_agents, rng, link_prob, **kwargs):
        # The same RNG draws as `ErdosRenyiNetwork.build`, which is what makes the static limit bit-identical.
        adjacency = ErdosRenyiNetwork.build(n_agents, rng, link_prob).adjacency
        return cls(adjacency, link_prob, **kwargs)

    def update(self, state, t, rng):
        if self.phi == 0 or (self.rewire_until is not None and t >= self.rewire_until):
            return
        _rewire(
            self.adjacency, state.focal_beliefs(), self.phi, self.d, self.sigma, self.w_min, self.null,
            self.discovery == "dense", self.K, self.q, self.structural, rng,
        )
        if self.budget == "strength":
            _sinkhorn_scale(self.adjacency, self.s0, self.adjacency > 0)


def _sinkhorn_scale(adjacency, target, mask, iterations=20, tol=1e-3):
    """Symmetric Sinkhorn scaling of the links in `mask`, in place: A <- D A D on those entries, D = diag(sqrt(r / s)),
    until their row sums `s` are near `target` `r`. Links outside `mask` are left as they are.

    Rows with `target <= 0` (no budget to hold; scaling them to 0 would keep them isolated for good) or without
    masked weight (`s = 0`) are skipped (factor 1). No weight cap, so A stays symmetric with a zero
    diagonal and weights may exceed 1. Stops early once every scalable row is within `tol` (relative). If the budget is
    still more than 1% off after `iterations` steps (unreachable on the current support), it emits a RuntimeWarning.
    """
    scalable = target > 0
    work = np.where(mask, adjacency, 0.0)
    for _ in range(iterations):
        s = work.sum(axis=1)
        active = scalable & (s > 0)
        if not active.any() or np.all(np.abs(s[active] - target[active]) <= tol * target[active]):
            break
        factor = np.ones_like(s)
        factor[active] = np.sqrt(target[active] / s[active])
        work *= np.outer(factor, factor)  # one product per entry, so A stays exactly symmetric
    else:
        s = work.sum(axis=1)
        active = scalable & (s > 0)
        worst = np.max(np.abs(s[active] - target[active]) / target[active]) if active.any() else 0.0
        if worst > 0.01:
            warnings.warn(
                f"budget not met after {iterations} scaling steps (worst row sum {worst:.1%} off its target); "
                "the current support cannot hold it (e.g. a dyad with different s0)",
                RuntimeWarning, stacklevel=2,
            )
    adjacency[mask] = work[mask]


@njit(cache=True)
def _draw_weighted(weights, rng):
    """Index drawn proportionally to `weights`, or -1 if they sum to 0."""
    total = weights.sum()
    if total <= 0.0:
        return -1
    u = rng.random() * total
    acc = 0.0
    last = -1
    for k in range(weights.shape[0]):
        if weights[k] > 0.0:
            acc += weights[k]
            last = k
            if u < acc:
                return k
    return last  # float rounding at the upper end


@njit(cache=True)
def _similarity(delta, d, sigma):
    """T(delta): 1 / (1 + exp((delta - d) / sigma)), the hard step for sigma = 0."""
    if sigma == 0.0:
        return 1.0 if delta < d else 0.0
    return 1.0 / (1.0 + np.exp(min((delta - d) / sigma, 700.0)))


@njit(cache=True)
def _drift(adjacency, i, k, seen, phi, d, sigma, w_min, structural):
    """Move the pair (i, k) symmetrically by fraction `phi` towards T(delta) of the `seen` beliefs.

    A `structural` pair (a link of the initial network) ends at `max(new, w_min)` and is never cut. Any other pair is
    cut if it ends below `w_min` and either decreased or has a target below `w_min` (such a link could only ever be
    a tiny permanent one).
    """
    sim = _similarity(abs(seen[i] - seen[k]), d, sigma)
    old = adjacency[i, k]
    new = old + phi * (sim - old)
    if structural[i, k]:
        new = max(new, w_min)
    elif new < w_min and (new < old or sim < w_min):
        new = 0.0
    adjacency[i, k] = new
    adjacency[k, i] = new


@njit(cache=True)
def _rewire(adjacency, focal, phi, d, sigma, w_min, null, dense, K, q, structural, rng):
    """The rewiring pass on plain arrays, in place on `adjacency`. Runs as plain Python without JIT.

    Agents take turns in a fresh random order and see the changes made earlier in the pass. Every pair is updated
    at most once, on the turn of whichever agent comes first. Under `null` the distances come from one random
    permutation of `focal` (drawn after the order). A pair drifts symmetrically by fraction `phi` towards
    T(delta) = 1 / (1 + exp((delta - d) / sigma)), the hard step for sigma = 0. The boolean matrix `structural`
    marks the initial links, which end at `max(new, w_min)` and are never cut. Any other link now below `w_min` is
    set to 0 if it decreased or if its target T is below `w_min`; only a link heading for T >= `w_min` may grow below
    `w_min`.

    `dense`: an agent considers every other agent. Otherwise its current neighbours plus `K` candidates, each a
    friend of a friend with probability `q` (a friend j ~ A[i, j], then k ~ A[j, k]) or else a uniform stranger.
    An agent with no neighbours falls back to a stranger. Self and already-updated pairs are skipped (a skipped
    candidate is not redrawn). Candidates are drawn from the network as it is at the start of the agent's turn.
    """
    n = adjacency.shape[0]
    order = rng.permutation(n)
    seen = focal[rng.permutation(n)] if null else focal
    done = np.zeros((n, n), dtype=np.bool_)
    cand = np.empty(K, dtype=np.int64)
    for i in order:
        if dense:
            for k in range(n):
                if k == i or done[i, k]:
                    continue
                done[i, k] = True
                done[k, i] = True
                _drift(adjacency, i, k, seen, phi, d, sigma, w_min, structural)
            continue
        for c in range(K):
            k = -1
            if rng.random() < q:
                j = _draw_weighted(adjacency[i], rng)
                if j >= 0:
                    k = _draw_weighted(adjacency[j], rng)
            if k < 0 and n > 1:  # stranger, or the fallback of an agent without neighbours
                k = rng.integers(0, n - 1)
                if k >= i:
                    k += 1
            cand[c] = k
        for k in range(n):  # current neighbours, snapshot before this turn's updates
            if adjacency[i, k] > 0.0 and k != i and not done[i, k]:
                done[i, k] = True
                done[k, i] = True
                _drift(adjacency, i, k, seen, phi, d, sigma, w_min, structural)
        for c in range(K):
            k = cand[c]
            if k < 0 or k == i or done[i, k]:
                continue
            done[i, k] = True
            done[k, i] = True
            _drift(adjacency, i, k, seen, phi, d, sigma, w_min, structural)

"""Social networks as `(N, N)` adjacency matrices (0/1 or weighted)."""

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
        w_min: float = 0.01,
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
        if w_min < 0:
            raise ValueError(f"w_min must be >= 0, got {w_min}")
        if discovery not in self.DISCOVERY:
            raise ValueError(f"discovery must be one of {self.DISCOVERY}, got {discovery!r}")
        if budget not in self.BUDGET:
            raise ValueError(f"budget must be one of {self.BUDGET}, got {budget!r}")
        if K < 0 or int(K) != K:
            raise ValueError(f"K must be an integer >= 0, got {K}")
        if not 0 <= q <= 1:
            raise ValueError(f"q must be in [0, 1], got {q}")
        self.link_prob = link_prob
        self.phi, self.d, self.sigma, self.w_min = phi, d, sigma, w_min
        self.discovery, self.K, self.q = discovery, int(K), q
        self.budget, self.null, self.rewire_until = budget, bool(null), rewire_until
        self.s0 = adjacency.sum(axis=1)

    @classmethod
    def build(cls, n_agents, rng, link_prob, **kwargs):
        # The same RNG draws as `ErdosRenyiNetwork.build`, which is what makes the static limit bit-identical.
        adjacency = ErdosRenyiNetwork.build(n_agents, rng, link_prob).adjacency
        return cls(adjacency, link_prob, **kwargs)

    def update(self, state, t, rng):
        if self.phi == 0 or (self.rewire_until is not None and t >= self.rewire_until):
            return
        if self.discovery != "dense":
            raise NotImplementedError("discovery='sampled': ticket 03")
        _rewire(
            self.adjacency, state.focal_beliefs(), self.phi, self.d, self.sigma, self.w_min, self.null, rng,
        )


@njit(cache=True)
def _rewire(adjacency, focal, phi, d, sigma, w_min, null, rng):
    """The dense rewiring pass on plain arrays, in place on `adjacency`. Runs as plain Python without JIT.

    Agents take turns in a fresh random order and see the changes made earlier in the pass. Every pair is updated
    at most once, on the turn of whichever agent comes first. Under `null` the distances come from one random
    permutation of `focal` (drawn after the order). A pair drifts symmetrically by fraction `phi` towards
    T(delta) = 1 / (1 + exp((delta - d) / sigma)), the hard step for sigma = 0. A link that decreased and is now
    below `w_min` is set to 0, a growing link is never cut.
    """
    n = adjacency.shape[0]
    order = rng.permutation(n)
    seen = focal[rng.permutation(n)] if null else focal
    done = np.zeros((n, n), dtype=np.bool_)
    for i in order:
        for k in range(n):
            if k == i or done[i, k]:
                continue
            done[i, k] = True
            done[k, i] = True
            delta = abs(seen[i] - seen[k])
            if sigma == 0.0:
                target = 1.0 if delta < d else 0.0
            else:
                target = 1.0 / (1.0 + np.exp(min((delta - d) / sigma, 700.0)))
            old = adjacency[i, k]
            new = old + phi * (target - old)
            if new < old and new < w_min:
                new = 0.0
            adjacency[i, k] = new
            adjacency[k, i] = new

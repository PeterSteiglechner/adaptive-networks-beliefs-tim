"""The numbers of a run: belief and network statistics of a state, the shares and flags of a run frame."""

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

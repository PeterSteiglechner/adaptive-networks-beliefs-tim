"""The adaptive analysis's LaTeX tables: the state before the pressure and the response shares."""

import numpy as np
import pandas as pd

from ..output import LatexTable
from ..select import PAPER, Baseline
from .extract import _name, adaptive_runs
from .labels import _latex_label
from .measures import CONSENSUS, RESPONSES, STATE_LABELS, UNSETTLED
from .stats import _responses, _state


def _pm(mean, sd, digits=3) -> str:
    if not np.isfinite(mean):
        return "--"
    return f"${mean:.{digits}f}$" if not np.isfinite(sd) else f"${mean:.{digits}f} \\pm {sd:.{digits}f}$"


def adaptive_state(sim_dir, *, baseline=None, base: Baseline = PAPER, cache_dir=None, index=None, baseline_index=None,
                   hsoc="sum", n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED) -> LatexTable | None:
    """The state before the pressure (t = 100) of every variant: mean ± sd over the runs of the base's BN cell.

    Cross-camp weight share, mean strength, density, components, belief assortativity, extreme share, consensus,
    H_soc and the maximum weight ever (`STATE_LABELS`), from the lowest pressure present (t = 100 doesn't depend on
    the pressure). Static runs have their real network (`static_adjacency`), so the same measures as adaptive runs.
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


def _table(latex: str, name: str, data: pd.DataFrame) -> LatexTable:
    table = LatexTable(latex, name)
    table.data = data
    return table

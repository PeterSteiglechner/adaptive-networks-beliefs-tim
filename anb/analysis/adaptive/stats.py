"""Statistics: Mann–Whitney comparisons of variants (`compare`, `default_comparisons`) and the per-run summaries."""

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

from ..select import Baseline
from .extract import _base_cell
from .labels import SEP, STATIC, _is_null, _ordered
from .measures import MISALIGNED, RESPONSES, STATE_LABELS, converted, minority_agents, strength_change

# Default tests (column → the lowest pressure it is tested at): the response shares need a pressure, the state doesn't.
TESTED = {"resistant_sh": 1, "resilient_sh": 1, "compliant_sh": 1, "cross_share_100": 0, "consensus_100": 0,
          "extreme_100": 0}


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


def _lowest(frame: pd.DataFrame, positive: bool = False, shared: bool = False) -> pd.DataFrame:
    """The rows of `frame` at each variant's own lowest pressure (the lowest above 0 with `positive`, where it has one).

    With `shared` (for the figures whose tests compare variants and ignore `s`): per cell, the one lowest pressure above
    0 that all its variants have, so the compared variants sit at the same pressure. When no pressure is common to all,
    the one most variants have (the lowest among ties) is used and the variants without it are left out of that cell.
    """
    if shared:
        keep = []
        for _, group in frame.groupby("cell", observed=True):
            used = group[group.s > 0] if positive else group
            if used.empty:
                keep.append(group)
                continue
            counts = used.groupby("s").variant.nunique()
            keep.append(group[group.s == counts[counts == counts.max()].index.min()])
        return pd.concat(keep) if keep else frame
    s = frame.s.where(frame.s > 0) if positive else frame.s
    lowest = s.groupby(frame.variant).transform("min")
    lowest = lowest.fillna(frame.s.groupby(frame.variant).transform("min"))
    return frame[frame.s == lowest]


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


# F2: the archetypes' position, one number per run

ARCHETYPE_MEASURES = {"homophily": "homophily100", "strength": "strength100", "Hpers": "Hpers100",
                      "frustration": "frustration100"}  # measure -> its column of the agent frame
ARCHETYPE_LABELS = {"homophily": "local homophily", "strength": "strength", "Hpers": r"$H_{\mathrm{pers}}$",
                    "frustration": "belief-network frustration"}
RESPONSE_ORDER = (*MISALIGNED, "aligned")


def _archetypes(runs: pd.DataFrame, agents: pd.DataFrame, base: Baseline) -> pd.DataFrame:
    """Per run of the base cell (at the lowest pressure above 0 that its variants share), response type and measure: the mean over
    the agents of that type at t = 100. Long: the run's identifiers, `resp`, `measure`, `value`, `n_agents`, and the
    run's `consensus` and `unsettled` flags."""
    agents = _lowest(_base_cell(agents, base), positive=True, shared=True)
    keys = ["variant", "cell", "file", "s", "seed", "resp"]
    grouped = agents.groupby(keys, observed=True)
    means = grouped[list(ARCHETYPE_MEASURES.values())].mean()
    long = means.rename(columns={column: measure for measure, column in ARCHETYPE_MEASURES.items()}) \
        .reset_index().melt(id_vars=keys, var_name="measure", value_name="value")
    long = long.merge(grouped.size().rename("n_agents").reset_index(), on=keys)
    flags = runs.drop_duplicates("file").set_index("file")[["consensus", "unsettled"]]
    long = long.join(flags, on="file")
    order = {v: i for i, v in enumerate(_ordered(long.variant))}
    long["resp"] = pd.Categorical(long.resp, RESPONSE_ORDER, ordered=True)
    long = long.sort_values(["variant", "measure", "resp", "s", "seed"], kind="stable",
                            key=lambda col: col.map(order) if col.name == "variant" else col)
    long["resp"] = long.resp.astype(str)
    return long.reset_index(drop=True)


def archetype_comparisons(data: pd.DataFrame, *, min_runs: int = 5) -> pd.DataFrame:
    """The tests behind F2: `compare` of the per-run means of `data` (`adaptive_archetypes(...).data`) between variants.

    The pairs are `default_comparisons`': each variant against `static`, each rule against its matched `·null`, each
    `split` rule against `strength`. For each pair and measure the runs of one response type are compared (Mann–Whitney,
    Cliff's δ), with Holm's correction over the response types (and cells) of that pair and measure. A response type
    with fewer than `min_runs` runs in either variant is left out. Columns: `comparison`, `a`, `b`, `measure`, `cell`,
    `resp`, then `compare`'s (`n_a`, `n_b`, `mean_a`, `mean_b`, `cliffs_delta`, `p`, `p_holm`).
    """
    parts = []
    for a_label, b_label in _default_pairs(set(data.variant)):
        for measure in dict.fromkeys(data.measure):
            part = data[data.measure == measure]
            result = compare(part[part.variant == a_label], part[part.variant == b_label], "value",
                             by=("cell", "resp"), min_runs=min_runs)
            result.insert(0, "measure", measure)
            result.insert(0, "b", b_label)
            result.insert(0, "a", a_label)
            result.insert(0, "comparison", f"{a_label} vs {b_label}")
            parts.append(result)
    if not parts:
        return pd.DataFrame(columns=["comparison", "a", "b", "measure", "cell", "resp", "n_a", "n_b", "mean_a",
                                     "mean_b", "cliffs_delta", "p", "p_holm"])
    return pd.concat(parts, ignore_index=True)


# F5: hysteresis, one number per run

HYSTERESIS_MEASURES = {  # measure -> (its label, the times it is read at); the column of the run frame is `<measure>_<t>`
    "cross_share": ("cross-camp weight share", (100, 150, 200)),
    "assort": ("belief assortativity", (100, 150, 200)),
    "modularity": ("Leiden modularity", (100, 150, 200)),
    "nmi": ("NMI communities vs camps", (100, 150, 200)),
    "content_excess": ("tie similarity in content, observed − null", (100, 150, 200)),
    "structure_excess": ("tie similarity in structure, observed − null", (100, 150, 200)),
    "rel_change": (r"$\|A_t - A_{100}\| / \|A_{100}\|$", (150, 200)),
}
HYSTERESIS_CONTROL = "rewire100"  # the control: the variant's label has this token, rewiring stops at t = 100


def _is_control(label: str) -> bool:
    return HYSTERESIS_CONTROL in label.split(SEP)


def _continuing(label: str) -> str:
    """The label of the variant that keeps rewiring: `label` without the control token."""
    return SEP.join(token for token in label.split(SEP) if token != HYSTERESIS_CONTROL)


def _hysteresis(runs: pd.DataFrame, base: Baseline) -> pd.DataFrame:
    """Per run of the base cell under pressure (s > 0), measure and time: the network measure. Long: the run's
    identifiers, `measure`, `t`, `value` and its `consensus` and `unsettled` flags."""
    cell = _base_cell(runs, base)
    cell = cell[cell.s > 0]
    keys = ["variant", "cell", "file", "s", "seed", "consensus", "unsettled"]
    parts = []
    for measure, (_, times) in HYSTERESIS_MEASURES.items():
        for t in times:
            part = cell[keys].copy()
            part["measure"], part["t"], part["value"] = measure, t, cell[f"{measure}_{t}"].to_numpy(float)
            parts.append(part)
    long = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[*keys, "measure", "t", "value"])
    order = {v: i for i, v in enumerate(_ordered(long.variant))}
    rank = {m: i for i, m in enumerate(HYSTERESIS_MEASURES)}
    long = long.assign(_v=long.variant.map(order), _m=long.measure.map(rank)).sort_values(
        ["_v", "_m", "t", "s", "seed"], kind="stable").drop(columns=["_v", "_m"])
    return long.reset_index(drop=True)


def hysteresis_comparisons(data: pd.DataFrame, *, min_runs: int = 5) -> pd.DataFrame:
    """The tests behind F5: `compare` of the per-run values of `data` (`adaptive_hysteresis(...).data`) between a variant and
    its control.

    Each control variant (its label has the token `rewire100`: rewiring stops at t = 100) is compared with the
    variant that keeps rewiring, for each measure and, per (cell, pressure, time), by Mann–Whitney on one number per run
    with Cliff's δ (positive when the continuing variant is larger). Holm's correction runs over the cells,
    pressures and times of one pair and measure. Pairs without both variants are left out, and groups with fewer than
    `min_runs` runs on a side. Columns: `comparison`, `a` (continuing), `b` (control), `measure`, `cell`, `s`, `t`, then
    `compare`'s (`n_a`, `n_b`, `mean_a`, `mean_b`, `cliffs_delta`, `p`, `p_holm`).
    """
    parts = []
    labels = set(data.variant)
    for b_label in sorted(label for label in labels if _is_control(label)):
        a_label = _continuing(b_label)
        if a_label not in labels:
            continue
        for measure in dict.fromkeys(data.measure):
            part = data[data.measure == measure]
            result = compare(part[part.variant == a_label], part[part.variant == b_label], "value",
                             by=("cell", "s", "t"), min_runs=min_runs)
            result.insert(0, "measure", measure)
            result.insert(0, "b", b_label)
            result.insert(0, "a", a_label)
            result.insert(0, "comparison", f"{a_label} vs {b_label}")
            parts.append(result)
    if not parts:
        return pd.DataFrame(columns=["comparison", "a", "b", "measure", "cell", "s", "t", "n_a", "n_b", "mean_a",
                                     "mean_b", "cliffs_delta", "p", "p_holm"])
    return pd.concat(parts, ignore_index=True)


# F3, F4, F6: all-agent window figures, one number per run

RUN_KEYS = ["variant", "cell", "file", "s", "seed"]


def _flagged(long: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """`long` with the run's `consensus` and `unsettled` flags."""
    return long.join(runs.drop_duplicates("file").set_index("file")[["consensus", "unsettled"]], on="file")


def _in_order(long: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """`long` sorted by the variants' order, then `by` (and the run), with a fresh index."""
    order = {v: i for i, v in enumerate(_ordered(long.variant))}
    return long.assign(_v=long.variant.map(order)).sort_values(["_v", *by, "s", "seed"], kind="stable") \
        .drop(columns="_v").reset_index(drop=True)


def _pair_tests(data: pd.DataFrame, pairs, by, extra: str | None, min_runs: int) -> pd.DataFrame:
    """`compare` of `data.value` for each pair of variants (a, b), for each value of `extra` (a column, or `None`),
    per group of `by`; Holm's correction over the groups of one pair and `extra`. Columns: `comparison`, `a`, `b`,
    `extra`, `by`, then `compare`'s."""
    parts = []
    for a_label, b_label in pairs:
        for value in (dict.fromkeys(data[extra]) if extra else [None]):
            part = data if extra is None else data[data[extra] == value]
            result = compare(part[part.variant == a_label], part[part.variant == b_label], "value", by=by,
                             min_runs=min_runs)
            if extra:
                result.insert(0, extra, value)
            result.insert(0, "b", b_label)
            result.insert(0, "a", a_label)
            result.insert(0, "comparison", f"{a_label} vs {b_label}")
            parts.append(result)
    return pd.concat(parts, ignore_index=True) if parts else None


# F3: frustration tertile -> local homophily -> share that resists

COHERENCE_MEASURES = {"homophily": "local homophily at t = 100", "resistant_share": "share of misaligned that resists"}
COHERENCE_TERTILES = ("low", "mid", "high")  # of the belief-network frustration at t = 100: low = coherent


def _coherence(runs: pd.DataFrame, agents: pd.DataFrame, base: Baseline) -> pd.DataFrame:
    """Per run of the base cell (at the lowest pressure above 0 that its variants share), frustration tertile and measure: the mean
    local homophily at t = 100 of the agents in the tertile, and the share of its misaligned agents that is resistant
    (NaN without one). Long: the run's identifiers, `tertile`, `measure`, `value`, `n_agents`, `n_misaligned` and the
    run's `consensus` and `unsettled` flags."""
    agents = _lowest(_base_cell(agents, base), positive=True, shared=True)
    agents = agents[agents.frustration_tertile100.notna()].assign(
        tertile=lambda f: f.frustration_tertile100.astype(str), _mis=lambda f: f.resp != "aligned",
        _res=lambda f: f.resp == "resistant")
    keys = [*RUN_KEYS, "tertile"]
    grouped = agents.groupby(keys, observed=True)
    table = pd.DataFrame({"homophily": grouped.homophily100.mean(), "n_agents": grouped.size(),
                          "n_misaligned": grouped._mis.sum(), "_res": grouped._res.sum()})
    table["resistant_share"] = table._res / table.n_misaligned.where(table.n_misaligned > 0)
    long = table.drop(columns="_res").reset_index().melt(
        id_vars=[*keys, "n_agents", "n_misaligned"], value_vars=list(COHERENCE_MEASURES), var_name="measure",
        value_name="value")
    long["tertile"] = pd.Categorical(long.tertile, COHERENCE_TERTILES, ordered=True)
    long = _in_order(_flagged(long, runs), ["measure", "tertile"])
    long["tertile"] = long.tertile.astype(str)
    return long


def coherence_comparisons(data: pd.DataFrame, *, min_runs: int = 5) -> pd.DataFrame:
    """The tests behind F3: in each variant, are the coherent agents (`low` frustration tertile) in more homogeneous
    clusters, and do they resist more than the conflicted ones (`high`)?

    `data` is `adaptive_coherence(...).data`. For each measure and each (variant, cell, pressure): `compare` of the
    per-run values of the `low` tertile (`a`) against the `high` one (`b`; Mann–Whitney, Cliff's δ, positive when the
    coherent agents' value is larger). Holm's correction runs over the variants and cells of one measure. A group with
    fewer than `min_runs` runs on a side is left out. Columns: `comparison`, `a`, `b`, `measure`, `variant`, `cell`,
    `s`, then `compare`'s.
    """
    parts = []
    for measure in dict.fromkeys(data.measure):
        part = data[data.measure == measure]
        result = compare(part[part.tertile == "low"], part[part.tertile == "high"], "value",
                         by=("variant", "cell", "s"), min_runs=min_runs)
        result.insert(0, "measure", measure)
        result.insert(0, "b", "high")
        result.insert(0, "a", "low")
        result.insert(0, "comparison", "low vs high")
        parts.append(result)
    if not parts:
        return pd.DataFrame(columns=["comparison", "a", "b", "measure", "variant", "cell", "s", "n_a", "n_b", "mean_a",
                                     "mean_b", "cliffs_delta", "p", "p_holm"])
    return pd.concat(parts, ignore_index=True)


# F4: the change of the own-camp tie share under the pressure, per response type

def _feedback(runs: pd.DataFrame, agents: pd.DataFrame, base: Baseline) -> pd.DataFrame:
    """Per run of the base cell under pressure (s > 0) and response type: the mean over the agents of the type of
    `homophily150 − homophily100` (agents with no own-camp share at either time are left out), `n_agents` of them.
    Long: the run's identifiers, `resp`, `value`, `n_agents` and the run's `consensus` and `unsettled` flags."""
    agents = _base_cell(agents, base)
    agents = agents[agents.s > 0].assign(_change=lambda f: f.homophily150 - f.homophily100)
    agents = agents[agents._change.notna()]
    grouped = agents.groupby([*RUN_KEYS, "resp"], observed=True)._change
    long = pd.DataFrame({"value": grouped.mean(), "n_agents": grouped.size()}).reset_index()
    long["resp"] = pd.Categorical(long.resp, RESPONSE_ORDER, ordered=True)
    long = _in_order(_flagged(long, runs), ["resp"])
    long["resp"] = long.resp.astype(str)
    return long


def feedback_comparisons(data: pd.DataFrame, *, min_runs: int = 5) -> pd.DataFrame:
    """The tests behind F4: `compare` of the per-run changes of `data` (`adaptive_feedback(...).data`) between a variant and
    its control.

    Each control variant (its label has the token `rewire100`: rewiring stops at t = 100, so the network can't answer
    the pressure) is compared with the variant that keeps rewiring, per response type and (cell, pressure) by
    Mann–Whitney on one number per run with Cliff's δ (positive when the continuing variant's change is larger). Holm's
    correction runs over the cells and pressures of one pair and response type. Pairs without both variants are left out,
    and groups with fewer than `min_runs` runs on a side. Columns: `comparison`, `a` (continuing), `b` (control),
    `resp`, `cell`, `s`, then `compare`'s.
    """
    labels = set(data.variant)
    pairs = [(_continuing(b), b) for b in sorted(label for label in labels if _is_control(label))
             if _continuing(b) in labels]
    out = _pair_tests(data, pairs, ("cell", "s"), "resp", min_runs)
    if out is None:
        return pd.DataFrame(columns=["comparison", "a", "b", "resp", "cell", "s", "n_a", "n_b", "mean_a", "mean_b",
                                     "cliffs_delta", "p", "p_holm"])
    return out


# F6: minority survival

MINORITY_MEASURES = {"strength_change": "relative change of strength", "isolated": "share isolated",
                     "converted": "share converted (focal sign flipped)"}
MINORITY_TIMES = (150, 200)


def _minorities(runs: pd.DataFrame, agents: pd.DataFrame, base: Baseline) -> pd.DataFrame:
    """Per run of the base cell under pressure (s > 0), measure and time (t = 150, 200): the mean over the run's minority
    agents (local homophily below 0.5 at t = 100) of the relative strength change since t = 100, of being isolated and of
    having flipped the focal sign. NaN for a run without a minority agent. Long: the run's identifiers, `measure`, `t`,
    `value`, `n_minority` and the run's `consensus` and `unsettled` flags."""
    agents = _base_cell(agents, base)
    agents = agents[agents.s > 0]
    minority = agents[minority_agents(agents.homophily100)]
    files = agents[RUN_KEYS].drop_duplicates().set_index("file")
    count = minority.groupby("file").size().reindex(files.index, fill_value=0)
    parts = []
    for t in MINORITY_TIMES:
        values = {"strength_change": strength_change(minority.strength100, minority[f"strength{t}"]),
                  "isolated": minority[f"isolated{t}"].to_numpy(float),
                  "converted": converted(minority.x100, minority[f"x{t}"]).astype(float)}
        for measure, value in values.items():
            mean = pd.Series(value, index=minority.file.to_numpy()).groupby(level=0).mean()
            part = files.assign(measure=measure, t=t, value=mean.reindex(files.index), n_minority=count).reset_index()
            parts.append(part)
    long = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=[*RUN_KEYS, "measure", "t", "value", "n_minority"])
    rank = {m: i for i, m in enumerate(MINORITY_MEASURES)}
    long = _flagged(long, runs).assign(_m=lambda f: f.measure.map(rank))
    return _in_order(long, ["_m", "t"]).drop(columns="_m")


def minority_comparisons(data: pd.DataFrame, *, min_runs: int = 5) -> pd.DataFrame:
    """The tests behind F6: `compare` of the per-run minority values of `data` (`adaptive_minorities(...).data`) between variants.

    The pairs are `default_comparisons`': each variant against `static`, each rule against its matched `·null`, each
    `split` rule against `strength`. For each pair and measure, per (cell, pressure, time): Mann–Whitney on one number
    per run (runs without a minority agent have none), Cliff's δ, Holm's correction over the cells, pressures and times
    of that pair and measure. Groups with fewer than `min_runs` runs on a side are left out. Columns: `comparison`, `a`,
    `b`, `measure`, `cell`, `s`, `t`, then `compare`'s.
    """
    out = _pair_tests(data, _default_pairs(set(data.variant)), ("cell", "s", "t"), "measure", min_runs)
    if out is None:
        return pd.DataFrame(columns=["comparison", "a", "b", "measure", "cell", "s", "t", "n_a", "n_b", "mean_a",
                                     "mean_b", "cliffs_delta", "p", "p_holm"])
    return out

"""The adaptive analysis's figures: the response shares over the pressure, and the social pull."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..index import index_folder
from ..output import FigureResult
from ..select import PAPER, Baseline
from ..style import SCRIPT_RC, figure_style
from .extract import _base_cell, _name, _not_applicable, adaptive_runs
from .labels import STATIC, _ordered
from .measures import CONSENSUS, RESPONSES, UNSETTLED
from .trajectories import _detailed_rows, adaptive_trajectories
from .labels import variant_label
from .stats import (ARCHETYPE_LABELS, COHERENCE_MEASURES, COHERENCE_TERTILES, HYSTERESIS_MEASURES, MINORITY_MEASURES,
                    RESPONSE_ORDER, _archetypes, _coherence, _continuing, _feedback, _hysteresis, _is_control, _lowest,
                    _minorities, _responses, _state)

# The dataviz default slots; the first four are the old script's colours of static, homophilic, budget, null.
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8e5bd6", "#d6457a", "#3aa8c4", "#7a7a7a")


def _style(ax):
    ax.grid(alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _colours(variants) -> dict[str, str]:
    return {v: PALETTE[i % len(PALETTE)] for i, v in enumerate(variants)}


def adaptive_responses(sim_dir, *, baseline=None, base: Baseline = PAPER, cache_dir=None, index=None, baseline_index=None,
                       hsoc="sum", n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED) -> FigureResult | None:
    """The response shares (compliant, resilient, resistant) over the pressure, one line per variant.

    Each point is the mean over the base cell's runs that are neither in consensus nor unsettled, with its 95 % interval
    (1.96 × the standard error); `data` also has the run counts. The other parameters are `adaptive_runs`'. The name
    is `adaptive_responses` plus the base suffix.
    """
    extracted = adaptive_runs(sim_dir, baseline=baseline, base=base, item="adaptiveResponses",
                              cache_dir=cache_dir, index=index, baseline_index=baseline_index, hsoc=hsoc,
                              n_jobs=n_jobs, consensus=consensus, unsettled=unsettled)
    if extracted is None:
        return None
    table = _responses(extracted.runs, base).reset_index()
    long = pd.concat([pd.DataFrame({
        "variant": table.variant, "response": name, "s": table.s, "share": table[name], "sem": table[f"{name}_sem"],
        "n_runs": table.runs, "n_consensus": table.consensus, "n_unsettled": table.unsettled, "n_used": table.used})
        for name in RESPONSES], ignore_index=True)
    variants = _ordered(table.variant)
    colours = _colours(variants)
    levels = sorted(table.s.unique())
    with figure_style(SCRIPT_RC):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
        for ax, name in zip(axes, RESPONSES):
            for variant in variants:
                part = long[(long.variant == variant) & (long.response == name)]
                ax.errorbar(part.s, part.share, yerr=1.96 * part["sem"].fillna(0), color=colours[variant], lw=2,
                            marker="o", ms=5, capsize=0, label=variant)
            ax.set_xscale("log", base=2)
            ax.set_xticks(levels, [f"{s:g}" for s in levels])
            ax.minorticks_off()
            ax.set_title(name)
            ax.set_xlabel("pressure s")
            _style(ax)
        axes[0].set_ylabel("share of misaligned agents")
        axes[-1].legend(frameon=False)
        fig.suptitle("Responses to pressure of runs neither in consensus nor unsettled, mean ± 95 % CI", fontsize=9)
        fig.tight_layout()
    return FigureResult(fig, long, _name("adaptive_responses", base))


def adaptive_pull(sim_dir, *, baseline=None, base: Baseline = PAPER, cache_dir=None, index=None, baseline_index=None,
                  hsoc="sum", n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED) -> FigureResult | None:
    """The social pull on the misaligned agents against the pressure, and the cross-camp ties left before it.

    Left: per variant, the box plot of −ρ Σ A x at t = 100 (the pull to the old side; one copy of each agent, from
    the lowest pressure present; symlog axis) with the pressure levels as vertical lines. Right: the mean share of
    link weight that crosses the camps at t = 100. `data` is long: `panel` is `pull` (one row per agent: `seed`,
    `id`, `s`) or `cross_share` (one row per run), `value` the plotted number. The other parameters are `adaptive_runs`'. The name is `adaptive_pull` plus the base suffix.
    """
    extracted = adaptive_runs(sim_dir, baseline=baseline, base=base, item="adaptivePull",
                              cache_dir=cache_dir, index=index, baseline_index=baseline_index, hsoc=hsoc,
                              n_jobs=n_jobs, consensus=consensus, unsettled=unsettled)
    if extracted is None:
        return None
    runs, agents = _base_cell(extracted.runs, base), _base_cell(extracted.agents, base)
    agents = _lowest(agents[np.isfinite(agents.field100) & (agents.resp != "aligned")], positive=True)
    state = _state(extracted.runs, base)
    variants = list(state.index)
    colours = _colours(variants)
    cell = _lowest(runs)
    data = pd.concat([
        pd.DataFrame({"panel": "pull", "variant": agents.variant, "value": -agents.field100, "seed": agents.seed,
                      "id": agents.id, "s": agents.s}),
        pd.DataFrame({"panel": "cross_share", "variant": cell.variant, "value": cell.cross_share_100,
                      "seed": cell.seed, "id": np.nan, "s": cell.s})], ignore_index=True)
    with figure_style(SCRIPT_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.4, 1]})
        pulls = [-agents.loc[agents.variant == v, "field100"].to_numpy() for v in variants]
        boxes = ax1.boxplot([p if len(p) else np.array([np.nan]) for p in pulls], orientation="horizontal",
                            tick_labels=[v for v in variants], widths=0.5, showfliers=False,
                            patch_artist=True, medianprops={"color": "black", "lw": 1.5})
        for patch, variant in zip(boxes["boxes"], variants):
            patch.set_facecolor(colours[variant])
            patch.set_alpha(0.85)
        for s in sorted(runs.s[runs.s > 0].unique()):
            ax1.axvline(s, color="0.5", lw=1, ls="--")
            ax1.text(s * 1.06, 0.45, f"s={s:g}", ha="left", fontsize=7, color="0.35")
        ax1.set_xscale("symlog", linthresh=1)
        ax1.axvline(0, color="0.2", lw=0.8)
        ax1.invert_yaxis()
        ax1.set_xlabel("social pull to the old side, −ρ Σ A x at t = 100 (symlog)")
        ax1.set_title("Misaligned agents: social pull vs. pressure levels")
        cross = state[("cross_share_100", "mean")].reindex(variants)
        ax2.barh(range(len(variants)), cross.fillna(0).to_numpy(), color=[colours[v] for v in variants], height=0.5)
        ax2.set_yticks(range(len(variants)), [v for v in variants])
        for i, value in enumerate(cross.to_numpy()):
            if np.isfinite(value):
                ax2.text(value + 0.01, i, f"{value:.3f}", va="center", fontsize=8)
        ax2.invert_yaxis()
        ax2.set_xlim(0, max(0.5, np.nanmax(cross.to_numpy(float), initial=0) * 1.2))
        ax2.set_xlabel("opposite-sign share of link weight, t = 100")
        ax2.set_title("Cross-camp ties left before the pressure")
        for ax in (ax1, ax2):
            _style(ax)
        fig.tight_layout()
    return FigureResult(fig, data, _name("adaptive_pull", base))


def adaptive_archetypes(sim_dir, *, baseline=None, base: Baseline = PAPER, cache_dir=None, index=None, baseline_index=None,
                        hsoc="sum", n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED) -> FigureResult | None:
    """Where each response type sits in the network at t = 100 (F2): local homophily, strength, `Hpers`, frustration.

    One panel per measure, the response types (compliant, resilient, resistant, latecompliant, and `aligned` for the
    agents that are not misaligned) along the x axis, one colour per variant. Each point is the mean over runs of the
    run's mean over the agents of that type, with its 95 % interval (1.96 × the standard error), the runs as small
    dots. The runs are the base cell's at each variant's lowest pressure above 0 (the response types need one; the
    t = 100 state doesn't depend on it), flagged ones (consensus, unsettled) included. `data` is long, one row per run,
    response type and measure: `variant`, `cell`, `file`, `s`, `seed`, `resp`, `measure`, `value`, `n_agents`,
    `consensus`, `unsettled`. The tests (Mann–Whitney per run, Holm) are `archetype_comparisons(result.data)`. The
    other parameters are `adaptive_runs`'. The name is `adaptive_archetypes` plus the base suffix.
    """
    extracted = adaptive_runs(sim_dir, baseline=baseline, base=base, item="adaptiveArchetypes",
                              cache_dir=cache_dir, index=index, baseline_index=baseline_index, hsoc=hsoc,
                              n_jobs=n_jobs, consensus=consensus, unsettled=unsettled)
    if extracted is None:
        return None
    data = _archetypes(extracted.runs, extracted.agents, base)
    variants = _ordered(data.variant)
    colours = _colours(variants)
    responses = [r for r in RESPONSE_ORDER if r in set(data.resp)]
    width = 0.8 / max(len(variants), 1)
    labelled = set()  # a variant is named in the legend by its first point, whichever response type has one
    with figure_style(SCRIPT_RC):
        fig, axes = plt.subplots(1, len(ARCHETYPE_LABELS), figsize=(13, 3.6))
        for ax, (measure, label) in zip(axes, ARCHETYPE_LABELS.items()):
            for k, variant in enumerate(variants):
                offset = (k - (len(variants) - 1) / 2) * width
                for i, response in enumerate(responses):
                    values = data[(data.variant == variant) & (data.measure == measure) & (data.resp == response)].value
                    values = values.dropna().to_numpy(float)
                    if not len(values):
                        continue
                    ax.plot(np.full(len(values), i + offset), values, ".", color=colours[variant], alpha=0.3, ms=3)
                    sem = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0
                    ax.errorbar(i + offset, values.mean(), yerr=1.96 * sem, color=colours[variant], marker="o", ms=5,
                                capsize=0, lw=2, label=variant if variant not in labelled else None)
                    labelled.add(variant)
            ax.set_xticks(range(len(responses)), responses, rotation=30, ha="right")
            ax.set_title(label)
            _style(ax)
        axes[0].legend(frameon=False, fontsize=7)
        fig.suptitle("Archetypes in the network at t = 100: per-run means over the agents of a response type, "
                     "mean ± 95 % CI over runs", fontsize=9)
        fig.tight_layout()
    return FigureResult(fig, data, _name("adaptive_archetypes", base))


def adaptive_hysteresis(sim_dir, *, baseline=None, base: Baseline = PAPER, cache_dir=None, index=None, baseline_index=None,
                        hsoc="sum", n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED) -> FigureResult | None:
    """Does the pressure leave a lasting rewiring? The network at t = 100, 150 and 200 against `rewire_until100` (F5).

    One panel per measure: the cross-camp weight share, belief assortativity, Leiden modularity, NMI of the communities
    against the camps, both tie similarities minus their shuffle null, and the relative change
    ‖A_t − A₁₀₀‖ / ‖A₁₀₀‖ of the adjacency (t = 150, 200). One line per variant over t (mean over runs with a 95 %
    interval, 1.96 × the standard error); the control variants, whose label has the token `rewire100` (rewiring stops
    at t = 100, so the network is frozen while the beliefs move), are dashed. The lines are each variant's highest
    pressure; `data` holds every pressure above 0 of the base cell, long, one row per run, measure and time: `variant`,
    `cell`, `file`, `s`, `seed`, `measure`, `t`, `value`, `consensus`, `unsettled`. The tests (Mann–Whitney per run, Holm)
    are `hysteresis_comparisons(result.data)`. `None`, with a `FigureNotApplicable`, when no run of the base cell has
    `rewire_until` = 100 (the control) or the inputs of `adaptive_runs` are missing. The name is `adaptive_hysteresis`
    plus the base suffix; the other parameters are `adaptive_runs`'.
    """
    extracted = adaptive_runs(sim_dir, baseline=baseline, base=base, item="adaptiveHysteresis",
                              cache_dir=cache_dir, index=index, baseline_index=baseline_index, hsoc=hsoc,
                              n_jobs=n_jobs, consensus=consensus, unsettled=unsettled)
    if extracted is None:
        return None
    data = _hysteresis(extracted.runs, base)
    if not any(_is_control(v) for v in set(data.variant)):
        _not_applicable("adaptiveHysteresis", "no runs with rewire_until = 100 (the control: rewiring stops at the "
                                             "onset of the pressure) under pressure in the base's BN cell")
        return None
    variants = _ordered(data.variant)
    colours = _colours([v for v in variants if not _is_control(v)])
    top = data.groupby("variant").s.max()
    with figure_style(SCRIPT_RC):
        fig, axes = plt.subplots(2, 4, figsize=(13, 6), sharex=True)
        axes = axes.ravel()
        for ax, (measure, (label, times)) in zip(axes, HYSTERESIS_MEASURES.items()):
            for variant in variants:
                control = _is_control(variant)
                part = data[(data.variant == variant) & (data.measure == measure) & (data.s == top[variant])]
                grouped = part.groupby("t").value
                mean, sem = grouped.mean(), grouped.sem().fillna(0.0)
                if mean.dropna().empty:
                    continue
                key = _continuing(variant)
                colour = colours.get(key, "#7a7a7a")
                ax.errorbar(mean.index, mean.to_numpy(), yerr=1.96 * sem.to_numpy(), color=colour, marker="o", ms=4,
                            lw=2, capsize=0, ls="--" if control else "-", label=variant)
            ax.set_title(label, fontsize=9)
            ax.set_xticks([100, 150, 200])
            _style(ax)
        for ax in axes[len(HYSTERESIS_MEASURES):]:
            ax.axis("off")
        axes[0].legend(frameon=False, fontsize=6)
        fig.suptitle("Hysteresis: the network at t = 100, 150, 200 at each variant's highest pressure, dashed = "
                     "rewiring stops at 100, mean ± 95 % CI over runs", fontsize=9)
        fig.tight_layout()
    return FigureResult(fig, data, _name("adaptive_hysteresis", base))


def _category_points(ax, data, variants, categories, column, colours, labelled, *, hollow=()):
    """On `ax`, for each variant and category (the values of `data[column]`, along the x axis): the per-run values as small
    dots and their mean with a 95 % interval (1.96 × the standard error). `hollow` variants have open markers."""
    width = 0.8 / max(len(variants), 1)
    for k, variant in enumerate(variants):
        offset = (k - (len(variants) - 1) / 2) * width
        for i, category in enumerate(categories):
            values = data[(data.variant == variant) & (data[column] == category)].value.dropna().to_numpy(float)
            if not len(values):
                continue
            ax.plot(np.full(len(values), i + offset), values, ".", color=colours[variant], alpha=0.3, ms=3)
            sem = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0
            ax.errorbar(i + offset, values.mean(), yerr=1.96 * sem, color=colours[variant], marker="o", ms=5, capsize=0,
                        lw=2, mfc="white" if variant in hollow else colours[variant],
                        label=variant if variant not in labelled else None)
            labelled.add(variant)
    ax.set_xticks(range(len(categories)), categories, rotation=30, ha="right")
    _style(ax)


def adaptive_coherence(sim_dir, *, baseline=None, base: Baseline = PAPER, cache_dir=None, index=None, baseline_index=None,
                       hsoc="sum", n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED) -> FigureResult | None:
    """Do coherent agents resist because they sit in homogeneous clusters? (F3)

    Two panels along the frustration tertile of the agents' belief networks at t = 100 (`low` = coherent, `high` =
    conflicted; the thirds are taken within each variant and BN cell): the mean local homophily, and the share of the
    misaligned agents that is resistant. One colour per variant; each point is the mean over runs of the run's value
    for that tertile with its 95 % interval (1.96 × the standard error), the runs as small dots. The runs are the base
    cell's at each variant's lowest pressure above 0 (the response types need one), flagged ones included. `data` is
    long, one row per run, tertile and measure: `variant`, `cell`, `file`, `s`, `seed`, `tertile`, `measure`
    (`homophily`, `resistant_share`), `value`, `n_agents`, `n_misaligned`, `consensus`, `unsettled`. The tests (low
    against high tertile per variant, Mann–Whitney per run, Holm) are `coherence_comparisons(result.data)`. The name
    is `adaptive_coherence` plus the base suffix; the other parameters are `adaptive_runs`'.
    """
    extracted = adaptive_runs(sim_dir, baseline=baseline, base=base, item="adaptiveCoherence",
                              cache_dir=cache_dir, index=index, baseline_index=baseline_index, hsoc=hsoc,
                              n_jobs=n_jobs, consensus=consensus, unsettled=unsettled)
    if extracted is None:
        return None
    data = _coherence(extracted.runs, extracted.agents, base)
    variants = _ordered(data.variant)
    colours = _colours(variants)
    labelled = set()
    with figure_style(SCRIPT_RC):
        fig, axes = plt.subplots(1, len(COHERENCE_MEASURES), figsize=(9, 3.6))
        for ax, (measure, label) in zip(axes, COHERENCE_MEASURES.items()):
            _category_points(ax, data[data.measure == measure], variants, COHERENCE_TERTILES, "tertile", colours,
                             labelled)
            ax.set_title(label, fontsize=9)
            ax.set_xlabel("belief-network frustration tertile (low = coherent)")
        axes[0].legend(frameon=False, fontsize=7)
        fig.suptitle("Coherence and sorting: per-run means over the agents of a frustration tertile at t = 100, "
                     "mean ± 95 % CI over runs", fontsize=9)
        fig.tight_layout()
    return FigureResult(fig, data, _name("adaptive_coherence", base))


def adaptive_feedback(sim_dir, *, baseline=None, base: Baseline = PAPER, cache_dir=None, index=None, baseline_index=None,
                      hsoc="sum", n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED) -> FigureResult | None:
    """Does the network amplify or punish a response? The change of the own-camp tie share from t = 100 to 150 (F4).

    For each agent, the own-camp share of its tie weight at t = 150 (the camps are the focal signs of that time, so an
    agent that complied is measured in its new camp) minus the share at t = 100. One number per run and response type
    (the mean over the agents of that type; `aligned` for the others); the figure shows, per variant at its highest
    pressure, the mean over runs with its 95 % interval (1.96 × the standard error) and the runs as small dots. The control variants, whose label has the token `rewire100` (rewiring stops at t = 100), have open markers: any change
    there comes from the beliefs alone, so the gap to the continuing variant is what the rewiring adds. `data` holds every
    pressure above 0 of the base cell, long, one row per run and response type: `variant`, `cell`, `file`, `s`, `seed`,
    `resp`, `value`, `n_agents`, `consensus`, `unsettled`. The tests (variant against its control, Mann–Whitney per run,
    Holm) are `feedback_comparisons(result.data)`. `None`, with a `FigureNotApplicable`, when no run of the base cell has
    `rewire_until` = 100 or the inputs of `adaptive_runs` are missing. The name is `adaptive_feedback` plus the base suffix;
    the other parameters are `adaptive_runs`'.
    """
    extracted = adaptive_runs(sim_dir, baseline=baseline, base=base, item="adaptiveFeedback",
                              cache_dir=cache_dir, index=index, baseline_index=baseline_index, hsoc=hsoc,
                              n_jobs=n_jobs, consensus=consensus, unsettled=unsettled)
    if extracted is None:
        return None
    data = _feedback(extracted.runs, extracted.agents, base)
    if not any(_is_control(v) for v in set(data.variant)):
        _not_applicable("adaptiveFeedback", "no runs with rewire_until = 100 (the control: rewiring stops at the "
                                           "onset of the pressure) under pressure in the base's BN cell")
        return None
    variants = _ordered(data.variant)
    colours = _colours([v for v in variants if not _is_control(v)])
    colours = {v: colours.get(_continuing(v), "#7a7a7a") for v in variants}
    top = data.groupby("variant").s.max()
    shown = data[data.s == data.variant.map(top)]
    responses = [r for r in RESPONSE_ORDER if r in set(shown.resp)]
    with figure_style(SCRIPT_RC):
        fig, ax = plt.subplots(figsize=(7.5, 4))
        _category_points(ax, shown, variants, responses, "resp", colours, set(),
                         hollow={v for v in variants if _is_control(v)})
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set_ylabel("own-camp tie share, t = 150 minus t = 100")
        ax.legend(frameon=False, fontsize=7)
        fig.suptitle("Feedback under pressure at each variant's highest pressure, open = rewiring stops at 100, "
                     "mean ± 95 % CI over runs", fontsize=9)
        fig.tight_layout()
    return FigureResult(fig, data, _name("adaptive_feedback", base))


def adaptive_minorities(sim_dir, *, baseline=None, base: Baseline = PAPER, cache_dir=None, index=None, baseline_index=None,
                        hsoc="sum", n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED) -> FigureResult | None:
    """Are minorities pushed out or converted? What happens to the agents with less than half their ties in their own camp (F6).

    A minority agent has local homophily below 0.5 at t = 100 (`minority_agents`). By t = 150 and t = 200 the figure shows,
    per run, the mean over its minority agents of the relative change of their strength, the share that is isolated and
    the share that flipped the focal sign (converted), one line per variant over t at its highest pressure (mean over
    the runs that have a minority with a 95 % interval, 1.96 × the standard error). `data` holds every pressure above 0
    of the base cell, long, one row per run, measure and time: `variant`, `cell`, `file`, `s`, `seed`, `measure`
    (`strength_change`, `isolated`, `converted`), `t`, `value` (NaN for a run without a minority agent), `n_minority`,
    `consensus`, `unsettled`. The tests (Mann–Whitney per run, Holm) are `minority_comparisons(result.data)`. The name is
    `adaptive_minorities` plus the base suffix; the other parameters are `adaptive_runs`'.
    """
    extracted = adaptive_runs(sim_dir, baseline=baseline, base=base, item="adaptiveMinorities",
                              cache_dir=cache_dir, index=index, baseline_index=baseline_index, hsoc=hsoc,
                              n_jobs=n_jobs, consensus=consensus, unsettled=unsettled)
    if extracted is None:
        return None
    data = _minorities(extracted.runs, extracted.agents, base)
    variants = _ordered(data.variant)
    colours = _colours(variants)
    top = data.groupby("variant").s.max()
    with figure_style(SCRIPT_RC):
        fig, axes = plt.subplots(1, len(MINORITY_MEASURES), figsize=(11, 3.6))
        for ax, (measure, label) in zip(axes, MINORITY_MEASURES.items()):
            for variant in variants:
                part = data[(data.variant == variant) & (data.measure == measure) & (data.s == top[variant])]
                grouped = part.groupby("t").value
                mean, sem = grouped.mean(), grouped.sem().fillna(0.0)
                if mean.dropna().empty:
                    continue
                ax.errorbar(mean.index, mean.to_numpy(), yerr=1.96 * sem.to_numpy(), color=colours[variant], marker="o",
                            ms=4, lw=2, capsize=0, label=variant)
            ax.set_title(label, fontsize=9)
            ax.set_xticks([150, 200])
            ax.set_xlabel("t")
            _style(ax)
        axes[0].legend(frameon=False, fontsize=6)
        fig.suptitle("Minority agents (own-camp tie share < 0.5 at t = 100) at each variant's highest pressure, "
                     "mean ± 95 % CI over runs", fontsize=9)
        fig.tight_layout()
    return FigureResult(fig, data, _name("adaptive_minorities", base))


# F1: the measures over time, from the detailed runs

TRAJECTORY_PANELS = {  # measure of the run frame -> panel title (the expensive ones are drawn at their steps only)
    "cross_share": "cross-camp weight share", "assort": "belief assortativity", "modularity": "Leiden modularity",
    "nmi": "NMI of communities and camps", "content_excess": "content similarity − null",
    "structure_excess": "structure similarity − null"}
OVERLAY = "focal_polarization"
PRESSURE_START, PRESSURE_END = 101, 150  # the paper's single event (t = 101…150)


def _over_time(runs: pd.DataFrame) -> pd.DataFrame:
    """Per variant, pressure, measure and step: the mean over the seeds, its 95 % half-width (1.96 × the standard error),
    and the number of seeds with a value. Steps without a value are left out."""
    measures = [*TRAJECTORY_PANELS, OVERLAY]
    long = runs.melt(id_vars=["variant", "s", "seed", "t"], value_vars=measures, var_name="measure", value_name="value")
    grouped = long.groupby(["variant", "s", "measure", "t"], sort=False).value
    out = pd.DataFrame({"mean": grouped.mean(), "ci": 1.96 * grouped.sem(), "n": grouped.count()}).reset_index()
    out = out[out.n > 0]
    order = {v: i for i, v in enumerate(_ordered(out.variant))}
    return out.sort_values(["variant", "measure", "s", "t"], key=lambda c: c.map(order) if c.name == "variant" else c,
                           kind="stable").reset_index(drop=True)


def adaptive_sorting_over_time(sim_dir, *, baseline=None, base: Baseline = PAPER, cache_dir=None, index=None,
                               baseline_index=None, hsoc="sum", n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED,
                               s=None) -> FigureResult | None:
    """How the network sorts itself over t = 0…200 (F1), from the detailed runs: one line per variant, mean ± 95 % CI over seeds.

    Six panels: the cross-camp weight share, belief assortativity, Leiden modularity, the NMI between communities and
    camps, and the content and structure tie similarities against their shuffle null (observed − null mean); the focal
    polarization (the sd of the focal beliefs) is overlaid as dashed lines on a right axis. The expensive measures
    exist only at every 5th step and in the windows (`trajectories.expensive_steps`). The pressure's steps are shaded.
    One pressure is drawn: `s`, default the highest pressure that has a detailed run of an adaptive variant; only
    that pressure's runs are read. Runs are the detailed ones of `sim_dir` and the baseline folder in the base's setup
    and BN cell (a static variant's network is that of its adaptive partner, `static_adjacency`); a baseline is optional.
    Descriptive only, no tests. `data` is long, one row per variant, measure, step: `variant`, `s`, `measure`, `t`, `mean`,
    `ci` (NaN with one seed), `n` (seeds with a value). `hsoc`, `consensus` and `unsettled` have no effect here (the
    signature is the adaptive items'); the trajectories are cached in `cache_dir/trajectories/`. The name is
    `adaptive_sorting_over_time` plus the base suffix.
    """
    item = "adaptiveSortingOverTime"
    index = index_folder(sim_dir) if index is None else index
    if s is None:
        rows = _detailed_rows(sim_dir, index, baseline, baseline_index, base)
        if len(rows):
            labels = rows.apply(variant_label, axis=1)
            s = float((rows.s[labels != STATIC] if (labels != STATIC).any() else rows.s).max())
    trajectories = adaptive_trajectories(sim_dir, baseline=baseline, base=base, cache_dir=cache_dir, index=index,
                                         baseline_index=baseline_index, n_jobs=n_jobs, s=s, item=item)
    if trajectories is None:
        return None
    data = _over_time(trajectories.runs)
    variants = _ordered(data.variant)
    colours = _colours(variants)
    with figure_style(SCRIPT_RC):
        fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True)
        for k, (ax, (measure, title)) in enumerate(zip(axes.ravel(), TRAJECTORY_PANELS.items())):
            twin = ax.twinx()
            twin.set_label("overlay")
            if s and s > 0:
                ax.axvspan(PRESSURE_START, PRESSURE_END, color="0.85", alpha=0.5, lw=0, zorder=0)
            for variant in variants:
                for target, name, style in ((ax, measure, dict(lw=2, marker="o", ms=2.5)),
                                            (twin, OVERLAY, dict(lw=1, ls="--", alpha=0.6))):
                    part = data[(data.variant == variant) & (data.measure == name)].dropna(subset=["mean"])
                    if part.empty:
                        continue
                    target.plot(part.t, part["mean"], color=colours[variant], label=variant if target is ax else None,
                                **style)
                    if target is ax and part.ci.notna().any():
                        target.fill_between(part.t, part["mean"] - part.ci.fillna(0), part["mean"] + part.ci.fillna(0),
                                            color=colours[variant], alpha=0.18, lw=0)
            ax.set_title(title, fontsize=9)
            if k >= 3:
                ax.set_xlabel("t")
            twin.set_ylim(bottom=0)
            twin.tick_params(labelright=k % 3 == 2, right=k % 3 == 2, labelsize=7)
            twin.grid(False)
            if k % 3 == 2:
                twin.set_ylabel("focal polarization (dashed)", fontsize=8)
            _style(ax)
            twin.spines["top"].set_visible(False)
        axes[0, 0].legend(frameon=False, fontsize=6)
        fig.suptitle(f"Sorting over time at s = {s:g}, detailed runs, mean ± 95 % CI over seeds "
                     "(shaded: the pressure; dashed: focal polarization)", fontsize=9)
        fig.tight_layout()
    return FigureResult(fig, data, _name("adaptive_sorting_over_time", base))

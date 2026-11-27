"""One example run drawn as a network (F7) and the check of the ensemble runs' `unsettled` shortcut.

Both read the **detailed** runs (every step t = 0…200) and are descriptive: no tests.

- `adaptive_example_layouts` (F7): the network of one detailed run at t = 0, 100, 150 and 200, a force-directed layout
  per time point (`layout_positions`, a fixed seed), coloured by focal belief and marked by response type
  (`response_labels`), in the style of the paper's Fig. 2.
- `adaptive_unsettled_validation`: the ensemble CSV has no t = 91–100 beliefs, so an agent is called unsettled there when
  the focal sign of its window mean (the 95.5 row) differs from its sign at t = 100. A detailed run has the true steps, so
  `unsettled_flags` gives both that flag and the true one (any step of the window t = 91-100 whose sign differs from the
  sign at t = 100); the table counts how often they disagree.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection

from ..index import index_folder
from ..output import FigureResult, LatexTable
from ..select import PAPER, Baseline
from ..style import SCRIPT_RC, figure_style
from .extract import _cell_name, _name, _not_applicable, _partners
from .labels import STATIC, _latex_label, _ordered, variant_label
from .measures import CONSENSUS, MISALIGNED, UNSETTLED
from .tables import _table
from .trajectories import WINDOWS, _detailed_rows, _read

LAYOUT_TIMES = (0, 100, 150, 200)  # the time points of F7: the start, just before the pressure, during it, after it
LAYOUT_SEED = 0  # the seed of the force-directed layout of every time point
RESPONSE_MARKERS = {"aligned": "o", "compliant": "^", "resilient": "s", "resistant": "D", "latecompliant": "v"}
LAYOUT_COLUMNS = ("file", "variant", "s", "seed", "t", "id", "pos_x", "pos_y", "x_focal", "response", "strength")


def _window_mean(times, x, window):
    times = np.asarray(times)
    inside = (times >= window[0]) & (times <= window[1])
    if not all((times == t).any() for t in range(window[0], window[1] + 1)):
        raise ValueError(f"the run has no step in the window t = {window[0]}-{window[1]}")
    return x[inside].mean(0)


def response_labels(times, x) -> np.ndarray:
    """Each agent's response type from the focal beliefs `x` (`(steps, agents)`, the steps `times`): the paper's definition.

    Window means of t = 91–100 (before), 141–150 (during) and 191–200 (after); a mean of exactly 0 counts as positive
    (except `latecompliant` needs a positive mean after): `compliant` (− + +), `resilient` (− + −), `resistant`
    (− − −), `latecompliant` (− − +); everything else, the agents that were not misaligned, is `aligned`. The same
    rules as the ensemble output's response dummies. Raises `ValueError` when a window has no step.
    """
    x = np.asarray(x, float)
    before, during, after = (_window_mean(times, x, window) for window in WINDOWS)
    rules = {"compliant": (before < 0) & (during >= 0) & (after >= 0),
             "resilient": (before < 0) & (during >= 0) & (after < 0),
             "resistant": (before < 0) & (during < 0) & (after < 0),
             "latecompliant": (before < 0) & (during < 0) & (after > 0)}
    return np.select(list(rules.values()), list(rules), "aligned")


def unsettled_flags(times, x, window=WINDOWS[0]) -> tuple[np.ndarray, np.ndarray]:
    """Per agent, `(window_flag, true_flag)` of the unsettled test on the `window` (default t = 91–100).

    `window_flag` is what the ensemble extract can see: the focal sign of the window mean differs from the sign at the
    window's end (t = 100). `true_flag` is the test with the real steps: any step of the window (t = 91..100) has a
    focal sign opposite to the sign at the window's end, so an agent that flips and returns inside the window is flagged
    although its endpoints agree. (The window-mean flag implies it: a mean of the opposite sign needs a step of the
    opposite sign. The shortcut can miss, never raise a false alarm.) A belief of exactly 0 has sign 0 and is never
    flagged. Raises `ValueError` when the window has no step.
    """
    x, times = np.asarray(x, float), np.asarray(times)
    mean = _window_mean(times, x, window)
    steps = x[(times >= window[0]) & (times <= window[1])]
    last = x[times == window[1]][0]
    return np.sign(mean) * np.sign(last) < 0, (np.sign(steps) * np.sign(last) < 0).any(0)


def layout_positions(adjacency, seed: int = LAYOUT_SEED) -> np.ndarray:
    """A force-directed (Fruchterman–Reingold) layout of the weighted network, `(agents, 2)`, reproducible for a `seed`.

    The start positions are drawn from the seed alone, so the layouts of one run at different times start alike. An
    empty network (no agents or no ties) gives finite positions too.
    """
    a = np.asarray(adjacency, float)
    if len(a) == 0:
        return np.zeros((0, 2))
    graph = nx.from_numpy_array(a)
    positions = nx.spring_layout(graph, weight="weight", seed=seed)
    return np.array([positions[i] for i in range(len(a))], float)


def _choose(rows: pd.DataFrame, variant, seed, s):
    """The detailed run F7 draws: the `variant` / `seed` / pressure `s` asked for, else the default (see `adaptive_example_layouts`)."""
    labels = rows.apply(variant_label, axis=1)
    rows = rows.assign(variant=labels.to_numpy())
    if variant is None:
        adaptive = rows[rows.variant != STATIC]
        pool = adaptive if len(adaptive) else rows
        variant = _ordered(pool.variant)[0]
    rows = rows[rows.variant == variant]
    if s is None and len(rows):
        s = rows.s.max()
    rows = rows[np.isclose(rows.s.to_numpy(float), -1 if s is None else float(s), rtol=0, atol=1e-9)]
    if seed is not None:
        rows = rows[rows.seed == seed]
    elif len(rows):
        rows = rows[rows.seed == rows.seed.min()]
    return variant, rows


def adaptive_example_layouts(sim_dir, *, baseline=None, base: Baseline = PAPER, cache_dir=None, index=None,
                             baseline_index=None, hsoc="sum", n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED,
                             s=None, variant=None, seed=None, layout_seed=LAYOUT_SEED) -> FigureResult | None:
    """The network of one detailed run at t = 0, 100, 150 and 200 (F7), coloured by focal belief, marked by response type.

    Four panels, a force-directed layout per time point (`layout_positions` with `layout_seed`, so the same figure on
    every call), ties drawn with a width and opacity proportional to their weight (against the run's largest weight),
    agents coloured by their focal belief (blue negative, red positive) and marked by their response type in the paper's
    sense (`response_labels`, fixed per agent over the four panels: circle aligned, triangle up compliant, square
    resilient, diamond resistant, triangle down latecompliant). Descriptive, an illustration.

    **The run.** `variant` (a `variant_label`, `static` allowed), `s` and `seed` choose it among the detailed runs of
    `sim_dir` and the baseline folder in the base's setup and BN cell. The default is deterministic: the first adaptive
    variant in the variants' order (`homophilic` before `strength` before `split`, a null after its rule; `static` if
    there is nothing else), at its highest pressure, its lowest seed. A static run's network is its adaptive partner's
    (`static_adjacency`). `None`, with a `FigureNotApplicable`, when there is no detailed run or none matches.
    `cache_dir`, `hsoc`, `n_jobs`, `consensus` and `unsettled` have no effect here (the signature is the adaptive items').
    `data` has a row per time point and agent: `file`, `variant`, `s`, `seed`, `t`, `id`, `pos_x`, `pos_y`, `x_focal`,
    `response`, `strength`. The name is `adaptive_example_layouts` plus the base suffix.
    """
    item = "adaptiveExampleLayouts"
    index = index_folder(sim_dir) if index is None else index
    rows = _detailed_rows(sim_dir, index, baseline, baseline_index, base, s)
    if len(rows) == 0:
        where = "" if s is None else f" at pressure s = {s:g}"
        _not_applicable(item, f"no detailed runs (sim_dir/detailed, every step) of the base setup{where} in {sim_dir}"
                        + ("" if baseline is None else f" or {baseline}"))
        return None
    chosen, rows = _choose(rows, variant, seed, s)
    if len(rows) == 0:
        _not_applicable(item, f"no detailed run of variant {chosen!r}"
                        + ("" if seed is None else f", seed {seed}") + ("" if s is None else f" at s = {s:g}")
                        + " in the base setup")
        return None
    row = rows.iloc[0].to_dict()
    times, x, _, _, _, ids, adjacency = _read(row, _partners(index))
    try:
        response = response_labels(times, x)
        steps = [int(np.flatnonzero(times == t)[0]) for t in LAYOUT_TIMES]
    except (ValueError, IndexError) as error:
        _not_applicable(item, f"{Path(row['path']).name} lacks steps the figure needs ({error})")
        return None
    frames, positions = [], []
    for t, k in zip(LAYOUT_TIMES, steps):
        position = layout_positions(adjacency[k], layout_seed)
        positions.append(position)
        frames.append(pd.DataFrame({
            "file": Path(row["path"]).name, "variant": chosen, "s": row["s"], "seed": row["seed"], "t": t, "id": ids,
            "pos_x": position[:, 0], "pos_y": position[:, 1], "x_focal": x[k], "response": response,
            "strength": adjacency[k].sum(1)}))
    data = pd.concat(frames, ignore_index=True)[list(LAYOUT_COLUMNS)]
    largest = max(float(adjacency[k].max()) for k in steps) or 1.0
    with figure_style(SCRIPT_RC):
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
        for ax, t, k, position in zip(axes, LAYOUT_TIMES, steps, positions):
            ax.set_label("layout")
            i, j = np.nonzero(np.triu(adjacency[k], 1))
            weight = adjacency[k][i, j] / largest
            ax.add_collection(LineCollection(np.stack([position[i], position[j]], axis=1), colors="0.35",
                                             linewidths=0.2 + 1.6 * weight, alpha=0.5, zorder=1))
            for name, marker in RESPONSE_MARKERS.items():
                chosen_agents = response == name
                if chosen_agents.any():
                    shown = ax.scatter(position[chosen_agents, 0], position[chosen_agents, 1], c=x[k][chosen_agents],
                                       cmap="coolwarm", vmin=-1, vmax=1, marker=marker, s=34, edgecolors="0.15",
                                       linewidths=0.5, zorder=2, label=name)
            ax.set_title(f"t = {t}", fontsize=9)
            ax.set_aspect("equal")
            ax.margins(0.08)
            ax.axis("off")
        handles = [plt.Line2D([], [], marker=m, ls="", mfc="0.8", mec="0.15", label=n)
                   for n, m in RESPONSE_MARKERS.items() if (response == n).any()]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8)
        bar = fig.colorbar(shown, ax=list(axes), fraction=0.015, pad=0.01)
        bar.set_label("focal belief")
        fig.suptitle(f"{chosen} at s = {row['s']:g}, seed {row['seed']}: the network at four time points", fontsize=9)
    return FigureResult(fig, data, _name("adaptive_example_layouts", base))


VALIDATION_COUNTS = ("both", "window_only", "true_only", "neither")


def _validation_row(row) -> dict:
    """One detailed run's counts: per agent, whether the window-mean flag and the true flag are set; per run, whether
    either flags the run (see `adaptive_unsettled_validation`)."""
    frame = pd.read_csv(row["path"], usecols=["t", "id", "x_focal"]).sort_values(["t", "id"], kind="stable")
    times = np.sort(frame.t.unique())
    x = frame.x_focal.to_numpy(float).reshape(len(times), -1)
    window, true = unsettled_flags(times, x)
    return dict(file=Path(row["path"]).name, variant=variant_label(row), cell=_cell_name(pd.Series(row)), s=row["s"],
                seed=row["seed"], agents=x.shape[1], both=int((window & true).sum()),
                window_only=int((window & ~true).sum()), true_only=int((~window & true).sum()),
                neither=int((~window & ~true).sum()), n_window=int(window.sum()), n_true=int(true.sum()))


def adaptive_unsettled_validation(sim_dir, *, baseline=None, base: Baseline = PAPER, cache_dir=None, index=None,
                                  baseline_index=None, hsoc="sum", n_jobs=1, consensus=CONSENSUS,
                                  unsettled=UNSETTLED, s=None) -> LatexTable | None:
    """How often the ensemble runs' `unsettled` shortcut disagrees with the flag from the true t = 91–100 beliefs.

    An ensemble CSV has no t = 91–100 beliefs, only the window mean, so its extract flags an agent when the focal sign of
    the window mean differs from the sign at t = 100. A detailed run has every step: the table compares that
    **window-mean flag** with the **true flag** (any step of t = 91-100 with a focal sign opposite to the sign at t = 100,
    the test the shortcut stands for) on the detailed runs of `sim_dir` and the baseline folder in the base's setup and BN cell (`s` keeps one
    pressure; pressure only acts from t = 101, so every pressure of a seed gives the same counts). Per (variant, cell)
    `data` has `runs`, `agents` and the agents in each of `both` flags, `window_only` (the shortcut's false alarm),
    `true_only` (what it misses) and `neither` (these four add up to `agents`), `disagree` (`window_only` +
    `true_only`) and `disagree_share`; and the same per run: a run is flagged by a source when at least `unsettled`
    agents are (default 1, as `flag_runs`): `runs_both`, `runs_window_only`, `runs_true_only`, `runs_neither`, with
    `runs_window_flagged` and `runs_true_flagged`. `None`, with a `FigureNotApplicable`, without detailed runs. `cache_dir`,
    `hsoc`, `n_jobs` and `consensus` have no effect. The name is `adaptive_unsettled_validation` plus the base suffix.
    """
    item = "adaptiveUnsettledValidation"
    index = index_folder(sim_dir) if index is None else index
    rows = _detailed_rows(sim_dir, index, baseline, baseline_index, base, s)
    if len(rows) == 0:
        where = "" if s is None else f" at pressure s = {s:g}"
        _not_applicable(item, f"no detailed runs (sim_dir/detailed, every step) of the base setup{where} in {sim_dir}"
                        + ("" if baseline is None else f" or {baseline}"))
        return None
    runs = pd.DataFrame([_validation_row(row) for row in rows.to_dict("records")])
    window_run, true_run = runs.n_window >= unsettled, runs.n_true >= unsettled
    runs = runs.assign(runs=1, runs_both=window_run & true_run, runs_window_only=window_run & ~true_run,
                       runs_true_only=~window_run & true_run, runs_neither=~window_run & ~true_run)
    counted = ["runs", "agents", *VALIDATION_COUNTS, "runs_both", "runs_window_only", "runs_true_only", "runs_neither"]
    data = runs.groupby(["variant", "cell"], sort=False)[counted].sum().reset_index()
    data["disagree"] = data.window_only + data.true_only
    data["disagree_share"] = data.disagree / data.agents
    data["runs_window_flagged"] = data.runs_both + data.runs_window_only
    data["runs_true_flagged"] = data.runs_both + data.runs_true_only
    order = {v: i for i, v in enumerate(_ordered(data.variant))}
    data = data.sort_values(["variant", "cell"], key=lambda c: c.map(order) if c.name == "variant" else c,
                            kind="stable").reset_index(drop=True)
    lines = ["\\begin{table}[ht]", "\\centering",
             "\\caption{Agents flagged unsettled by the window mean against the true $t = 91$ to $100$ beliefs "
             "(detailed runs)}", "\\begin{tabular}{llrrrrrrr}", "\\toprule",
             "variant & cell & agents & both & window only & true only & neither & disagree & runs flagged (window / true) \\\\",
             "\\midrule"]
    for r in data.to_dict("records"):
        lines.append(f"{_latex_label(r['variant'])} & {r['cell']} & {r['agents']} & {r['both']} & {r['window_only']} & "
                     f"{r['true_only']} & {r['neither']} & {100 * r['disagree_share']:.2f}\\,\\% & "
                     f"{r['runs_window_flagged']} / {r['runs_true_flagged']} of {r['runs']} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return _table("\n".join(lines), _name("adaptive_unsettled_validation", base), data)

# Analysis Package (`anb.analysis`)

`anb.analysis` makes the paper's figures and tables from **whatever runs a folder holds**. It finds runs by
parameter, not by a hard-coded filename. Each figure and table is its own function, and `make_all` runs all of
them. A figure whose runs are missing is skipped with a warning. The old `analyse_*.py` scripts
([analysis.md](analysis.md)) stay unchanged as the reference. Unlike them, the package doesn't need an exact
set of files: it uses every seed it finds, names the missing runs in a warning, and finds M/N/τ and network variants
by parameter.

## Quick start

```python
from anb.analysis import make_all, fig3, Baseline, save_table, table3

report = make_all("simOut_old_model", "figs")                     # every applicable figure + table, PNG only
report = make_all("simOut_old_model", "figs", formats=("png", "pdf"), figs=["fig4", "fig6"])

res = fig3("simOut_old_model", seeds=range(20))                    # FigureResult, nothing saved yet
res.figure                                                         # matplotlib Figure
res.data                                                           # the plotted numbers
res.save("figs", formats=("png", "pdf"))

fig3("simOut_new_model", base=Baseline(link_prob=0.2))             # → fig3_responseFrequencies_link_prob0.20
save_table(table3("simOut_old_model", s=4), "figs")                # → figs/tables/table3_s4.tex
```

```bash
python -m anb.analysis simOut_old_model figs --figs fig3,fig4 --formats png,pdf [--strict]
python -m anb.analysis simOut_new_model figs_p02 --base link_prob=0.2 --mus 0 --no-tables
```

[`notebooks/analysis.ipynb`](../notebooks/analysis.ipynb) runs the package figure by figure and then `make_all`. Set
`SIM_DIR`, `OUT_DIR`, `BASE` and `FORMATS` in its cell tagged `parameters`, right after the imports.
`tests/test_notebook.py` runs it on the synthetic test folder.

The [reference](#reference) at the end lists every function's signature.

## How runs are found

`index_folder(sim_dir)` parses every CSV name in `sim_dir/` and `sim_dir/detailed/` with the inverse of
`anb.io.legacy_filename` into one row of parameters:

- `link_prob, init_w, beta, rho, eps, mu, fixedBNat100, s, seed`;
- `lam, n_events, M, N, tau`;
- `detailed`;
- in a folder with adaptive-network runs only: `phi, d, sigma, K, q, budget, null, w_min, discovery,
  rewire_until, tolerance, floor, cost`, appended after `path`. They are cell dimensions like the others. Runs without the adaptive
  suffixes (static networks, or φ = 0) have `phi = 0`, the defaults and `rewire_until = -1` (no gate).

Names are lossless (see "File names are lossless" in [running-simulations.md](running-simulations.md)): μ = 0.0005 is
`mu0.0005` and is read back exactly, and `rho0.33` is read as exactly 1/3.

When a suffix is absent, the default applies: M = 10, N = 100, τ = 1, λ = 0, one event. Files the parser
doesn't recognise are left out, with one warning.

A figure takes a **base config**, `Baseline(...)`, a frozen dataclass:

- The default is the paper's adaptive baseline: `link_prob 0.1, beta 3, rho 0.33, init_w 0.2, eps 1, mu 0,
  fixedBNat100 False, lam 0, n_events 1, M 10, N 100, tau 1`.
- The figure uses only runs that match the base, plus whatever the figure varies itself (pressure, seed, μ, BN
  config).
- Figures that compare BN configs derive the four paper configs from the base by replacing
  `(init_w, eps, mu, fixedBNat100)`:

| Config | `init_w` | `eps` | `mu` | `fixedBNat100` |
|--------|----------|-------|------|----------------|
| static ($\omega_0=0.2$) | 0.2 | 0 | 0 | False |
| static ($\omega_0=0.8$) | 0.8 | 0 | 0 | False |
| adaptive→static | 0.2 | 1 | 0 | True |
| adaptive | 0.2 | 1 | 0 | False |

M and N are read from each CSV (belief columns `"0"…"M-1"`, distinct `id`s), so every figure works for other
M, N and τ. The time structure is fixed: T = 200, pressure at t = 101–150, windows 95.5 / 145.5 / 195.5.

The package writes the `_M{M:.2f}`, `_N{N:.2f}` and `_tau{tau:.2f}` suffixes only when the value differs from
10 / 100 / 1. They go right after `seed…`. Baseline names are unchanged.

Adaptive-network runs (φ > 0) add `_phi{.2f}_d{.2f}_sig{.2f}_K{int}_q{.2f}` after all the other suffixes (after
`_lambda…`, before `_detailed`), then `_budget` for `budget="strength"` and `_null` for `null=True`. `w_min`,
`discovery`, `rewire_until`, `tolerance`, `floor` and `cost` add `_wmin{.3f}`, `_dense`, `_rewire{int}`, `_tol{.2f}`,
`_floor{.2f}` and `_cost{.3f}` only when they differ from their defaults (0.01, `"sampled"`, none, none, 0, 0). With
φ = 0, or a static network, no suffix is written. `Baseline` has the same
fields (`phi=0.0` by default, which selects the static runs; `tolerance=None` is no tolerance), so a base with the
defaults of `tolerance`, `floor` and `cost` selects only the runs that have them, never a pooled cell, so `runs(index, Baseline(phi=0.05, budget="strength"))`
finds one adaptive cell, and every existing figure takes its `base` to compare per φ without new code. For a
static base only `phi = 0` is matched.

## Applicability and warnings

- **`FigureNotApplicable`** (a `UserWarning`): a structural requirement is missing. The function returns
  `None`, and the message names the missing cells.
- **`FewSeedsWarning`** (a `UserWarning`): a required cell has fewer seeds than the paper used. The figure is
  still made. With fewer than `min_seeds` (default 1), the figure is not applicable.
- If a figure needs a fixed grid (configs, pressure panels), every cell of the grid must be there. Fig. A8 is the
  exception: it needs its base cells, and a sensitivity row with a variant missing is left out of the grid with a
  **`MissingLevelsWarning`** naming the missing cells (not applicable if no row is complete). For a non-paper base,
  a variant equal to the base is dropped, and a variant shown at the base's value in its row (N = 50, p = 0.2 for a
  base of N = 50, p = 0.1) is dropped with a `MissingLevelsWarning` naming it, so it isn't pooled with the base's runs.
- Pressure levels inside a panel (an x-axis, bars) use the paper's levels that exist. The missing ones get a
  **`MissingLevelsWarning`** (a `UserWarning`), and if none exist, the figure is not applicable. For Fig. 3 and
  the polarisation summary a level counts only if all four configs have it.

A model fit inside a figure that fails (an empty group, a perfect separation, no convergence) gives a **`FitWarning`**
(a `UserWarning`), and only that estimate is left out (Fig. 4's dots for one contrast × s).

Default example agents that are missing, or that don't have the intended response type, are replaced by a
seeded random agent of that type, with an `ExampleAgentFallback` warning (also a `UserWarning`).

| Item | Needs (on top of the base) | Paper seeds | Kwargs (defaults) |
|------|----------------------------|-------------|-------------------|
| `fig2` (Fig. 2, A1, A2) | detailed run, BN config, `s`, `seed` | 1 | `config="adaptive"`, `seed=2`, `s=4`, `agents=(61, 79)` |
| `fig3` | ensemble: all 4 configs × s > 0 levels, plus a detailed adaptive run for panel A | 100 (old script: 20) | `seeds=None`, `example_seed=1`, `example_s=4`, `example_agents=None` (resistant 4, resilient 53, compliant 16), `denominator` (the four types incl. `latecompliant`) |
| `polarisation_summary` | ensemble: all 4 configs × s ≥ 0 levels | 100 (old script: 20) | `seeds=None` |
| `figA3` | detailed adaptive run for each s ∈ {0, 1, 2, 4, 8, 16} | 1 | `seed=1`, `rng_seed=14` |
| `fig4` (Fig. 4, A5, A6) | ensemble at `mu` (replacing the base's μ): s ∈ {1, 2, 4, 8, 16} for μ = 0, s = 4 for μ > 0 | 100 | `mu=0.0`, `pressures=None` (paper rule), `contrast2_pressures=(1, 2, 4)`, `seeds=None` |
| `fig5` | ensemble at `mu` (replacing the base's μ): `s` and the s = 0 reference | 100 | `mu=0.0`, `s=4`, `seeds=None` |
| `figA4` | ensemble at `mu` (replacing the base's μ): s = 0 (μ = 0) or s = 4 (μ > 0) | 100 | `mu=0.0`, `seeds=None` |
| `fig6` | ensemble at each μ (replacing the base's μ), s = 4: at least two of `mus`, plus the run `example_seed` at both `example_mus` (which must be among the `mus` plotted, i.e. left after `seeds`/`min_seeds`) | 100 | `mus=None` (the paper's 11 that exist, missing ones warned about), `example_seed=1`, `example_mus=(0.005, 0.2)`, `agent_rng_seed=42`, `denominator` (compliant, resilient, resistant: no `latecompliant`), `seeds=None` |
| `figA7` | ensemble at each μ (replacing the base's μ): the run `seed` at `s` for every listed μ | 1 | `seed=99`, `s=4`, `mus=(0, 0.005, 0.2)` |
| `figA8` | ensemble s = 4: the base of staticlow, statichigh and adaptive (those the rows use), plus each complete OFAT row: M ∈ {5, 15}, N ∈ {50, 200} with p = 10/N, β ∈ {1.5, 6}, p ∈ {0.05, 0.2}, τ ∈ {2, 10} for the three configs, ε ∈ {0.5, 2} and ω₀ ∈ {0.1, 0.4} for adaptive | 100 | `rows=None` (all, in that order), `seeds=None` |
| `table3` (Table 3, A1–A4) | ensemble at `mu` (replacing the base's μ) and `s` | 100 | `s` (required, > 0), `mu=0.0`, `seeds=None` |
| `tableA5` | ensemble at `mu` (replacing the base's μ): s = 4 and the s = 0 reference | 100 | `mu=0.0`, `seeds=None` |
| `tableA6`, `tableA7` | as `fig4`; `tableA7` only at the pressures in `contrast2_pressures` | 100 | `mu=0.0`, `pressures=None` (paper rule), `seeds=None`; `tableA7` also `contrast2_pressures=(1, 2, 4)` |
| `greedy_uncorrelated_subset` | as `figA4` | 100 | `mu=0.0`, `metrics` (the old nine candidates), `n=None` (all), `seeds=None` |


## Output

A figure function returns a `FigureResult` with:

- `figure`: the matplotlib Figure;
- `data`: a tidy DataFrame of every plotted number;
- `name`: the file stem.

Figure functions never save or print anything. Pass one `Loader()` to several figure functions (`loader=`) to
keep each CSV in memory, and a ready `index_folder(...)` (`index=`) to skip rescanning the folder. A loader holds one
frame per CSV and cuts later requests from it; a request for rows or columns it doesn't hold reads the CSV again,
for both (`Loader(whole=True)` reads everything the figures use at once, see `make_all`).

`result.save(out_dir, formats=("png",))` creates `out_dir` and writes PNG at 600 dpi, plus a PDF if `"pdf"` is in
`formats`.

Names are the old scripts' names (`fig2_adaptive_t100`, `fig3_responseFrequencies`, `fig4_mu0.0`,
`fig5_metricChange_mu0.0`, `fig6_socialAdaptation`, `AppendixFig_…`, e.g. `AppendixFig_ofat` for Fig. A8). A base
that differs from the paper's baseline appends the differing fields as legacy tokens (`_link_prob0.20`, `_M15.00`),
so variants don't overwrite the paper figures. `fig5` at an `s` other than 4 appends `_s{s}`.

A table function returns its LaTeX as a `LatexTable`, a `str` that also carries the file stem in `.name`, and
prints nothing. `save_table(latex, out_dir, name=None)` writes it to `out_dir/tables/<name>.tex` (creating the
folder) and returns the path; `name` defaults to the table's own, and a plain string needs one. The names are
`table3_s{s}`, `tableA5_metricChange`, `tableA6_logit_rRC` and `tableA7_logit_Rr`, each plus `_mu{mu}` for μ > 0
and the base suffix (as for Fig. A4). The content and layout are the old script's stdout:

- `table3`: a comment block (window, `s_ext`), the column header, one row of mean ± sd per metric (one decimal for
  |mean| > 10, two otherwise) for compliant, resilient and resistant agents in the before window, and the
  proportions of the three types among them. A type without agents gets blank cells and 0.0 %.
- `tableA5`: per metric the three types at the three windows, then the s = 0 reference (every agent) at the three
  windows, and the proportions. The column header is a LaTeX comment, as before.
- `tableA6` / `tableA7`: a full `table` environment with one row per pressure: N, the proportions of group 1 /
  group 0, McFadden and Tjur R², and the LR χ² and p (`<0.001` below 0.001) of `logit_fit`. A fit that fails warns
  (`FitWarning`) and its row is left out.

Tables 3 and A5 are row fragments (no `tabular` environment), as the old output was.

## `make_all` and the CLI

```python
make_all(sim_dir, out_dir, *, base=PAPER, formats=("png",), figs=None, tables=True, mus=(0.0, 0.005, 0.05),
         min_seeds=1, strict=False, loader=None, index=None, baseline=None, hsoc="sum",
         n_jobs=1) -> dict[str, list[Path] | str]
```

It indexes `sim_dir` once and attempts, for `base`, in this order:

- `fig2` for the adaptive, static-low and static-high configs (Fig. 2, A1, A2), `fig3`, `figA3`;
- `fig4`, `fig5` and `figA4` for each μ in `mus`;
- `fig6`, `figA7`, `figA8`;
- with `tables`: for each μ in `mus`, `table3` for each s > 0 that has runs of the base at that μ (one with fewer
  than `min_seeds` is skipped, with that reason), then `tableA5`, `tableA6`, `tableA7`;
- the [adaptive analysis](#adaptive-network-analysis), when `baseline` is given or `sim_dir` has adaptive-network runs:
  `adaptiveResponses`, `adaptivePull`, `adaptiveArchetypes`, `adaptiveHysteresis`, `adaptiveCoherence`, `adaptiveFeedback`, `adaptiveMinorities`, `adaptiveSortingOverTime` and `adaptiveExampleLayouts` after the paper's figures, `adaptiveState`, `adaptiveResponseTable` and `adaptiveUnsettledValidation` (with
  `tables`) after its tables. Without a `baseline` folder they are skipped (`FigureNotApplicable`); a folder of
  the paper's runs only gets no adaptive items at all.

Each item gets the defaults of its function (plus `min_seeds` where it takes one). Figures are saved in `formats`
(then closed), tables to `out_dir/tables/`. The report maps each item's **key** to what happened:

- the saved paths;
- `"skipped: <reason>"`, the reason being the item's `FigureNotApplicable` message(s);
- `"error: <type>: <message>"` for an unexpected exception. It is warned about with its traceback (a
  **`FigureFailed`** `UserWarning`) and the other items still run. With `strict=True` it is raised instead.

A key is the function name plus the arguments that tell the attempts apart: `fig2 config=staticlow`,
`fig4 mu=0.005`, `table3 s=4 mu=0.0`, `fig3`. `figs` takes function names (`["fig4", "table3"]`) or keys
(`["fig4 mu=0.005"]`) to restrict the run; an unknown one is a `ValueError`. The warnings the items emit are
recorded for the report and emitted again, through your filters. The report is printed as a summary (one line per
item, paths relative to `out_dir`); `format_report(report, out_dir=None)` gives that text.

All items share one `Loader(whole=True)`: the first request of a CSV reads all its columns (ensemble runs at the
rows the figures use, t = 95.5 / 100 / 145.5 / 195.5; detailed runs whole), and later requests are cut from it, so
each CSV is read from disk once (`loader.reads` counts the reads per path). On `simOut_old_model` that's 4107 of
its 8412 CSVs, held at once: the run takes about 50 s and peaks at about 2.7 GB (the median of seven runs; the peak
varies from 2.1 to 3.9 GB between runs). `make_all(..., loader=Loader())`
holds only the rows and columns asked for (about 0.9 GB at the peak) but reads about 700 CSVs twice, when a later
figure asks for more of them, in about the same time. Pass your own `loader=` / `index=` to share them with other
calls. `tests/test_old_vs_new_make_all.py` (slow) runs it on `simOut_old_model` and checks that every paper figure and
table is written, and that only Fig. A1/A2 (no detailed static runs) and Fig. A8 (no sensitivity runs) are skipped.

`python -m anb.analysis SIM_DIR OUT_DIR` wraps `make_all` and prints the report. It exits with 1 if an item failed.

| Option | `make_all` argument |
|--------|---------------------|
| `--figs fig3,fig4` | `figs` (comma-separated names or keys) |
| `--formats png,pdf` | `formats` (default `png`) |
| `--mus 0,0.005` | `mus` (default `0.0,0.005,0.05`) |
| `--min-seeds N` | `min_seeds` (default 1) |
| `--base FIELD=VALUE …` | `base`: the `Baseline` fields that differ from the paper's, e.g. `--base link_prob=0.2 M=15` |
| `--baseline FOLDER` | `baseline`: the static runs for the adaptive items (they are skipped without it) |
| `--hsoc {sum,mean}` | `hsoc`: kept for compatibility; static runs get their network from `static_adjacency`, so it has no effect |
| `--jobs N` | `n_jobs`: workers reading the adaptive runs (default 1) |
| `--no-tables` | `tables=False` |
| `--strict` | `strict=True` |

## Adaptive network analysis

`anb.analysis.adaptive` (exported from `anb.analysis`) analyses a sweep of `AdaptiveNetwork` runs (`phi > 0`, each
with its `.npz` of adjacency snapshots) against a **baseline** folder of static runs of the same setup. It replaces the
loose scripts it grew from (deleted). Background and results: [adaptive-network-analysis.md](adaptive-network-analysis.md).

`anb/analysis/adaptive/` is a subpackage that re-exports every name from its `__init__`, so imports stay
`from anb.analysis.adaptive import ...`. Import order: `labels` (variant names and order) → `measures` (belief and
network statistics, `flag_runs`) → `extract` (`extract`, the cache, `adaptive_runs`) → `stats` (`compare`,
`default_comparisons`, per-run summaries) → `figures` and `tables`. `extract` and `_extract_run` are looked up on the
package when called, so a patch of `anb.analysis.adaptive.extract` takes effect.

```bash
python -m anb.analysis simOut_dynamic_model figs --baseline simOut_new_model --jobs 8 --figs adaptiveResponses,adaptivePull,adaptiveArchetypes,adaptiveHysteresis,adaptiveCoherence,adaptiveFeedback,adaptiveMinorities,adaptiveSortingOverTime,adaptiveExampleLayouts,adaptiveState,adaptiveResponseTable,adaptiveUnsettledValidation
```

- **Variants** are named from the parameters, `variant_label(row)`: `static` (φ = 0 or no adaptive columns), then the
  rule `homophilic` (no budget), `strength` or `split`, then the non-default settings joined with `·`: `tol{θ}`,
  `floor{f}`, `cost{c}`, then `phi`, `d`, `sig`, `K`, `q`, `wmin`, `dense`, `rewire{t}` when they differ from
  `ADAPTIVE_DEFAULTS`, then `null` (the permutation null): `split·tol0.3·null`. `tolerance`, `floor` and `cost` are read
  with their defaults when an index lacks the columns. New rules need no code change.
- **`extract(sim_dir)`** reads every ensemble run once: a row per run (`runs`) and a row per **agent** (`agents`, so
  runs × N rows), see the reference. Belief statistics are at t = 0 / 100 / 200 and network statistics from the
  snapshots at t = 0 / 1 / 100 / 200. Each agent has its paper response type `resp` (`compliant`, `resilient`,
  `resistant`, `latecompliant`, classified once from the t = 95.5 window means, misaligned agents only) or `aligned`,
  the t = 100 columns `field100`, `cross_share100`, `Hpersfoc100`, and at t = 100 / 150 / 200 the columns `x`, `strength`,
  `homophily`, `isolated`, `frustration`, `frustration_w` and `Hpers` + the time (`homophily150`, …). Network
  position comes from the snapshot of that time; beliefs, belief-network edges and `Hpers` from the CSV row t = 100 /
  t = 200, and for t = 150 from the window mean of t = 141–150 (the only rows the ensemble CSV holds there), so the
  t = 150 camps and frustration are those of the window mean. The definitions are in
  [adaptive-network-analysis.md](adaptive-network-analysis.md#measures-of-the-all-agent-extract). `adaptive_runs` adds
  `cell` and `frustration_tertile100` / `Hpers_tertile100` (`low` / `mid` / `high`, the thirds within each (variant, cell)
  at t = 100) to the agent frame. Static runs have no snapshots, so their network (constant over time) is
  `static_adjacency` of `anb.analysis.adaptive.static_network`: the t = 0 snapshot of an adaptive run of the same seed
  and parameters (`adaptive_index`, the adaptive folder's index, which `adaptive_runs` passes), else rebuilt from the
  seed, and checked against the run's `n_nbs` (`NetworkMismatch`); see `docu/adaptive-network-analysis.md`. Their
  measures are the adaptive runs'. `hsoc` is kept for compatibility and has no effect. `n_jobs` reads in parallel (joblib, I/O-bound).
- **The cache.** With `cache_dir` (`make_all` uses `out_dir/cache/`), a folder's extract is one pickle, keyed by the
  folder and a fingerprint of the names, sizes and mtimes of its CSVs and `.npz` files, `hsoc` and the extract's
  `CACHE_VERSION` (now 4: every agent, the t = 100 / 150 / 200 measures, the run frame's sorting measures), so a cache of an older version is never reused. It is reused
  while that is unchanged and replaced when a file changes.
- **`adaptive_runs(sim_dir, baseline=...)`** joins both folders, keeps the runs of `base`'s setup (`link_prob`,
  `beta`, `rho`, `lam`, `n_events`, `M`, `N`, `tau`; the BN cell, the pressure and the adaptive parameters stay
  free) and adds the flags and shares of `flag_runs` and `cell` (the BN config's name). It gives `None` with a
  `FigureNotApplicable` without a baseline folder, without adaptive runs in `sim_dir` or without static ones in the
  baseline, and when the base's BN cell has no adaptive-network or no static runs. A folder given as both `sim_dir`
  and `baseline` counts its runs once. The output names carry the base's suffix including the BN cell fields. The items below take its keyword arguments.
- **Consensus and unsettled runs.** A run is in `consensus` when its focal majority share at t = 100 is at least
  `consensus` (default 0.95). It is `unsettled` when at least `unsettled` (default 1) agents' focal sign differs
  between the window mean at t = 95.5 and t = 100 (`unsettled_agents`). *The ensemble CSVs don't store t = 91–100*:
  they hold t = 0, 100, 200 and the window means, so the spec's t = 91 against t = 100 comparison uses the mean of
  t = 91–100 as its first point, and a change the mean doesn't show is missed. (The `.npz` has the adjacency at
  t = 91–100, but not the beliefs; detailed runs aren't read.) The response shares (`compliant_sh`, `resilient_sh`,
  `resistant_sh`, `changed_sh`) are NaN for these runs and for runs without a misaligned agent, so they are the means
  of the remaining runs; the response table counts all three next to them.
- **`compare(a, b, column)`** is Mann–Whitney (two-sided) per group of `by` (default `cell`, `s`), with Cliff's
  δ = 2U/(n_a n_b) − 1 (positive when `a` is larger) and Holm's correction over the groups. **`default_comparisons`**
  runs it for each variant against `static`, each rule against its matched `·null`, and each `split` rule against
  `strength`, on the response shares (s ≥ 1) and the cross-camp share, consensus and extremity at t = 100.
- **Items** (all return `None` with a `FigureNotApplicable` as `adaptive_runs` does; the name is followed by the base
  suffix): `adaptive_state` (`adaptive_state.tex`, the state at t = 100 of the base cell at each variant's own lowest pressure:
  cross-camp weight share, strength, density, components, assortativity, extremity, consensus, H_soc, maximum
  weight; mean ± sd per variant), `adaptive_response_table` (`adaptive_responses_table.tex`: per variant and
  s > 0 the runs, consensus runs, unsettled runs, runs used and the mean shares), `adaptive_responses` (the
  three shares over s with 95 % intervals) and `adaptive_pull` (the social pull at t = 100 of the misaligned agents,
  and the cross-camp share) and `adaptive_archetypes` (F2: where each response type, and the aligned agents, sit in the
  network at t = 100: local homophily, strength, `Hpers` and belief-network frustration, one panel per measure, per-run
  means over the agents of a type, mean ± 95 % CI over runs per variant; at each variant's lowest pressure above 0, all
  runs of the base cell, flagged ones included; `data` is long with `variant`, `cell`, `file`, `s`, `seed`, `resp`,
  `measure`, `value`, `n_agents`, `consensus`, `unsettled`; `adaptive_pull` shows only the misaligned agents). The
  tests of F2 are `archetype_comparisons(result.data)` of `anb.analysis.adaptive`: `compare` (Mann–Whitney on one number
  per run, Cliff's δ, Holm over the response types of a pair and measure) for each variant against `static`, each rule against
  its null and `split` against `strength`; a type with fewer than 5 runs in a variant is not tested. `adaptive_hysteresis` (F5: does the pressure leave a lasting rewiring? The cross-camp share, assortativity, Leiden
  modularity, NMI against the camps, both tie similarities minus their shuffle null and the relative change
  ‖A₂₀₀ − A₁₀₀‖ / ‖A₁₀₀‖ at t = 100, 150 and 200, one line per variant at its highest pressure, dashed for the control
  variants whose label has the token `rewire100`; `data` is long with `variant`, `cell`, `file`, `s`, `seed`, `measure`, `t`,
  `value`, `consensus`, `unsettled` for every pressure above 0 of the base cell. It is skipped, with a `FigureNotApplicable`,
  when the base cell has no `rewire_until` = 100 runs. The tests are `hysteresis_comparisons(result.data)`: `compare`
  (Mann–Whitney on one number per run, Cliff's δ, Holm over the cells, pressures and times of a pair and measure) of each
  variant against its `·rewire100` control). The measures are defined in
  [adaptive-network-analysis.md](adaptive-network-analysis.md#run-level-sorting-measures-and-f5-hysteresis).
  `adaptive_coherence` (F3: do coherent agents resist because they sit in homogeneous clusters? Per variant, the local
  homophily and the share of the misaligned agents that is resistant along the frustration tertile at t = 100; per run, at
  each variant's lowest pressure above 0; `data` is long with `tertile`, `measure`, `value`, `n_agents`, `n_misaligned`;
  tests `coherence_comparisons(result.data)`: low against high tertile per variant, Holm over the variants),
  `adaptive_feedback` (F4: does the network amplify or punish a response? The change of the own-camp tie share from t = 100
  to 150 per response type, each variant against its `·rewire100` control; `data` is long with `resp`, `value`, `n_agents`
  for every pressure above 0; tests `feedback_comparisons(result.data)`; skipped, with a `FigureNotApplicable`, without
  `rewire_until` = 100 runs) and `adaptive_minorities` (F6: are minorities pushed out or converted? Agents with local
  homophily below 0.5 at t = 100: relative strength change, isolation and conversion by t = 150 and 200; `data` is long
  with `measure`, `t`, `value`, `n_minority` for every pressure above 0; tests `minority_comparisons(result.data)`).
  They use `compare` (Mann–Whitney on one number per run, Cliff's δ, Holm). Definitions:
  [adaptive-network-analysis.md](adaptive-network-analysis.md#f3-f4-and-f6-coherence-feedback-and-minorities).
  `adaptive_sorting_over_time` (F1: the sorting measures over t = 0…200 from the **detailed** runs, one line per variant,
  mean ± 95 % CI over seeds, the pressure shaded, focal polarization dashed; descriptive, no tests; one pressure `s`,
  by default the highest with an adaptive detailed run; `baseline` is optional; skipped, with a `FigureNotApplicable`,
  without detailed runs of the base; `data` has `variant`, `s`, `measure`, `t`, `mean`, `ci`, `n`). The per-run frames
  behind it are `adaptive_trajectories(...)` (subpackage-level: `runs` per step, `agents` per step and agent) and
  `run_trajectory`, cached per run in `cache_dir/trajectories/`. Definitions:
  [adaptive-network-analysis.md](adaptive-network-analysis.md#trajectories-and-f1-sorting-over-time).
  `adaptive_example_layouts` (F7: one **detailed** run drawn as a network at t = 0, 100, 150 and 200, a force-directed layout
  per time point with a fixed `layout_seed`, agents coloured by focal belief and marked by response type; descriptive; the
  run is `variant` / `s` / `seed`, by default the first adaptive variant at its highest pressure and lowest seed;
  `data` has a row per time point and agent: `file`, `variant`, `s`, `seed`, `t`, `id`, `pos_x`, `pos_y`, `x_focal`,
  `response`, `strength`; skipped, with a `FigureNotApplicable`, without detailed runs or when the run asked for is
  missing) and the table `adaptive_unsettled_validation` (`adaptive_unsettled_validation.tex`: on the detailed runs, the
  agents the ensemble shortcut flags `unsettled` (sign of the t = 91–100 window mean against t = 100) against the true
  flag (any step of t = 91–100 against the sign at t = 100) per variant and cell; `data` has the agent counts `both`, `window_only`, `true_only`,
  `neither`, `disagree`, `disagree_share` and the same per run, `runs_*`; skipped without detailed runs). Pure helpers
  at the subpackage level: `response_labels`, `unsettled_flags`, `layout_positions`. Definitions:
  [adaptive-network-analysis.md](adaptive-network-analysis.md#f7-and-the-unsettled-validation).
  The tables carry their DataFrame as `.data`. Colours are the dataviz default slots,
  `static` first. `adaptive_pull` takes each variant's lowest pressure (above 0 for the agents), so a variant
  without the global lowest one is still shown.

## Summaries

These functions return DataFrames:

- `polarisation_summary`: per config, the mean and std over runs (all paper pressures s ≥ 0 that all four configs
  have) of `std_focal` (σ_foc at t = 100), `abs_edge` / `mean_edge` (mean |ω| / mean ω at t = 100),
  `groupishness` and `nr_negs`. Columns are `(metric, "mean" | "std")` plus `("n_runs", "")`;
- `example_agent_stats`: the `tb_tot`, `tb_foc` and `Hpers` of the Fig. 2 agents at t = 100;
- `focal_sign_counts`;
- `cohens_d(before, contrast)` and `logit_fit(before, contrast)`: Fig. 4's statistics on one window and pressure
  of `metric_frame` rows, for the contrasts `"rR-C"` (resistant + resilient vs compliant) and `"R-r"` (resistant vs
  resilient). Cohen's d leaves `latecompliant` out, the logit counts it as compliant (as the old script). The logit
  standardises `n_nbs, tb_foc, absOm_foc, clust, bc_foc` and the control `x_focal` within the subset and returns a
  `LogitFit` (coefficients with 95 % CIs, McFadden and Tjur R², the LR test against the control model, the group
  sizes), or `None` with a `FitWarning`. Where the old script crashes (a near-constant column dropped), the LR test
  uses one degree of freedom per predictor kept, and without `x_focal` the control model is intercept-only;
- `metric_frame(runs, loader)`: the old `res` of `analyse_BNmetrics.py` for some index rows, one row per
  run × window × agent with the agent's response (from the 95.5 row) and `Hpersnonfoc`;
- `greedy_uncorrelated_subset`: the old script's greedy search for weakly correlated metrics on the Fig. A4
  correlations (same runs). It starts with the metric of the lowest mean |r| to all candidates and then adds the
  one whose largest |r| to those already picked is smallest. Columns are `rank`, `metric`, `mean_abs_r`,
  `max_abs_r` (to the earlier picks, NaN for the first) and `predictor` (one of the five hand-chosen predictors).

## Differences from the old scripts

These are the real bugs, and they are fixed:

- **Fig. 6D y-ticks:** the labels show the true values (the old ones were 1.25× too large).
- **Fig. A4 title:** it states that all three windows are pooled.
- **`fixedBNat100` filename typos:** gone, because runs are found through the index.
- **`figs/` creation order:** `save` creates `out_dir` first.
- **`nr_negs`:** it uses the before-window row (95.5), not the t = 100 snapshot.
- **Table A5 column order:** the s = 0 reference columns come after the three resistant ones, as in the paper. The
  old print cell interleaved them with the resistant columns (resistant before, reference before, resistant
  during, …). When a response type is absent, its proportion cell keeps its three columns (the old cell wrote one).

Everything else matches. The defaults reproduce the paper's choices: example agents, example seeds, the Fig. A3
draws (a local `RandomState(14)` instead of the global seed), the Fig. 6A/B agents (`RandomState(42).randint(N)`
instead of `randint(100)` on the global seed; the strip-plot jitter continues that RNG, as it did the global one) and
the response-frequency denominators (Fig. 3 counts `latecompliant`, Fig. 6 doesn't).

One deliberate change: figures use every seed they find, so Fig. 3 on a 100-seed folder uses 100 seeds instead
of the old script's 20. Pass `seeds=range(20)` to reproduce the old Fig. 3.

Fig. A8 finds its variants through the index, so the `_M`/`_N`/`_tau` runs the package writes are found (legacy runs
need the suffixes added by hand, known issue #4) and the old `_fixedBNatt100` typo doesn't apply. Two small
differences in the drawing: each row's middle value is the base's runs drawn once (the old script read the ε = 1 and
ω₀ = 0.2 runs twice, as a variant and as the base, so those dots were doubled; the medians are the same), and an
undrawn row leaves its panels empty, the panel letters running on over the drawn ones. The p row shows p·N with the N
of each run (from its distinct `id`s). The variant values are absolute, so for a non-paper base a variant equal to the
base is dropped.

### Checking against the old scripts

`pytest -m slow tests/test_old_vs_new_*.py` runs the unchanged `analyse_*.py` scripts on `simOut_old_model` and
compares their globals with the package's `FigureResult.data` and tables. It's skipped when that folder is
missing. The harness (`tests/old_scripts.py`, fixture `old_script`) runs a script cell by cell in a temporary
directory (`simOut` links to `simOut_old_model`, `figs/` exists, Agg backend). Each script runs once per session.
A cell that fails under the current dependencies is reported by number and line, and the later cells still run,
so a comparison can use the parts that ran. PNGs are compared with `png_difference`, the fraction of pixels whose
RGB values differ by more than 0.05.

| Figure | Old script | Compared | PNG threshold (measured) |
|---|---|---|---|
| Fig. 2 | `analyse_timeseries.py` | focal trajectories, example BNs, `example_agent_stats`, `focal_sign_counts`: exact | 0.1 % (0.004 %) |
| Fig. 3 | `analyse_responseFrequencies.py` | per-simulation frequencies (`seeds=range(20)`): exact | reported only (0.33 %, strip-plot jitter) |
| Fig. A3 | `analyse_responseFrequencies.py` | highlighted agents (from the script's printout): same | 0.1 % |
| `polarisation_summary` | `analyse_responseFrequencies.py` | σ_foc, groupishness (mean, std), mean \|ω\|, mean ω: rtol 1e-12; `nr_negs` differs on purpose | — |
| Fig. 5 | `analyse_BNmetrics.py` | mean, sd and n per metric × response × window (100 seeds): rtol 1e-12 | 0.1 % |
| Fig. A4 | `analyse_BNmetrics.py` | correlation matrix (s = 0, three windows pooled): rtol 1e-12 | reported only (0.47 %, the title) |
| Fig. 4 | `analyse_BNmetrics.py` | Cohen's d (rtol 1e-10), logit coefficients and CIs of the five predictors (rtol 1e-6), per contrast × s | 0.1 % (0 %) |
| Tables 3, A1–A7 | `analyse_BNmetrics.py` | the LaTeX against the script's captured stdout, whitespace ignored: identical (Table A5 after moving the old reference columns last) | — |
| `greedy_uncorrelated_subset` | `analyse_BNmetrics.py` | the order (`chosen`): same | — |
| Fig. 6 | `analyse_socialAdaptation.py` | H and its z-score, the z-scored metrics, the frequencies (11 μ × 100 seeds): rtol 1e-12 (z-scores 1e-10) | 0.1 % (0.05 %, the D tick labels) |
| Fig. A7 | `analyse_socialAdaptation.py` | the PNG | 0.1 % (0 %) |
| Fig. A8 | `analyse_sensitivity.py` | per-simulation frequencies per row × config × value (100 seeds): exact. `simOut_old_model` has no sensitivity runs, so that test skips, and a stand-in folder (every name the script reads linked to a baseline run of its config, each name at a different seed) is compared instead | reported only (1.2 %, jitter and the doubled dots) |

Fig. 3's strip plots jitter with the global NumPy RNG (seaborn has no RNG argument). The old script leaves it
unseeded, and the package seeds it per figure and restores it afterwards, so a figure is the same on every run.

## Reference

Everything `anb.analysis` exports, as stubs. All figure, table and summary functions take the folder first and
everything else by keyword, and return `None` (with a `FigureNotApplicable`) when they don't apply. `loader` and
`index` are a shared `Loader` and a ready `index_folder(sim_dir)`; `None` makes fresh ones. `seeds=None` uses every
seed, and `min_seeds` is the number of runs a cell needs. `tests/test_analysis_docs.py` checks these stubs against the
code (parameter names, kinds and defaults, dataclass fields).

```python
# Finding runs (index, select)
def index_folder(sim_dir) -> pd.DataFrame: ...  # link_prob … seed, lam, n_events, M, N, tau, detailed, path
def runs(index, base, *, s=None, detailed=False, seeds=None) -> pd.DataFrame: ...  # the index rows of base
def select(index, cells, *, item, paper_seeds, min_seeds=1) -> dict[str, pd.DataFrame] | None: ...

class Baseline:  # frozen dataclass; PAPER = Baseline()
    link_prob: float = 0.1
    beta: float = 3.0
    rho: float = 0.33
    init_w: float = 0.2
    eps: float = 1.0
    mu: float = 0.0
    fixedBNat100: bool = False
    lam: float = 0.0
    n_events: int = 1
    M: int = 10
    N: int = 100
    tau: int = 1
    phi: float = 0.0
    d: float = 0.5
    sigma: float = 0.1
    K: int = 2
    q: float = 0.5
    budget: str = "none"
    null: bool = False
    w_min: float = 0.01
    discovery: str = "sampled"
    rewire_until: int = -1
    tolerance: float | None = None
    floor: float = 0.0
    cost: float = 0.0
    def config(self, name) -> Baseline: ...  # with the BN fields of CONFIGS[name]
    def rounded(self) -> dict: ...  # the fields as file names write them
    def suffix(self, ignore=()) -> str: ...  # the name suffix: tokens of the fields that differ from PAPER, then the adaptive suffix
    def adaptive_suffix(self) -> str: ...  # the adaptive-network suffix; "" for phi = 0

class Cell:  # frozen dataclass: one structural requirement of a figure
    label: str
    base: Baseline
    s: float
    detailed: bool = False
    seeds: Sequence[int] | None = None
    def runs(self, index) -> pd.DataFrame: ...

class FigureNotApplicable(UserWarning): ...
class FewSeedsWarning(UserWarning): ...
class MissingLevelsWarning(UserWarning): ...
class FitWarning(UserWarning): ...
class ExampleAgentFallback(UserWarning): ...
class FigureFailed(UserWarning): ...

# Reading runs (load)
class Loader:  # dataclass
    whole: bool = False
    reads: Counter = Counter()  # disk reads per path; .cached is the number of CSVs held
    def load(self, path, *, t=None, columns=(), beliefs=False, edges=False) -> Run: ...

class Run:  # frozen dataclass
    path: Path
    frame: pd.DataFrame
    layout: Layout

class Layout:  # frozen dataclass; .beliefs and .edges are the column names
    M: int
    N: int
    tau: int

# Output (output)
class FigureResult:  # dataclass
    figure: Figure
    data: pd.DataFrame
    name: str
    def save(self, out_dir, formats=("png",)) -> list[Path]: ...

class LatexTable(str): ...  # LatexTable(latex, name): the LaTeX, with the file stem in .name
def save_table(latex, out_dir, name=None) -> Path: ...

# Fig. 2, A1, A2 (timeseries)
def fig2(sim_dir, *, base=PAPER, config="adaptive", seed=2, s=4, agents=(61, 79), loader=None,
         index=None) -> FigureResult | None: ...
def example_agent_stats(sim_dir, *, base=PAPER, config="adaptive", seed=2, s=4, agents=(61, 79), loader=None,
                        index=None) -> pd.DataFrame | None: ...
def focal_sign_counts(sim_dir, *, base=PAPER, config="adaptive", seed=2, s=4, loader=None,
                      index=None) -> pd.DataFrame | None: ...

# Fig. 3, A3 (responses)
def fig3(sim_dir, *, base=PAPER, seeds=None, example_seed=1, example_s=4, example_agents=None,
         denominator=("compliant", "resilient", "resistant", "latecompliant"), min_seeds=1, loader=None,
         index=None) -> FigureResult | None: ...  # example_agents=None: resistant 4, resilient 53, compliant 16
def figA3(sim_dir, *, base=PAPER, seed=1, rng_seed=14, loader=None, index=None) -> FigureResult | None: ...
def polarisation_summary(sim_dir, *, base=PAPER, seeds=None, min_seeds=1, loader=None,
                         index=None) -> pd.DataFrame | None: ...

# Fig. 4, 5, A4 and their statistics (bnmetrics)
def fig4(sim_dir, *, base=PAPER, mu=0.0, pressures=None, contrast2_pressures=(1, 2, 4), seeds=None, min_seeds=1,
         loader=None, index=None) -> FigureResult | None: ...
def fig5(sim_dir, *, base=PAPER, mu=0.0, s=4, seeds=None, min_seeds=1, loader=None,
         index=None) -> FigureResult | None: ...
def figA4(sim_dir, *, base=PAPER, mu=0.0, seeds=None, min_seeds=1, loader=None, index=None) -> FigureResult | None: ...
def greedy_uncorrelated_subset(sim_dir, *, base=PAPER, mu=0.0, metrics=GREEDY_CANDIDATES, n=None, seeds=None,
                               min_seeds=1, loader=None, index=None) -> pd.DataFrame | None: ...
def metric_frame(runs, loader=None) -> pd.DataFrame: ...
def cohens_d(before, contrast) -> pd.Series: ...
def logit_fit(before, contrast, *, label="") -> LogitFit | None: ...

class LogitFit:  # frozen dataclass
    contrast: str
    coefficients: pd.DataFrame
    pseudo_r2: float
    tjur_r2: float
    lr_stat: float
    lr_p: float
    n: int
    n_group1: int
    n_group0: int

# Tables 3, A1–A7 (tables)
def table3(sim_dir, *, s, base=PAPER, mu=0.0, seeds=None, min_seeds=1, loader=None,
           index=None) -> LatexTable | None: ...
def tableA5(sim_dir, *, base=PAPER, mu=0.0, seeds=None, min_seeds=1, loader=None, index=None) -> LatexTable | None: ...
def tableA6(sim_dir, *, base=PAPER, mu=0.0, pressures=None, seeds=None, min_seeds=1, loader=None,
            index=None) -> LatexTable | None: ...
def tableA7(sim_dir, *, base=PAPER, mu=0.0, pressures=None, contrast2_pressures=(1, 2, 4), seeds=None, min_seeds=1,
            loader=None, index=None) -> LatexTable | None: ...

# Fig. 6, A7 (social)
def fig6(sim_dir, *, base=PAPER, mus=None, example_seed=1, example_mus=(0.005, 0.2), agent_rng_seed=42,
         denominator=("compliant", "resilient", "resistant"), seeds=None, min_seeds=1, loader=None,
         index=None) -> FigureResult | None: ...
def figA7(sim_dir, *, base=PAPER, seed=99, s=4, mus=(0.0, 0.005, 0.2), loader=None,
          index=None) -> FigureResult | None: ...

# Fig. A8 (sensitivity)
def figA8(sim_dir, *, base=PAPER, rows=None, seeds=None, min_seeds=1, loader=None,
          index=None) -> FigureResult | None: ...

# Adaptive network analysis (adaptive)
def variant_label(params) -> str: ...  # "static", or e.g. "split·tol0.3·null"
class Extract(tuple):  # NamedTuple: runs (one row per run), agents (one row per misaligned agent)
    ...
def extract(sim_dir, *, cache_dir=None, index=None, adaptive_index=None, hsoc="sum", n_jobs=1) -> Extract: ...
def flag_runs(runs, *, consensus=CONSENSUS, unsettled=UNSETTLED) -> pd.DataFrame: ...  # + consensus, unsettled, *_sh
def adaptive_runs(sim_dir, *, baseline=None, base=PAPER, cache_dir=None, index=None, baseline_index=None, hsoc="sum",
                  n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED, item="adaptive analysis") -> Extract | None: ...
def compare(a, b, column, *, by=("cell", "s"), min_runs=5) -> pd.DataFrame: ...  # Mann-Whitney, Cliff's delta, Holm
def default_comparisons(runs, *, columns=None, by=("cell", "s"), min_runs=5) -> pd.DataFrame: ...
def adaptive_state(sim_dir, *, baseline=None, base=PAPER, cache_dir=None, index=None, baseline_index=None, hsoc="sum",
                   n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED) -> LatexTable | None: ...
def adaptive_response_table(sim_dir, *, baseline=None, base=PAPER, cache_dir=None, index=None, baseline_index=None, hsoc="sum",
                            n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED) -> LatexTable | None: ...
def adaptive_responses(sim_dir, *, baseline=None, base=PAPER, cache_dir=None, index=None, baseline_index=None, hsoc="sum",
                       n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED) -> FigureResult | None: ...
def adaptive_pull(sim_dir, *, baseline=None, base=PAPER, cache_dir=None, index=None, baseline_index=None, hsoc="sum",
                  n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED) -> FigureResult | None: ...
def adaptive_archetypes(sim_dir, *, baseline=None, base=PAPER, cache_dir=None, index=None, baseline_index=None, hsoc="sum",
                        n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED) -> FigureResult | None: ...
def adaptive_hysteresis(sim_dir, *, baseline=None, base=PAPER, cache_dir=None, index=None, baseline_index=None, hsoc="sum",
                        n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED) -> FigureResult | None: ...
def adaptive_coherence(sim_dir, *, baseline=None, base=PAPER, cache_dir=None, index=None, baseline_index=None, hsoc="sum",
                        n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED) -> FigureResult | None: ...
def adaptive_feedback(sim_dir, *, baseline=None, base=PAPER, cache_dir=None, index=None, baseline_index=None, hsoc="sum",
                      n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED) -> FigureResult | None: ...
def adaptive_minorities(sim_dir, *, baseline=None, base=PAPER, cache_dir=None, index=None, baseline_index=None, hsoc="sum",
                        n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED) -> FigureResult | None: ...
def adaptive_sorting_over_time(sim_dir, *, baseline=None, base=PAPER, cache_dir=None, index=None, baseline_index=None,
                               hsoc="sum", n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED,
                               s=None) -> FigureResult | None: ...
def adaptive_example_layouts(sim_dir, *, baseline=None, base=PAPER, cache_dir=None, index=None, baseline_index=None,
                             hsoc="sum", n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED, s=None, variant=None,
                             seed=None, layout_seed=LAYOUT_SEED) -> FigureResult | None: ...
def adaptive_unsettled_validation(sim_dir, *, baseline=None, base=PAPER, cache_dir=None, index=None, baseline_index=None,
                                  hsoc="sum", n_jobs=1, consensus=CONSENSUS, unsettled=UNSETTLED,
                                  s=None) -> LatexTable | None: ...

# Everything (runner)
def make_all(sim_dir, out_dir, *, base=PAPER, formats=("png",), figs=None, tables=True, mus=(0.0, 0.005, 0.05),
             min_seeds=1, strict=False, loader=None, index=None, baseline=None,
             hsoc="sum", n_jobs=1) -> dict[str, list[Path] | str]: ...
def format_report(report, out_dir=None) -> str: ...
```

`GREEDY_CANDIDATES` are the old script's nine candidates: `x_focal, n_nbs, tb_tot, tb_foc, absOm_tot, absOm_foc,
clust, bc_foc, extr_nonfoc`. `CONFIGS` maps `staticlow`, `statichigh`, `adaptive2static` and `adaptive` to their
`(init_w, eps, mu, fixedBNat100)`, as in the table under [How runs are found](#how-runs-are-found).

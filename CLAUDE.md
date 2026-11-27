# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Simulation code for the Adaptive Networks of Beliefs (ANB) model (Steiglechner et al. 2026, full paper text in
`docu/ANB.md`). It's an MSc research project that extends the model, mainly by changing the social network
(see `projectIdea.md`). The detailed docs live in `docu/`. Start at `docu/README.md`, which has the model
summary and a paper ↔ code notation table.

## Commands

We use conda with the `anb` env (Python 3.12). The `uv` route below still works too.

```bash
conda activate anb
python ANBmodel.py                # runs the sweep configured in its __main__ block
python analyse_timeseries.py      # analysis scripts; each is a # %% cell script, also run interactively
python -m anb.analysis simOut_old_model figs   # every applicable figure and table via the package (--help)
```

With `uv` instead:

```bash
uv sync
uv run ANBmodel.py
uv run analyse_timeseries.py
uv run python -m anb.analysis simOut_old_model figs
```

Tests (`tests/`, pytest config in `pyproject.toml`) cover the `anb/` package. `anb` is installed editable
(`pip install -e . --no-deps` in the conda env; `uv sync` does it automatically), so it imports from notebooks too.

```bash
pytest                          # default run, excludes tests marked `slow`
NUMBA_DISABLE_JIT=1 pytest      # must also pass; use this to debug Numba kernels
pytest -m slow                  # statistical validation and benchmarks, on demand
```

Tests that compare against legacy load `ANBmodel.py` through `tests/legacy_oracle.py` (`load_legacy()`, or the
`legacy` fixture), which injects the `__main__`-only `detail`/`track_times` names. There's no linter or build step.

## Architecture

**Two halves joined only by filenames.** `ANBmodel.py` writes one CSV per (param combo × pressure × seed) into
`simOut_old_model` (ensemble mode) or `simOut_old_model/detailed` (`detail=True`). Both are git-ignored. The five
`analyse_*.py` scripts import nothing from the model. They `pd.read_csv` exact filenames built the same way
as `run_one` builds them, so if you change how `run_one` formats a filename (`f"{k}{v:.2f}"`, `mu` with `.3f`,
`seed`/`ext_strength` unformatted, the bare `fixedBNat100` token) the analysis scripts break.
`docu/running-simulations.md` lists exactly which runs (seeds, pressures, μ values, sensitivity suffixes)
each script expects. The README table is incomplete.

**`anb.analysis` replaces the scripts for new figures** and no longer needs exact files. It indexes a folder by
parsing every legacy filename (`anb.io.parse_filename`, the inverse of `legacy_filename`: change the naming scheme
in both), finds each figure's runs by parameter, uses every seed it finds and skips a figure whose runs are missing
with a `FigureNotApplicable` warning. One function per paper figure/table, `make_all`, a CLI and
`notebooks/analysis.ipynb`. The scripts stay frozen as its reference. `docu/analysis-package.md` is the reference
(applicability rules, names, signatures; its "Reference" stubs are checked by `tests/test_analysis_docs.py`), and
`tests/test_old_vs_new_*.py` (slow) compare it with the scripts on `simOut_old_model`.
The adaptive-network analysis (F1–F7, the all-agent extract, trajectories) is the subpackage `anb/analysis/adaptive/`,
documented in `docu/adaptive-network-analysis.md` (definitions, caveats) and `docu/analysis-package.md`.

**Configuring a run means editing source.** The swept parameters (`param_combis` =
`[link_prob, init_w, beta, rho, eps, mu, fixedBNat100]`, `pressures`, `seeds`, `detail`) are set in the
`if __name__ == "__main__":` block. `M`, `n_agents`, `tau`, `lam` and `two_external_events` are module
constants. `detail` and `track_times` are defined only under `__main__` but read by `run_simulation` and
`get_output`, so importing `ANBmodel` from another module and calling those functions fails.

**State layout in `ANBmodel.py`.** The whole population is one 2-D numpy array. Each row holds
meta (`t`, `id`), 14 metrics, 6 response dummies, M beliefs, 45 edge weights (`w{m}{n}`, m<n) and τ·M belief-change
memory. Columns are addressed through index lists (`beliefids`, `edgeids`, `delbeliefids`), not names. The
dynamics are random-sequential: agents update in shuffled order, each seeing neighbours already updated this
step, and beliefs within an agent are resampled one at a time (Glauber over 21 grid values). Ensemble
output keeps only the tracked steps plus averaged rows at t = 95.5/145.5/195.5. The response classification
(compliant/resilient/resistant…) is stored only on the 95.5 row.

**The `anb/` package (implemented).** `docu/spec-anb-package.md`, `docu/adr-002-testbed-architecture.md` and
`docu/class-design.md` specify the refactor into `anb/` (`agents.py`, `networks.py`, `model.py`, `metrics.py`,
`testbed.py`, `io.py`, `network_summaries.py`) plus `notebooks/demo.ipynb`. The sweep is one Numba kernel per time
step (`docu/adr-001-numba-over-gpu.md`), `AdaptiveNetwork.update` is a second one (`docu/adr-003-network-update-hook.md`,
design in `docu/adaptive-network.md`), and so is `FocalBetweenness` (a Brandes helper). The validation against
legacy and the benchmark are in `docu/validation.md`. That file also lists the deliberate differences from
legacy, which still need supervisor sign-off before new runs go into results. These decisions are binding when
you change the package:
- `ANBmodel.py` stays **frozen** as the reference model. Don't modify it to add features.
- `AgentState` dataclass holds arrays (edge weights as symmetric `(N, M, M)`). `Agent` ABC holds the rule and
  parameters. Per-agent params may be scalar or `(N,)`. One `Agent.sweep(...)` call per time step is the
  belief dynamics' Numba boundary, followed by `Network.update(state, t, rng)` (a no-op for static networks; the
  network never writes `state`). `AdaptiveNetwork` with φ > 0 also saves adjacency snapshots to a `.npz`
  (φ = 0 saves exactly like `ErdosRenyiNetwork`), and `network_metrics()` adds the `soc_*` columns. Metrics stay
  plain Python, except `FocalBetweenness`'s private `@njit` helper.
- No global RNG: one `np.random.default_rng(seed)` per run, passed explicitly everywhere.
- Output must be a drop-in replacement (same columns as legacy, plus a `legacy_filename` helper) so the
  analysis scripts keep working.
- Validate against legacy statistically (≥100 seeds per config), not bit for bit:
  `pytest -m slow -s tests/test_statistical_validation.py` (~25 min). It caches run summaries in
  `validation_out/runs/`, so delete that folder after changing the model. To compare two existing sweep folders
  (old vs new, or any two `anb` sweeps), use `compare_old_new.py`, which writes to `compare_out/`
  (`docu/validation.md`, "Comparing two output folders").

## Issue tracker

Tickets are local Markdown files, committed with the code. Each feature gets a folder `.scratch/<feature-slug>/`,
holding `spec.md` (the PRD) and `issues/NN-<slug>.md` (one ticket per vertical slice, numbered in dependency order).
A file carries its triage label on a `**Labels:**` line (e.g. `ready-for-agent`). A ticket has `**Blocked by:**`,
`**Status:**` and a checkbox list of acceptance criteria. Delete a feature's folder once it's shipped.

## Known pitfalls

`docu/known-issues.md` lists open bugs with locations. Check it before you "fix" an odd-looking behaviour,
because several quirks are needed to reproduce the paper:
- `Hsoc` uses the neighbours' mean focal belief, while the dynamics use the sum.
- There are two inconsistent `fixedBNat100` gates (the module-level flag and the per-run param).
- `run_one` never adds the `_M`/`_N`/`_tau` filename suffixes that `analyse_sensitivity.py` expects (the `anb`
  package does).
- `if True:` in `run_one` always overwrites existing CSVs.
- `tau` must be an int.

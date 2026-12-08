# Running Simulations

How to produce the simulation output that the analysis scripts read. For what the model does, see
[model.md](model.md).

## Setup

```bash
uv sync
uv run ANBmodel.py
```

Simulations run in parallel on `cpu_count() - 1` cores via `joblib`. The output goes to `../simOut_old_model`
(ensemble mode) or `../simOut_old_model` (detailed mode). Both are git-ignored.

> **Missing dependencies for the analysis scripts.** `analyse_BNmetrics.py` imports `scikit-learn`
> and `statsmodels`, which are not in `pyproject.toml`. Add them before running that script:
> `uv add scikit-learn statsmodels`.

## What you configure in `ANBmodel.py`

Everything is configured by editing the `if __name__ == "__main__":` block (plus the module constants for
`M`, `N`, `tau`):

| Variable | Where | Meaning |
|----------|-------|---------|
| `param_combis` | main block | list of `[link_prob, init_w, beta, rho, eps, mu, fixedBNat100]` |
| `pressures` | main block | list of external pressure strengths $s$ |
| `seeds` | main block | list of random seeds |
| `detail` | main block | `True`: store every time step (slow, large files). `False`: store the compact ensemble output |
| `M`, `n_agents`, `tau`, `lam`, `two_external_events` | top of file | fixed constants |

Every combination of `param_combis × pressures × seeds` becomes one simulation and one CSV.
The default `param_combis` contains the four belief-network (BN) configurations from the paper:

| Name in the paper | `init_w` | `eps` | `mu` | `fixedBNat100` |
|-------------------|----------|-------|------|----------------|
| static ($\omega_0=0.2$) | 0.2 | 0.0 | 0.0 | False |
| static ($\omega_0=0.8$) | 0.8 | 0.0 | 0.0 | False |
| adaptive→static         | 0.2 | 1.0 | 0.0 | True  |
| adaptive (baseline)     | 0.2 | 1.0 | 0.0 | False |

> `detail=True` with more than 10 seeds aborts on purpose, because it would take very long.

## Runs needed for each analysis script

The analysis scripts load files by exact filename, so the runs below must exist. The seed counts are
the ones **hard-coded in the scripts**. The paper uses 100 seeds throughout. The `anb.analysis` package doesn't need
exact files: it finds runs by parameter and uses every seed it finds. What each of its figures needs is in
[analysis-package.md](analysis-package.md#applicability-and-warnings).

| Script | Mode | BN configs | `mu` | pressures $s$ | seeds |
|--------|------|------------|------|---------------|-------|
| `analyse_timeseries.py` | detailed | adaptive | 0 | 4 | **2** |
| `analyse_responseFrequencies.py` | ensemble | all 4 | 0 | 0, 1, 2, 4, 8, 16 | 0–19 |
|  | detailed | adaptive | 0 | 0, 1, 2, 4, 8, 16 | **1** |
| `analyse_BNmetrics.py` (`mu = 0`) | ensemble | adaptive | 0 | 0, 1, 2, 4, 8, 16 | 0–99 |
| `analyse_BNmetrics.py` (`mu > 0`, App. D) | ensemble | adaptive | 0.005 or 0.05 | 4 | 0–99 |
| `analyse_socialAdaptation.py` | ensemble | adaptive | 0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0 | 4 | 0–99 |
| `analyse_sensitivity.py` | ensemble | see below | 0 | 4 | 0–99 |

The README table ("single detailed: seeds `[1]`, pressures `[4]`") is incomplete.
`analyse_timeseries.py` reads seed **2**, and `analyse_responseFrequencies.py` reads seed **1**
for **all** six pressure levels. The ensemble runs must also include `s = 0`, because it is the
"no pressure" reference used in Fig. 5 and Fig. A4.

### Recipes

**1. Detailed example runs** (for the time-series and example figures):

```python
detail = True
seeds = [1, 2]
pressures = [0, 1, 2, 4, 8, 16]
param_combis = [[link_prob, 0.2, beta, rho, 1.0, 0.0, False]]   # adaptive only
```

**2. Main ensemble** (Fig. 3–5, Tables 3, A1–A7):

```python
detail = False
seeds = list(range(100))
pressures = [0, 1, 2, 4, 8, 16]
# default param_combis (4 BN configurations)
```

**3. Social adaptation** (Fig. 6, A5–A7). Use the commented-out block in the main section:

```python
detail = False
seeds = list(range(100))
pressures = [4]
param_combis = [[link_prob, 0.2, beta, rho, 1.0, mu, False]
                for mu in [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]]
```

The `mu = 0` case is already covered by recipe 2.

### Sensitivity runs

`analyse_sensitivity.py` (Fig. A8) varies one parameter at a time around the baseline (`s = 4`,
100 seeds each). It uses the static-low, static-high and adaptive configs, except for the `eps` and
`init_w` rows, which only use adaptive:

| Experiment | Values | How to set it | Filename the script expects |
|------------|--------|---------------|-----------------------------|
| `base`   | –             | baseline (= recipe 2, `s=4`) | standard |
| `beta`   | 1.5, 6.0      | `beta` in main block | standard (`beta1.50`, `beta6.00`) |
| `p`      | 0.05, 0.2     | `link_prob` in main block | standard (`link_prob0.05`, …) |
| `eps`    | 0.5, 2.0      | `param_combis` | standard (`eps0.50`, `eps2.00`) |
| `init_w` | 0.1, 0.4      | `param_combis` | standard (`init_w0.10`, `init_w0.40`) |
| `M`      | 5, 15         | constant `M` | standard name **+ suffix `_M5.00` / `_M15.00`** |
| `N`      | 50, 200 (with `link_prob = 0.2`, `0.05`) | constant `n_agents` and `link_prob` | standard **+ `_N50.00` / `_N200.00`** |
| `tau`    | 2, 10         | constant `tau` (int) | standard **+ `_tau2.00` / `_tau10.00`** |

`run_one` does **not** add the `_M`, `_N` or `_tau` suffixes. For those experiments, add them to
`fname` in `run_one` yourself, e.g. `fname += f"_M{M:.2f}"`, or rename the files afterwards. The
suffix goes right after `seed{seed}` and before `.csv`.

### Adaptive-network runs (`anb` package only)

`anb`'s `AdaptiveNetwork` runs get a suffix after all the others (after `_lambda…`, before `_detailed`):
`_phi{.2f}_d{.2f}_sig{.2f}_K{int}_q{.2f}`, then `_budget` (`budget="strength"`) and `_null` (`null=True`), and
`_wmin{.3f}`, `_dense`, `_rewire{int}` only when `w_min`, `discovery`, `rewire_until` differ from their defaults
(`w_min` defaults to 0.1 and must satisfy 0 < `w_min` ≤ 1; names with the removed `_split`, `_tol`, `_floor`, `_cost` tokens are not parsed).
With φ = 0 or a static network the name is the baseline's, and so is the output: no adaptive columns and no `.npz`. The frozen `analyse_*.py` scripts never ask for these
files; `anb.analysis` indexes them (`docu/analysis-package.md`). For φ > 0 `ModelSpec.params()` fills in the `AdaptiveNetwork`
defaults (φ = 0.05, …), so an `AdaptiveNetwork` built without kwargs is named and columned as adaptive. With φ = 0 it
adds none, and the run writes no `.npz`. `w_min` is
compared with 0.1 to within 1e-9 (any other value gets a `_wmin` token, at extra decimals if 3 would change it), and `0 < φ < 0.005` raises `ValueError` (it would be named `_phi0.00`, a static run).
`rewire_until=None` is written as `-1` in the `rewire_until` column.

## With the `anb` package

The package runs the same simulations configured from Python (see the quick start in [README.md](README.md)).
`../notebooks/testbed.ipynb` runs the main ensemble (recipe 2) this way. Paths are relative to where you run:
`"simOut"` from the repo root is `"../simOut"` from `notebooks/`.

**Saving an ensemble.** `Testbed.save_ensemble(seeds, out_dir, n_jobs=1, legacy_names=True, skip_existing=False)`
runs every seed and writes its CSV from the worker as soon as the seed finishes, so a crash keeps everything done
so far and finished frames don't pile up in memory. It returns every seed's path in seed order. The files are the
same as `run(seed).save(out_dir, legacy_names)` writes: legacy filenames by default, so the analysis scripts find
them, or `seed{seed}.csv` with `legacy_names=False`. `run_ensemble(seeds, n_jobs=1)` returns the results in
memory instead.

```python
testbed = Testbed(spec, TestbedConfig(PressureSchedule.single_event(4)))
paths = testbed.save_ensemble(range(100), "simOut", n_jobs=-2)   # n_jobs=-2: all cores but one
```

**File names are lossless.** `anb.io.legacy_filename` writes each formatted field (`link_prob`, `init_w`, `beta`,
`rho`, `eps` at two decimals, `mu` at three, `_M`/`_N`/`_tau` at two, `_lambda` at four, and the adaptive suffix's
`phi`, `d`, `sig`, `q` at two, `w_min` at three) at that legacy
precision when it is exact to 1e-9. Otherwise it uses the fewest extra decimals that are exact, up to 8, so
mu = 0.0005 is `mu0.0005` and not `mu0.001`. A value with no exact name within 8 decimals raises `ValueError`
before the run starts. Every value the paper and the legacy scripts use keeps its legacy name byte for byte.
`parse_filename` reads the longer names back to the exact values. The one lossy value is **rho = 1/3**, written
`rho0.33` as in the paper's folders and read back as exactly 1/3 (so rho = 0.33 shares that name; any other rho
that two decimals would change, like 0.335, gets the longer name). `phi` keeps its guard: `0 < phi < 0.005` raises
because it would be named like a static run. `save_ensemble` and `check_unique_names(testbeds, seeds, directory,
legacy_names)` (in `anb.testbed`) name every run first and raise `ValueError` when two runs would write one file,
before anything runs or is written. Call `check_unique_names` on the list of a sweep's testbeds before starting it.

**Resuming a crashed sweep.** By default `save_ensemble` overwrites existing CSVs. Rerun it with
`skip_existing=True` and it skips every seed whose CSV already exists and only runs the missing ones. An
ensemble whose seeds all exist finishes at once.

> **Stale CSVs.** `skip_existing=True` checks only that a file exists, not which model version wrote it. After
> changing the model, delete the output folder or write to a new one, otherwise the resumed sweep mixes old and
> new results.

**Logging.** The package logs through the `anb` logger and stays silent until you configure logging. One line
turns it on:

```python
import logging
logging.basicConfig(level=logging.INFO)
```

At INFO each ensemble logs a start line (its parameters, the seed count, `n_jobs` and, for `save_ensemble`, the
output directory), the number of skipped seeds if any, a progress line roughly every 10% of the seeds that run
(done/total, elapsed, ETA) and a finish line (elapsed time, plus the files written and skipped for
`save_ensemble` or the number of results for `run_ensemble`). At DEBUG `save_ensemble` also logs every written
path. The
testbed notebook adds an `ensemble i/n` line per (setting, pressure), timestamps every line and also writes the
log to `sweep.log` next to the CSVs.

## Checking and repairing file names

`anb/repair_names.py` rebuilds every CSV's name from the parameters stored in the file and compares it with the
actual name. It finds a file whose name and content disagree, e.g. a μ = 0.0005 run written as `mu0.001` by a sweep that
started before the names became lossless. The default is a **dry run**: it lists the mismatches and the renames it
would do, and changes nothing. Its exit status is 0 for a clean folder, else 1.

```bash
python -m anb.repair_names simOut_dynamic_model_v2            # dry run: report only
python -m anb.repair_names simOut_dynamic_model_v2 --rename   # rename each CSV and its .npz together
```

```python
from anb.repair_names import check_folder, apply_renames
findings = check_folder("simOut_dynamic_model_v2")   # list[Finding]: path, status, expected, detail, refused
refused = apply_renames(findings)                    # the findings it could not rename; those files are untouched
```

It checks the folder's CSVs and those in `detailed/`, and reads only each file's header and first data row, so a
folder of tens of thousands of files takes as long as listing and opening them (minutes on a cold disk). Correctly
named files are not reported. Reported are `mismatch` (with the expected name), `unparseable` (not a simulation file
name, e.g. `notes.csv`) and `unreadable` (empty or no parameter columns, e.g. a CSV still being written).

- **What it reads from the CSV.** The nine legacy parameters (`link_prob`, `init_w`, `beta`, `rho`, `eps`, `mu`,
  `fixedBNat100`, `ext_strength`, `seed`), the adaptive-network parameters when the run has them (`phi` … `rewire_until`),
  and `M` (the number of belief columns). `lam`, `n_events`, `N` and `tau` are not in the CSV (legacy writes them only
  into the name), so they are taken from the name and **not verified**. Everything else in the name is kept: the tool
  only corrects the fields the file can vouch for.
- **Renames.** The `.npz` (adaptive runs) moves with its CSV. A rename is refused, and neither file touched, when the
  target CSV or `.npz` exists, or when two files would get the same name (both are refused). The refusals are
  listed in the dry run too.

**One-off use on the sweep folder.** The running detailed sweep imported the old naming code and writes
`mu0.001` for its μ = 0.0005 runs. When it has finished, run the dry run on `simOut_dynamic_model_v2`, check that the
mismatches are the μ = 0.0005 runs (`mu0.001` → `mu0.0005`, in `detailed/`) and nothing is refused, then run it with `--rename`.
Do this before any static μ = 0.0005 run is written next to them, and before the analysis indexes the folder. Run the
dry run once more afterwards: it must report nothing.

### Static counterparts in the testbed notebook

`notebooks/testbed.ipynb` has a section "Static counterparts of the adaptive runs" (after the adaptive sweep) with two
sets of runs, each behind a flag that is `False` by default. The guard cell `check_plan(full_plan())` names every run of
the notebook (the static sweep, the adaptive sweep and both sets, 10 680 files at the time of writing) and raises
before anything runs when two different runs would write one file. The flags' cells run it again. Restart the kernel
first when it was started before the lossless names: the cell asserts `mu0.0005` is written.

| Set (flag) | Seeds | Pressures s | μ | Folder |
|---|---|---|---|---|
| static ensemble baseline (`RUN_STATIC_MU0005`) | 0–99 | 0, 1, 2, 4, 8, 16 | 0.0005 | `../simOut_new_model` (`STATIC_BASELINE_DIR`), with the μ = 0.001 static runs |
| static detailed runs (`RUN_STATIC_DETAILED`) | 0–9 | 0, 1, 2, 4, 8, 16 | 0, 0.0005, 0.05 | `ADAPTIVE_OUT_DIR` (`simOut_dynamic_model_v2/detailed`) |

Both use the belief setup of the adaptive base cell (`init_w` 0.2, `eps` 1.0, `fixedBNat100` False). The detailed
set is the adaptive sweep with `{"phi": 0}` (`STATIC_DETAILED_VARIANTS`, kept apart from `ADAPTIVE_VARIANTS`): an
`AdaptiveNetwork` with φ = 0 gives the same name, columns and values as an `ErdosRenyiNetwork` run (no `_phi…`, no
`.npz`), so they are plain static runs. The static μ = 0 and μ = 0.05 detailed runs also belong to the static sweep when
`DETAIL = True`; the guard accepts that as the same run. A one-seed smoke run of both sets writes e.g.
`sim_link_prob0.10_init_w0.20_beta3.00_rho0.33_eps1.00_mu0.0005_ext_strength4_seed0.csv` and, in `detailed/`,
`..._mu0.0005_ext_strength4_seed0_detailed.csv`.

## Comparing two sweeps

`compare_old_new.py` (repo root, a `# %%` script) compares two ensemble folders, by default the legacy sweep in
`simOut_old_model` with the `anb` sweep in `simOut_new_model`. Both need the same file names, so run the same
`param_combis × pressures × seeds` on both sides. It writes its tables, plots and `summary.md` to the git-ignored
`compare_out/` and caches run summaries in `compare_out/cache/` (rebuilt automatically when a folder's files
change). Its optional ablation and rerun cells write their own `simOut_*` folders. How to configure it and read
its output is in [validation.md](validation.md#comparing-two-output-folders).

The statistical validation (`pytest -m slow -s tests/test_statistical_validation.py`) no longer caches inside
`simOut_old_model`. Its report, tables and run cache are in the git-ignored `validation_out/` (cache:
`validation_out/runs/`), so `simOut_old_model` holds only sweep CSVs. Delete a leftover
`simOut_old_model/validation/` from before the move.

## Rough cost

One ensemble simulation (N=100, M=10, T=200) is quick. Metrics are only computed at 34 tracked
time steps. Detailed mode computes metrics at all 201 steps and writes about 20k rows per run.
The full set of paper runs (recipes 1–3 + sensitivity) is several thousand simulations, so start with
a few seeds and reduce the `range(...)` in the analysis scripts to match while testing.

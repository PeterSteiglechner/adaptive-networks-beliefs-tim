# 05: Adaptive analysis: extract, cache, labels, state table, --baseline

**Labels:** ready-for-agent
**Status:** done
**Blocked by:** None (can start immediately; labels for the new rules once 02/03 land)

**What to build:** An `adaptive` module of `anb.analysis`. It finds runs through the folder index, extracts per-run and per-agent frames (t = 0/1/100/200, static social field from `Hsoc`, misaligned agents; joblib), caches them under the output folder, keyed by run folder + file fingerprint, and builds the state-before-pressure table per variant. `make_all` and the CLI take `--baseline <folder>`.

- [x] `variant_label` derived from the parameters (e.g. `split·tol0.3·null`), tested for each combination
- [x] Cache reused on a second call and invalidated after a file changes
- [x] State table: cross share, strength, density, components, assortativity, extremity, consensus, H_soc, max weight
- [x] Without a baseline or adaptive runs: `FigureNotApplicable`; paper-only folders still work
- [x] Synthetic sim-folder helper extended with adaptive variants + baseline folder
- [x] Reference stubs in `docu/analysis-package.md`; docs test passes

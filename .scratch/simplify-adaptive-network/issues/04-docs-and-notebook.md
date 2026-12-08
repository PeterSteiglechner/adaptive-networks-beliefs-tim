# 04: Docs and notebook describe the v4 model

**Labels:** ready-for-agent

**What to build:** A reader configures a sweep and explains the tie rule from correct docs. `docu/adaptive-network.md`
describes only the simplified rule: the parameter table, the order within a step (belief sweep, rewiring with
drift and clamp/cut, then budget scaling, with the clamp before the budget), the naming and the testing. The
analysis doc keeps the history of the removed rules as a record of why they were dropped. The notebook runs on the
new output.

**Blocked by:** 02 (Analysis drops the removed rules), 03 (Filenames and CSV columns describe only the remaining
parameters)

**Status:** open

- [ ] `docu/adaptive-network.md` has no tolerance, split, cost or separate floor. It states `w_min`'s two jobs, its
      range 0 < `w_min` ≤ 1 and its default 0.1, and that a scaled structural tie may sit below `w_min` under
      `"strength"`.
- [ ] `docu/adaptive-network-analysis.md` keeps the prototype tables and A2/A4 with the note "tested, removed in v4
      to reduce parameters". The note says the tables were produced with `w_min` = 0.01 and a separate floor of 0.2,
      and can't be reproduced with the v4 code.
- [ ] `docu/parameter-cheatsheet.md`, `docu/running-simulations.md` and `docu/analysis-package.md` drop the removed
      parameters and state the new `w_min` default and range. The `analysis-package.md` reference stubs still match
      the code.
- [ ] Any other doc that names the removed parameters (e.g. `spec-anb-package.md`, `validation.md`) is updated.
      `validation.md` says to delete `validation_out/runs/` before the next statistical validation.
- [ ] `notebooks/analysis.ipynb` no longer refers to tolerance, split or cost.
- [ ] `tests/test_analysis_docs.py` and `tests/test_notebook.py` pass. `pytest` and `NUMBA_DISABLE_JIT=1 pytest`
      pass.

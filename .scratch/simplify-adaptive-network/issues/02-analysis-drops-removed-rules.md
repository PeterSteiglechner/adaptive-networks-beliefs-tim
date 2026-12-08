# 02: Analysis drops the removed rules

**Labels:** ready-for-agent

**What to build:** `anb.analysis` and `anb.analysis.adaptive` stop knowing about tolerance, floor, cost and the
`split` budget. A user selects adaptive runs without those fields. Figure legends name only `static`, `homophilic`
or `strength`, plus the non-default settings and `null` (for example `strength·wmin0.2·null`). The statistics no
longer look for `split`-vs-`strength` pairs.

This ticket lands while `anb.io.ADAPTIVE_DEFAULTS` still contains `tolerance`, `floor` and `cost` (ticket 03 removes
them). The analysis must therefore not depend on those keys being present or absent. Where it iterates over
`ADAPTIVE_DEFAULTS`, it uses only the parameters it labels or selects by.

**Blocked by:** 01 (Merged `w_min` tie rule in `AdaptiveNetwork`)

**Status:** open

- [ ] The selection fields (`Baseline`) and the cell dimensions have no `tolerance`, `floor` or `cost`. Their
      rounding entries are gone.
- [ ] The CLI no longer has the special `float | None` parsing for `tolerance`.
- [ ] Variant labels have no `split`, `tol`, `floor` or `cost` tokens. The rest of the label format is unchanged.
      The label ordering is static, then homophilic, strength, others, each null after its rule.
- [ ] The stats comparisons that pair a `split` rule with `strength` are removed, along with the docstrings that
      describe them.
- [ ] The example-layout ordering (`examples`, F7) drops `split`.
- [ ] Analysis fixtures and expected labels are updated. Tests of the removed labels and comparisons are deleted.
      No new analysis tests.
- [ ] `pytest` and `NUMBA_DISABLE_JIT=1 pytest` pass.

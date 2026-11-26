# 02: Tolerance + split budget

**Labels:** ready-for-agent
**Status:** done
**Blocked by:** 01

**What to build:** `AdaptiveNetwork(tolerance=θ, budget="split")` per spec (A2, stories 1–11, 22–28). Dissent shares oᵢ are weight-based, use raw T < ½ from `seen` and are computed once at the start of each pass. A dissenting tie is frozen while both oᵢ, oₖ ≤ θ. Under `"split"`, dissent weights stay put and similar links are scaled to s⁰ᵢ − Dᵢ (factor 1 if ≤ 0 or no similar links). Under the null, the permuted beliefs feed the classification and the budget.

- [x] Defaults are bit-identical (same RNG draws)
- [x] Tolerated tie unchanged after a step; drifts and gets cut once a partner exceeds θ
- [x] Frozen set independent of agent order
- [x] Split: similar row sums = s⁰ᵢ − Dᵢ at every tracked step of a `Testbed` run, dissent weights untouched, symmetric, zero diagonal
- [x] Dᵢ ≥ s⁰ᵢ leaves the row unscaled
- [x] Null reads permuted beliefs in the classification
- [x] ValueError: θ outside [0, 1], split without tolerance, per-agent θ; tolerance still allowed with `"none"`/`"strength"`
- [x] `_tol{.2f}` / `_split` tokens only for non-defaults, `parse_filename` round-trips, `tolerance` column appended after `rewire_until`
- [x] `docu/adaptive-network.md`: parameters, order of operations, null coverage, tests

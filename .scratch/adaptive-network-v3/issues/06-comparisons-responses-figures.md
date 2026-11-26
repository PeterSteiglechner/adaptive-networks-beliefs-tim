# 06: Comparisons, response shares, figures

**Labels:** ready-for-agent
**Status:** done
**Blocked by:** 05

**What to build:** `compare(selection_a, selection_b, column)` (Mann–Whitney, Holm, Cliff's δ) and `default_comparisons` built from the variants present: each vs static, each rule vs its matched null, split·tol vs strength. A response table that reports consensus and unsettled runs separately. The response-share and social-pull figures as `FigureResult`s produced by `make_all`.

- [x] `compare` on known data: sign and value of δ, Holm-adjusted p
- [x] `consensus` flag: focal majority share at t = 100 ≥ 0.95 (documented default)
- [x] `unsettled` flag from t = 91–100 if stored, else the t = 91 vs t = 100 sign comparison (check and document which)
- [x] Shares computed on the remaining runs, counts reported next to them
- [x] Figures follow `style` and the dataviz palette; `make_all` produces them with a baseline and skips them without one
- [x] Reference stubs updated; docs test passes

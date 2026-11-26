/clear
# Adaptive network v3: tolerance, split budget, structural floor, link cost, and the adaptive analysis in `anb.analysis`

**Labels:** ready-for-agent
**Status:** open
**Blocked by:** none

Background: the first adaptive sweep (`simOut_dynamic_model`) and its analysis, in `docu/adaptive-network-analysis.md`
(alternatives A2, A3, A4, problems P1–P8). The current design is `docu/adaptive-network.md`. This spec records the
decisions from the grilling session of 2026-11-26. It is implemented through the tickets in `issues/`.

## Problem Statement

Every adaptive variant sorts the population into two perfectly segregated camps before the pressure starts. Cutting
dissimilar ties removes the only social force that pushes a misaligned agent towards the pressure side (P1). Without a
budget, homophily is confounded with a 5× stronger coupling, because links are free (P2). The alternatives that
fix this (a tolerance for dissenting ties with a split attention budget, a structural floor, a link cost) exist only
in a throwaway prototype outside the package. That prototype is untested, can't be swept, and doesn't write
filenames the analysis can index. The analysis itself lives in two loose scripts. They hard-code three variant names,
read folders with `os.listdir`, and need a separate static folder passed by hand. They also can't tell runs in global
consensus or unsettled runs apart from real responses (P6).

## Solution

`AdaptiveNetwork` gains three rules, each switched off by default so that every existing run stays bit-identical:

- **Tolerance with a split attention budget (A2).** An agent keeps a dissenting tie unchanged while both partners'
  dissent shares are at most θ. Under `budget="split"`, only the similar ties compete for the rest of the
  agent's attention budget.
- **Structural floor (A3).** The initial ER ties never fall below a floor and are never cut.
- **Link cost (A4).** Every link drifts towards its similarity target minus a cost `c`, so links are no longer free.

`w_min` accepts any float, so "never cut" (`w_min ≤ 0`, including −∞) can be studied. The permutation null applies to
every rule, so each rule family has a matched control. The new parameters are part of the filenames and output
columns, so `anb.analysis` indexes the runs.

The two scripts become an `adaptive` module of `anb.analysis`, with these parts:
- an extract step with a cache;
- variant labels derived from the parameters;
- generic Mann–Whitney/Holm/Cliff's δ comparisons;
- response shares that report consensus and unsettled runs separately;
- figures that `make_all` and the CLI produce when a static baseline folder is given.

The package is checked against the prototype on its 50 seeds once, and then the prototype and the scripts are deleted.

## User Stories

1. As a researcher, I want a `tolerance` parameter θ on `AdaptiveNetwork`, so that agents can keep some ties to the other camp instead of cutting them all.
2. As a researcher, I want θ = None to mean "no tolerance", so that existing runs and filenames are unchanged.
3. As a researcher, I want a dissenting tie (target T < ½) to be frozen while both partners' dissent shares are ≤ θ, so that tolerance is mutual, as in the prototype.
4. As a researcher, I want a dissenting tie to drift and be cut as before once either partner's share exceeds θ, so that too much disagreement still ends ties.
5. As a researcher, I want the dissent shares computed once at the start of each rewiring pass, so that the outcome doesn't depend on the random agent order.
6. As a researcher, I want the dissent share to be weight-based ($o_i = \sum_k A_{ik}[T_{ik} < ½] / s_i$), so that it means "share of attention on people I disagree with".
7. As a researcher, I want `budget="split"`, so that dissenting ties keep their weight and only the similar ties are rescaled to $s^0_i - D_i$.
8. As a researcher, I want `budget="split"` without a tolerance to raise a ValueError, so that I can't run a meaningless combination by accident.
9. As a researcher, I want tolerance to stay allowed with `budget="none"` and `budget="strength"`, so that the negative result (tolerance has no effect under the Sinkhorn budget) stays reproducible.
10. As a researcher, I want the split budget to leave a row unscaled when its dissent weight already reaches $s^0_i$, so that a transient overshoot clears itself through the tolerance rule instead of crashing.
11. As a researcher, I want the split budget to use the same convergence tolerance and RuntimeWarning as the strength budget, so that budget failures are reported the same way.
12. As a researcher, I want a `floor` parameter in [0, 1], so that the initial ER ties stand for structural relations (family, work) that don't fade below a minimum.
13. As a researcher, I want structural ties never to be cut, so that the floor really keeps a cross-camp channel open.
14. As a researcher, I want the set of structural ties fixed at construction and unaffected by the null, so that "structural" means the same thing in every variant.
15. As a researcher, I want the floor applied before the budget, so that the budget's row sums stay exact. The effective floor under a budget is then the floor times the row's scaling, and this is documented.
16. As a researcher, I want floor = 0 to mean "no floor", so that existing runs are unchanged.
17. As a researcher, I want a `cost` parameter c in [0, 1), so that every link drifts towards max(T − c, 0) and links have a maintenance cost.
18. As a researcher, I want the cut rule to read the cost-adjusted target, so that links with T < c + w_min die and density stops growing without a budget.
19. As a researcher, I want the floor to override the cost on structural ties, so that the two rules combine predictably.
20. As a researcher, I want `w_min` to accept any float, including −∞, so that I can switch cutting off entirely.
21. As a researcher, I want `w_min ≤ 0` documented as "no cutting", so that I know every value ≤ 0 behaves the same (weights never go below 0).
22. As a researcher, I want `null=True` to work with tolerance, the split budget, the floor and the cost, so that every rule family has a matched permutation null.
23. As a researcher, I want the null's permuted beliefs to feed the dissent classification and the split budget as well as the drift, so that the null breaks only the belief alignment and nothing else.
24. As a researcher, I want the new parameters in the filename (`_tol`, `_floor`, `_cost`, `_split`, and `_wmin` with values ≤ 0 and `-inf`) only when they're not at their defaults, so that existing names and folders still parse unchanged.
25. As a researcher, I want `parse_filename` to invert the new names, so that `anb.analysis` can select runs by the new parameters.
26. As a researcher, I want the new parameters appended after the existing adaptive columns, so that existing column orders don't move.
27. As a researcher, I want invalid values (θ outside [0, 1], floor outside [0, 1], cost outside [0, 1), split without tolerance) rejected at construction with a clear message, so that a sweep fails early.
28. As a researcher, I want every new parameter to be a uniform scalar, so that runs keep a legacy filename (per-agent values raise ValueError, as for the existing adaptive parameters).
29. As a researcher, I want the package rules checked once against the prototype's 50-seed results before the prototype is deleted, so that I know the numbers in the analysis doc still hold.
30. As a researcher, I want the outcome of that check written into the analysis doc, so that the record survives the deletion.
31. As a researcher, I want the adaptive analysis to be a module of `anb.analysis`, so that it shares indexing, selection, output and the CLI with the paper figures.
32. As a researcher, I want the analysis to find runs through the folder index, not through filenames hard-coded in the script, so that it works on any sweep folder.
33. As a researcher, I want a `--baseline <folder>` option for the CLI and for `make_all`, so that the static runs can live in a separate folder.
34. As a researcher, I want the adaptive figures to be skipped with `FigureNotApplicable` when there is no baseline or no adaptive run, so that `make_all` keeps working on paper-only folders.
35. As a researcher, I want variant labels derived from the parameters (e.g. `split·tol0.3·null`), so that new rules appear in tables and figures without code changes.
36. As a researcher, I want the extract step cached per run folder, so that the ~40-minute read of the `.npz` files happens once.
37. As a researcher, I want the cache invalidated when the folder's runs change, so that I never analyse stale summaries.
38. As a researcher, I want a generic `compare(selection_a, selection_b, column)` with Mann–Whitney, Holm correction and Cliff's δ, so that I can test any pair of variants.
39. As a researcher, I want a default set of comparisons built from the variants present (each variant vs static, each rule vs its matched null, split·tol vs strength), so that the standard tests run without configuration.
40. As a researcher, I want runs in global consensus, and runs still unsettled in t = 91–100, reported separately from the response shares, so that the shares aren't dominated by artefacts.
41. As a researcher, I want the state-before-pressure table (cross share, strength, density, components, assortativity, extremity, consensus, $H_{soc}$, max weight) for every variant, so that I can see the network each rule produces.
42. As a researcher, I want the response-share figure and the social-pull figure as `FigureResult`s, so that they are saved and reported like the paper figures.
43. As a researcher, I want the static runs' social field reconstructed from `Hsoc` as before, so that the static baseline needs no snapshots.
44. As a researcher, I want the adaptive functions documented in the analysis-package reference, with stubs checked by the docs test, so that the reference stays complete.
45. As a researcher, I want the design doc extended with the new rules and their tests, so that the model description matches the code.
46. As a researcher, I want the analysis doc's alternatives and reproduce sections rewritten for the package, and signed ties (A7) marked as rejected because the original model has no negative ties, so that the doc reflects the decisions.
47. As a maintainer, I want the prototype, the two loose scripts and the prototype pickle deleted once the check is recorded, so that there is one source of truth.
48. As a maintainer, I want all defaults bit-identical to today's kernel (same RNG draws), so that existing results and tests stay valid.

## Implementation Decisions

**`AdaptiveNetwork` (network module)**
- New constructor parameters: `tolerance: float | None = None`, `floor: float = 0.0`, `cost: float = 0.0`. `budget` also
  accepts `"split"`. `w_min` validation is relaxed to any float (−∞ allowed). Weights stay ≥ 0 at all times.
- The rewiring kernel takes the new parameters as plain values. At their defaults it must make exactly the same
  RNG draws and arithmetic as today.
- **Target.** $T'(δ) = \max(T(δ) - c, 0)$. The drift and the cut rule both read $T'$. The cut rule is unchanged otherwise: a link
  ending below `w_min` is set to 0 if it decreased or if $T' <$ `w_min`.
- **Tolerance.** At the start of a pass, compute $o_i$ for every agent from the `seen` beliefs (permuted under the null),
  with "dissent" meaning $T < ½$. Use the raw similarity T for the classification, not the cost-adjusted one, so that the
  cost doesn't turn every weak tie into dissent. When a pair is visited, an existing link (weight > 0) with T < ½ is
  skipped entirely (no drift, no cut) if $o_i \le θ$ and $o_k \le θ$. Pairs at weight 0 are handled as today.
- **Structural floor.** At construction the network stores the boolean mask of initial links. After a structural
  pair drifts, its weight is `max(new, floor)` and the cut is skipped. With `floor = 0` the mask is unused, and behaviour
  matches today.
- **Order of operations in `update`:** the rewiring pass (drift, tolerance, floor, cost, cut), then the budget
  (`"strength"`: the existing symmetric Sinkhorn over all links; `"split"`: see below).
- **Split budget.** Classify each existing link as dissent (T < ½, from the same `seen`) or similar. Dissent weights
  are left unchanged. $D_i$ is the dissent row sum, and the similar sub-matrix is scaled symmetrically towards
  $r_i = s^0_i - D_i$. Rows with $r_i \le 0$ or without similar links get factor 1. The scaling uses the same iteration limit,
  relative tolerance and RuntimeWarning as the existing strength scaling, applied to the similar sub-matrix. The
  existing helper should be generalised to take a target vector and a mask, not duplicated.
- **Validation:** `tolerance` is None or in [0, 1]. `floor` is in [0, 1]. `cost` is in [0, 1). `budget="split"` requires a
  tolerance. All of them raise ValueError.
- **Null:** unchanged mechanism (one permutation per step). The permuted vector is passed to the classification and to the
  split budget as well.

**Naming and columns (io module)**
- `ADAPTIVE_DEFAULTS` gains `tolerance=None`, `floor=0.0`, `cost=0.0`, appended after `rewire_until`.
- Suffix tokens, only for non-default values: `_split` (alternative to `_budget`), `_tol{.2f}`, `_floor{.2f}`,
  `_cost{.3f}`. `_wmin{.3f}` also accepts values ≤ 0, and `-inf`. Values that wouldn't round-trip at that precision raise
  ValueError, as the existing `phi` rule does.
- `parse_filename` gets the matching regexes. Existing names parse to the defaults.

**Analysis (`anb.analysis`, new `adaptive` module)**
- Public functions: an extract function (folder index → per-run frame and per-agent frame, cached), `variant_label`,
  `compare`, `default_comparisons`, a state table, a response table and figure, and a social-pull figure.
- The extract logic moves from the script: belief and network statistics at t = 0/1/100/200, the static social field
  reconstructed from `Hsoc`, and agent rows for misaligned agents. It is parallelised with joblib and stays I/O-bound.
- The cache lives under the output folder. Its key is the run folder plus a fingerprint of the indexed file list (names,
  sizes, mtimes).
- `make_all` and the CLI take an optional baseline folder, indexed alongside the main one for the adaptive figures
  only. With no baseline folder, or with no adaptive runs, the adaptive figures raise `FigureNotApplicable`.
- Response shares: a run is flagged `consensus` if its focal majority share at t = 100 is ≥ a threshold (default 0.95,
  documented), and `unsettled` if any agent's focal sign changes in t = 91–100 with s = 0 dynamics still running. Shares
  are computed on the other runs, and both counts are reported next to the shares. Whether t = 91–100 can be read from the
  ensemble output has to be checked: if those rows aren't stored, use the t = 91 vs t = 100 snapshot sign comparison.
- Figures follow the existing `style` module and dataviz palette, and return `FigureResult`.

**Docs**
- `docu/adaptive-network.md`: the new parameters, the order of operations, the null coverage, and the new §6 tests.
- `docu/adaptive-network-analysis.md`: §4 (alternatives) rewritten to point at the package parameters, with the result of
  the prototype check. §6 (Reproduce) uses `python -m anb.analysis … --baseline …`. A7 marked as rejected.
- `docu/analysis-package.md`: reference stubs for the adaptive module and the baseline option.

## Testing Decisions

- Good tests check external behaviour through the highest existing seam: the state of the adjacency after
  `AdaptiveNetwork.update` on a hand-built network and `AgentState`, the output of a `Testbed` run, the result of a name
  round-trip, or the frames and figures of the public analysis functions. They don't test private kernel helpers.
- **Seams used (all existing, no new ones):**
  1. `AdaptiveNetwork.update(state, t, rng)` on small hand-built networks (prior art: the adaptive rewiring and adaptive
     controls tests).
  2. `Testbed.run` for integration properties: bit-identical defaults, split row sums at every tracked step, symmetry,
     zero diagonal (prior art: the adaptive controls and static-output tests).
  3. `legacy_filename` / `parse_filename` / `parameter_columns` (prior art: the adaptive filenames tests).
  4. The public `anb.analysis` functions and `make_all` on a synthetic folder built by the shared sim-folder helper,
     extended with adaptive variants and a baseline folder (prior art: the analysis social and runner tests).
- **Model tests:**
  - defaults are bit-identical to the current kernel;
  - a tolerated dissenting tie is unchanged after a step, and the same tie drifts and gets cut once a partner's share exceeds θ;
  - shares come from the start of the pass, so the result doesn't depend on the agent order (two orders, same frozen set);
  - under the split budget, similar row sums equal $s^0_i - D_i$ and dissent weights are untouched;
  - split without tolerance raises;
  - $D_i \ge s^0_i$ leaves the row unscaled;
  - structural ties never go below the floor and are never cut, and acquired ties are cut as usual;
  - the cost cuts links with T < c + w_min and lowers the stationary weight to T − c;
  - `w_min ≤ 0` and `w_min = −∞` never cut;
  - the null reads permuted beliefs in the tolerance classification;
  - each validation error.
- **Analysis tests:**
  - `variant_label` for each combination;
  - `compare` on known data (the sign and value of δ, Holm);
  - the consensus and unsettled flags on constructed runs;
  - the cache is reused and then invalidated after a file changes;
  - `make_all` produces the adaptive figures with a baseline and skips them without one;
  - the docs stubs test covers the new reference entries.
- **One-off prototype check** (not a permanent test): run the package version of tolerance θ = 0.1 / 0.3 + split, tolerance
  θ = 0.3 + strength, floor 0.2 + strength, and per-step null + strength. Use the base cell, s ∈ {0, 2, 4, 8} and seeds 0–49.
  Compare with the prototype pickle using Mann–Whitney on the resistance share and on the cross share at t = 100.
  Small differences are expected, because the dissent shares are now computed at the start of the pass. Record the
  table in the analysis doc.
- Everything must also pass with `NUMBA_DISABLE_JIT=1`.

## Out of Scope

- Signed ties, negative weights and repulsion (A7). The original model has no negative ties.
- The degree-cap / slots form of link costs (A4 b).
- The fixed-permutation null, and the replayed-network null (A1, later).
- The richer similarity measures (A6), the two-sided tolerance band and heterogeneous θ (A2 extensions).
- Per-step scalar logging, extra snapshot times, and a summary written at simulation time (the rest of A8).
- Block-level outcomes (the share of a camp that flips vs s/ρ).
- Running the suggested next sweep. This spec delivers the code that sweep needs.
- Any change to `ANBmodel.py` or the frozen legacy `analyse_*.py` scripts.

## Further Notes

- Deletions after the prototype check: `.scratch/adaptive-network-v2/`, the empty `.scratch/adaptive-network/`,
  `analyse_adaptive_extract.py`, `analyse_adaptive_network.py`, and `figs/adaptive/prototype.pkl`. These scripts are not
  frozen references the way the legacy `analyse_*.py` are.
- Under `budget="strength"`, the cost is largely absorbed by the scaling, and mostly shifts where links get cut. This is
  documented, not prevented.
- `w_min ≤ 0` without a budget densifies the network (the F4 mechanism). This is documented as such.
- Delete this folder once the feature has shipped (CLAUDE.md issue-tracker convention).

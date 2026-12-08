# Simplify the adaptive network: drop tolerance, split budget and cost; merge floor and `w_min` into one threshold

**Labels:** ready-for-agent
**Status:** open
**Blocked by:** none

Background: the v3 rules (tolerance, split budget, structural floor, link cost) are described in
`docu/adaptive-network.md` §2.3a/§2.4 and evaluated in `docu/adaptive-network-analysis.md` (A2–A4, problems P1–P8).
This spec records the decisions from the grilling session of 2026-12-08, after a meeting with the supervisor. It is
implemented through the tickets in `issues/`.

## Problem Statement

The adaptive network has become too complex to explain and to sweep. Besides the core rule (φ, d, σ, K, q, discovery,
budget, null, `rewire_until`) it carries a tolerance θ that freezes dissenting ties, a split attention budget that
only works together with the tolerance, a link cost c, a structural floor f and a cut-off `w_min`. Five extra
knobs multiply the sweep, make every result conditional on a long list of settings, and are hard to defend in the
thesis. The supervisor and I agreed to cut the tolerance (the freeze of dissenting ties), the cost, and with them
the split budget. The floor and `w_min` are two thresholds on the same tie weight and should become one.

The old adaptive output folders (`simOut_dynamic_model_v1`, `simOut_dynamic_model_v2`) have already been deleted.
New simulations will be run with the simplified model, so there is no compatibility with old adaptive runs to keep.

## Solution

`AdaptiveNetwork` loses `tolerance`, `cost`, `floor` and the `"split"` budget. One parameter, `w_min`, now does both
jobs, as "the smallest tie weight that counts":

- **Structural ties** (the links of the initial Erdős–Rényi network) never fall below `w_min` and are never cut.
  This protection is always on.
- **Acquired ties** (formed during rewiring) are cut by the existing rule: a tie that ends below `w_min` is set to
  0 if it decreased in this update or its target T is below `w_min`. Only a tie heading for T ≥ `w_min` may sit
  below `w_min` while it grows.

`w_min` must satisfy 0 < `w_min` ≤ 1, defaults to 0.1, and the "never cut" mode (`w_min` ≤ 0, `-inf`) is gone.
The budget is `"none"` or `"strength"`. The clamp at `w_min` acts before the Sinkhorn scaling, as the floor did, so
under `"strength"` a structural tie can end up below `w_min` after scaling: `w_min` is a floor on the raw drift, not
on the scaled weight. Filenames, the parser, the parameter columns, the analysis labels and selection, the
docs and the notebook follow. The analysis history of the removed rules stays as a record of why they were dropped.

## User Stories

1. As the researcher, I want the adaptive network to have one threshold `w_min` instead of a floor and a cut-off, so that I can explain the tie rule in one sentence.
2. As the researcher, I want initial ties never to fall below `w_min` and never to be cut, so that every agent keeps some exposure to its original contacts and the network keeps a counter-pressure against segregation.
3. As the researcher, I want acquired ties to be cut exactly as before (below `w_min` and decreasing, or target below `w_min`), so that the network does not fill up with tiny links.
4. As the researcher, I want a new similar tie to be able to grow from 0 through the range below `w_min`, so that link formation still works with `w_min` = 0.2.
5. As the researcher, I want the structural protection to be always on, so that there is no extra switch to sweep.
6. As the researcher, I want `w_min` to default to 0.1, so that a run without arguments uses a meaningful floor.
7. As the researcher, I want `w_min` ≤ 0, `-inf`, `+inf`, NaN, values above 1 and per-agent arrays to raise a `ValueError`, so that a misconfigured sweep fails at construction instead of producing a densified network.
8. As the researcher, I want passing `tolerance`, `cost` or `floor` to `AdaptiveNetwork` to fail as an unknown keyword, so that an old sweep configuration cannot silently run with the parameters ignored.
9. As the researcher, I want `budget="split"` to raise a `ValueError` listing `"none"` and `"strength"`, so that I see which budgets remain.
10. As the researcher, I want `budget="strength"` to keep holding each agent's strength at its initial value, so that homophily changes whom an agent listens to but not how much social pressure it feels.
11. As the researcher, I want `budget="none"` to stay, so that I keep the contrast in which agents can escape social pressure.
12. As the researcher, I want the clamp at `w_min` to stay before the budget scaling and to be documented that way, so that I know a scaled structural tie may sit below `w_min`.
13. As the researcher, I want the structural mask to stay the initial ER links and to ignore the null, so that the null and the homophilic rule protect the same ties.
14. As the researcher, I want the permutation null to keep working unchanged on the remaining rule, so that I can still separate homophily from having a dynamic network at all.
15. As the researcher, I want φ = 0 to stay bit-identical to the static `ErdosRenyiNetwork` with the same seed, so that the static limit remains the reference.
16. As the researcher, I want `rewire_until` to stay, so that I can still freeze the network before the pressure (timescale separation, A5).
17. As the researcher, I want filenames without `_tol`, `_split`, `_cost` or `_floor` tokens, so that names stay short and only contain parameters that exist.
18. As the researcher, I want a `_wmin{.3f}` token only when `w_min` differs from 0.1, so that default runs keep the short name.
19. As the researcher, I want `parse_filename` to read back exactly what `legacy_filename` writes for every remaining parameter, so that `anb.analysis` can index new sweep folders.
20. As the researcher, I want the saved CSV to have no `tolerance`, `floor` or `cost` columns, so that the output only describes the current model.
21. As the researcher, I want the analysis variant labels to be `static`, `homophilic` or `strength`, plus the non-default settings and `null`, so that figure legends no longer mention removed rules.
22. As the researcher, I want the analysis selection (`Baseline`/cell dimensions) to have no tolerance, floor or cost fields, so that selecting runs needs fewer arguments.
23. As the researcher, I want the adaptive comparisons in `anb.analysis.adaptive` that pitted `split` against `strength` to be removed, so that the analysis does not look for variants that can no longer exist.
24. As the researcher, I want the example-layout ordering (`examples`) to drop `split`, so that F7 orders the remaining variants consistently.
25. As the researcher, I want the filename-repair tool to stop handling `tolerance`, `floor` and `cost`, so that it matches the current naming scheme.
26. As the researcher, I want the defaults golden file regenerated from the new code, so that the new default dynamics are locked bit for bit against accidental changes.
27. As the researcher, I want every test of the removed rules deleted and the floor/cut tests rewritten for the merged `w_min`, so that the suite tests exactly the model that exists.
28. As the researcher, I want the suite to pass with and without `NUMBA_DISABLE_JIT=1`, so that the kernel stays debuggable.
29. As the researcher, I want `docu/adaptive-network.md` to describe only the simplified rule (parameter table, order within a step, naming, testing), so that the design doc is the current truth.
30. As the researcher, I want the analysis doc to keep the prototype tables and A2/A4 with a note "tested, removed in v4 to reduce parameters", so that the thesis can explain why the rules were dropped.
31. As the researcher, I want the parameter cheatsheet, `running-simulations.md` and `analysis-package.md` to drop the removed parameters and state the new `w_min` default and range, so that I configure sweeps from correct docs.
32. As the researcher, I want the notebook to stop referring to tolerance, split and cost, so that it runs on the new output.
33. As the researcher, I want σ, K and q to stay code parameters with their defaults, fixed in the sweep configuration rather than removed, so that further cuts remain a decision for the supervisor.
34. As a future agent, I want the kernel signature to carry only the remaining parameters, so that the rewiring pass is easier to read and change.

## Implementation Decisions

- **Network module (`AdaptiveNetwork` and its rewiring kernel).**
  - Constructor parameters: `adjacency, link_prob, phi, d, sigma, w_min, discovery, K, q, budget, null,
    rewire_until`. `tolerance`, `floor` and `cost` are removed from the signature (not deprecated), so passing them
    is a `TypeError`.
  - `BUDGET = ("none", "strength")`.
  - `w_min` validation: a single finite number with 0 < `w_min` ≤ 1; anything else raises `ValueError`.
  - Default `w_min = 0.1`; the other defaults stay (φ 0.05, d 0.5, σ 0.1, K 2, q 0.5, `"sampled"`, `"none"`, no null,
    no `rewire_until`).
  - The structural mask (initial links, boolean) stays an attribute and is always used.
  - Drift of one pair: `new = old + φ (T − old)`; if the pair is structural, `new = max(new, w_min)` and it is never
    cut; otherwise, if `new < w_min` and (`new < old` or `T < w_min`), `new = 0`. T is the raw similarity (no cost).
  - The dissent mask, the dissent shares and the split branch in `update` are deleted. `update` is: rewiring pass
    (unless φ = 0 or past `rewire_until`), then Sinkhorn scaling for `"strength"`. The scaling helper keeps its
    mask argument but is only called with the existing links.
  - The kernel no longer returns the seen beliefs if nothing uses them (implementer's choice; the null still draws
    its permutation in the same place, so the RNG order of the remaining draws is unchanged).
- **IO module (naming and columns).**
  - `ADAPTIVE_DEFAULTS` loses `tolerance`, `floor`, `cost`, and `w_min` becomes 0.1. Column order of the appended
    parameters follows it.
  - `legacy_filename`: budget token is `_budget` for `"strength"` only; `_tol`, `_floor`, `_cost` are no longer
    written; `_wmin{.3f}` only when `w_min` rounded to 3 places differs from 0.100; the lossless check stays.
    Negative and `-inf` `w_min` naming is removed (they can no longer be constructed).
  - `parse_filename`: the regex loses the `_split`, `_tol`, `_floor`, `_cost` groups and the negative/`-inf`
    `w_min` alternatives. A name with one of the removed tokens simply does not parse as an adaptive run.
- **Filename-repair tool:** drops `tolerance`, `floor`, `cost` from its float list and special cases.
- **Analysis (`anb.analysis`, `anb.analysis.adaptive`).** Selection fields and cell dimensions lose `tolerance`,
  `floor`, `cost`; the CLI's `float | None` tolerance parsing goes; variant labels lose `split`, `tol`, `floor`,
  `cost`; stats comparisons involving `split` go; example ordering drops `split`. Label format otherwise unchanged
  (`strength·wmin0.2·null`).
- **Ordering within a step** is unchanged: belief sweep, rewiring pass (drift, clamp/cut), then budget scaling.
  The clamp at `w_min` comes before the budget.
- **ADRs:** ADR-003 (second Numba call per step) still holds; nothing in it depends on the removed rules.
- **`ANBmodel.py` stays frozen**; nothing in this spec touches it.

## Testing Decisions

- Good tests check external behaviour at existing seams: what `AdaptiveNetwork.update` does to an adjacency, what a
  filename round-trips to, what a `Testbed` run writes. No tests of private kernel helpers.
- **Seam 1, `AdaptiveNetwork` (constructor + `update(state, t, rng)`)** on small hand-built adjacencies, as in the
  existing adaptive-rules tests:
  - structural ties end ≥ `w_min` after any number of steps and are never cut, including when their target is ~0;
  - acquired ties below `w_min` are cut when decreasing or when T < `w_min`, and survive while growing towards
    T ≥ `w_min` (with `w_min` = 0.2 and small φ, so the growth phase below the threshold is exercised);
  - the structural mask is the initial links and ignores the null;
  - the clamp is applied before the budget (a structural tie may end below `w_min` under `"strength"`);
  - validation: `w_min` ∈ {0, −0.1, `-inf`, `+inf`, NaN, 1.5, an array} raises; `w_min` = 1 is accepted;
    `budget="split"` raises; `tolerance=`, `cost=`, `floor=` raise `TypeError`;
  - existing invariants keep running: symmetry, zero diagonal, non-negativity, weights in [0, 1] without budget,
    each pair updated at most once per step, `"strength"` row sums near `s⁰`, null target distribution.
- **Seam 2, `legacy_filename` / `parse_filename`:** round-trip for the remaining parameters; no `_wmin` token at
  0.1, a token at other values; non-round-tripping `w_min` raises; names with the removed tokens are not parsed as
  adaptive runs. Prior art: the existing adaptive filename and lossless-filename tests.
- **Seam 3, `Testbed` run:** the regenerated golden file reproduces the new default adjacencies and RNG stream bit
  for bit (to an ulp without the JIT); the saved CSV has no `tolerance`/`floor`/`cost` columns; φ = 0 stays
  bit-identical to `ErdosRenyiNetwork`. Prior art: the defaults-golden test and the static-limit test.
- Analysis label and selection tests shrink with the code; no new analysis tests beyond updating fixtures and
  expected labels.
- Deleted: every tolerance, split, dissent-share, cost, `w_min` ≤ 0/`-inf` test, and the floor tests in their old form.
- `pytest` and `NUMBA_DISABLE_JIT=1 pytest` both pass.

## Out of Scope

- Removing or fixing σ, K, q, `discovery="dense"` or `null` in code. They are fixed in the sweep configuration;
  further cuts are for the supervisor.
- A switch to turn the structural protection off.
- Re-clamping structural ties after the budget scaling, or capping budget weights.
- Comparison with or migration of the deleted v1/v2 adaptive output; no backward compatibility for old adaptive
  filenames or columns.
- Running and analysing the new sweep (suggested first sweep: `w_min` ∈ {0.05, 0.1, 0.2} × budget ∈ {none,
  strength} × null ∈ {False, True}, with σ, K, q at their defaults).
- Any change to `ANBmodel.py` or the frozen `analyse_*.py` scripts.

## Further Notes

- Changing the default changes the default dynamics on purpose; the golden file is regenerated in the same change
  and the commit message says so.
- With `w_min` = 0.1 instead of 0.01, acquired ties die earlier than in v2, and under `"none"` structural ties keep a
  non-negligible weight. Neither has been measured yet; the first new sweep is the check.
- `validation_out/runs/` caches run summaries keyed by the model; delete it after this change before running the
  statistical validation.
- The prototype tables in `docu/adaptive-network-analysis.md` were produced with `w_min` = 0.01 and the old floor
  0.2 as separate parameters; the note on removal should say that they are not reproducible with the v4 code.

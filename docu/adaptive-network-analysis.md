# Adaptive network: analysis of the first sweep, problems, and alternatives

**Status:** analysis of `simOut_dynamic_model` (2026-11-25). Design under test: [adaptive-network.md](adaptive-network.md).
The analysis now lives in `anb.analysis.adaptive` (§6). The alternatives of §4 are implemented as parameters of
`AdaptiveNetwork`, after a throwaway prototype (50 seeds) had shown that they work. The figures are in
`docu/img/adaptive-analysis/`. These PNGs are frozen snapshots from the (deleted) prototype analysis scripts; the package
regenerates the same content under other names (§6: F2 is `adaptive_responses`, F3 is `adaptive_pull`).

**v4 note (2026-12-08).** The tolerance, the split budget, the link cost and the separate structural floor were
**tested and removed in v4 to reduce parameters**. `AdaptiveNetwork` now has one threshold `w_min` (default 0.1,
0 < `w_min` ≤ 1) that protects the initial ties like the floor and cuts acquired ties like the old cut-off. This file
keeps the history of the removed rules (the prototype tables, A2–A4) as a record of why they were dropped. The tables
were produced with `w_min` = 0.01 and a separate floor of 0.2 (A3), so they **cannot be reproduced with the v4 code**,
and the parameters named in them (`tolerance`, `cost`, `floor`, `budget="split"`) no longer exist.

## TL;DR

1. **Every adaptive variant sorts the population into two perfectly segregated camps before the pressure starts.**
   At t = 100 the share of link weight between agents with opposite focal signs is 0.000 (homophilic), 0.004
   (budget) and 0.025 (null), against 0.400 in the static model. All 84 cell × pressure comparisons are
   significant, with Cliff's δ = −1 (complete separation).
2. **This removes exactly the counter-pressure you were worried about.** In ANB, social influence only
   assimilates. The *only* social force that pushes a misaligned agent towards the pressure side comes from
   neighbours who already hold the other belief. Once those ties are cut, the social input becomes a pure
   echo-chamber pull ($H_{soc} = -0.332 \approx -\rho$, its minimum, against −0.061 static).
3. **Without a budget, homophily is confounded with a 5× stronger social coupling.** Strength grows from 9.9 to 52.9
   (density 0.10 → 0.56: each camp becomes a clique). Resistance is ≈ 1 up to s = 8. Responses happen per camp,
   all or nothing: a camp flips iff $s > \rho\,(n_{camp}-1)$, and resilience is ≈ 0 at every s.
4. **The current null is not a valid control.** Its targets are redrawn every step, so links almost never decay
   to the cut-off. The network fills up (density 0.95, strength 81.5) and the population reaches global
   consensus in 92 of 100 seeds. Its response shares are artefacts.
5. **A budget-matched null fixes this and gives a clean result.** Under `budget="strength"`, the nulls (per step
   or fixed permutation) give the same resistance as the static model (s = 4: 0.30 vs 0.30, p = 0.9). Homophily
   under the budget raises it to 0.62 (δ = +0.94, p < 1e-15). So *a dynamic network as such* does nothing, and
   the whole effect is homophilic sorting.
6. **Your "keep the dissenting link" idea works, but only with a two-compartment budget.** A tolerance rule
   (dissenting ties are kept while their share is ≤ θ) has no effect under the current Sinkhorn budget. The
   dissenting ties are not cut, but new similar ties dilute them (cross share 0.004). With a *split budget*
   (dissenting ties keep their weight, and only the similar ties are rescaled to the rest of $s^0_i$), θ = 0.3
   keeps 18 % cross-camp weight. Resistance at s = 4 drops from 0.62 to 0.46, and resilience recovers from 0.15
   to 0.34. θ is then a single dial between the segregated network and the static one.

## 1. Data

| Folder | Content |
|---|---|
| `simOut_dynamic_model` | 3 network variants × 14 paper cells (ω0, ε, μ, `fixedBNat100`) × 6 pressures × 100 seeds = 25 200 runs, each with a `.npz` |
| `simOut_new_model` | the same 14 × 6 × 100 runs on the static `ErdosRenyiNetwork` (baseline) |

All adaptive runs use the defaults φ = 0.05, d = 0.5, σ = 0.1, K = 2, q = 0.5, w_min = 0.01, sampled discovery,
and no `rewire_until`. The variants are **homophilic** (`budget="none"`), **budget** (`budget="strength"`) and
**null** (`null=True`, `budget="none"`). Seeds match across folders, so a seed has the same initial beliefs and
the same initial ER network in every variant.

"Base cell" means ω0 = 0.2, ε = 1, μ = 0, BN not frozen. The tests run over all 14 cells × 5 pressures
(s > 0). Each one is a Mann–Whitney U test on the per-seed shares (unpaired, which is conservative given the
shared seeds), with Holm correction within each family and Cliff's δ as the effect size.

## 2. Findings

### F1. The state before the pressure (t = 100, base cell, mean over 100 seeds)

| | static | homophilic | budget | null |
|---|---|---|---|---|
| opposite-sign share of link weight | 0.400 | **0.000** | **0.004** | 0.025 |
| mean strength $s_i$ | 9.9 | **52.9** | 9.9 | **81.5** |
| link density | 0.10 | 0.56 | 0.54 | **0.95** |
| connected components | 1 | 1.69 | 1.42 | 1 |
| focal assortativity (Newman r) | ≈ 0 | 1.000 | 0.985 | 0.68 |
| share extreme ($\lvert x_{foc}\rvert \ge 0.9$) | 0.82 | 1.00 | 0.92 | 0.99 |
| majority share (consensus) | 0.65 | 0.65 | 0.63 | **0.98** |
| $H_{soc}$ (min is −ρ = −0.333) | −0.061 | −0.332 | −0.306 | −0.317 |
| largest weight seen (budget: uncapped) | 1 | 1 | 1.81 (max 10.0) | 1 |

Across all cells (H7/H8: 84/84 tests significant, δ = −1), both homophilic variants destroy the cross-cutting ties.
The homophilic variant also makes everyone extreme (H10: 84/84, δ = +1). Segregation is fast. In a detailed
trace of one seed (budget, seed 3), the cross share falls from 0.47 at t = 0 to 0.13 at t = 20 and to 0.002 at
t = 50. The network is sorted long before the pressure arrives.

The camps are not separated by a few weak ties: in the homophilic variant they are disconnected in 69 % of the
runs (components ≥ 2).

### F2. Responses (base cell, share of misaligned agents)

![Responses](img/adaptive-analysis/responses_base.png)

| s | compliant: static / homo / budget / null | resilient | resistant |
|---|---|---|---|
| 1 | 0.08 / 0.00 / 0.02 / 0.14 | 0.03 / 0.00 / 0.00 / 0.00 | 0.88 / 1.00 / 0.98 / 0.86 |
| 2 | 0.14 / 0.00 / 0.05 / 0.14 | 0.11 / 0.00 / 0.00 / 0.00 | 0.74 / 1.00 / 0.95 / 0.86 |
| 4 | 0.28 / 0.00 / 0.22 / 0.14 | 0.42 / 0.00 / 0.15 / 0.00 | 0.30 / 1.00 / 0.63 / 0.86 |
| 8 | 0.36 / 0.14 / 0.34 / 0.14 | 0.60 / 0.00 / 0.61 / 0.00 | 0.04 / 0.86 / 0.05 / 0.86 |
| 16 | 0.37 / 0.78 / 0.35 / 0.28 | 0.63 / 0.00 / 0.66 / 0.00 | 0.00 / 0.22 / 0.00 / 0.72 |

Hypothesis tests over all cells:

| Hypothesis | Significant (Holm 5 %) | median δ | Reading |
|---|---|---|---|
| H1 resistance homophilic > static | 68/70 | +0.80 | strong, everywhere except at the top pressures with a strong static BN |
| H4 resistance homophilic > budget | 64/70 | +0.71 | most of the "homophilic" effect is the strength growth, not the sorting |
| H2 resistance budget vs static | 31/70 | +0.03 | strong at s ≤ 2 (δ ≈ 0.5–1.0) and at s = 4 for μ ≤ 0.005. It vanishes at s ≥ 8, for μ ≥ 0.01 at s = 4, and for the static-BN cells (ε = 0, δ ≈ 0) |
| H6 compliance budget < static | 56/70 | −0.34 | fewer lasting changes under the budget |
| H5 resilience budget vs static | 55/70 | 0.00 (−0.99…+0.47) | lower at moderate s, slightly higher at high s |
| H3 resistance homophilic vs null | 33/70 | −0.06 | not interpretable, because the null is degenerate (F4) |
| H9 consensus null > static | 78/84 | +0.97 | the null drives the population to consensus |

The budget effect vanishes when the BN cannot learn (ε = 0). That fits the reading that, in the budget variant,
the echo chamber works mostly by entrenching the belief network (the focal belief never gets challenged, so it
becomes coherent with the rest). With the raw social pull alone it would not vanish. This is a hypothesis
worth a targeted test (e.g. `fixedBNat100`-style freezing at t = 50 instead of 100).

### F3. Mechanism: the social pull that holds misaligned agents

![Social pull](img/adaptive-analysis/field_vs_response.png)

The pull towards the old side, $-\rho\sum_k A_{ik}x^{(k)}_{foc}$, at t = 100 for misaligned agents (mean):
static 0.6, budget 3.2, homophilic 17.6, null 26.5. In the static model many misaligned agents already
feel a net pull *towards* the pressure side, from their aligned neighbours (the box crosses 0). That pull is what
the adaptive variants remove. In the budget variant every agent's whole budget pulls back
($\rho s^0_i \approx 3.3$), which is the maximum possible.

**Homophilic camps respond as blocks.** A camp is a clique of weight ≈ 1, so its pull is
$\rho\,(n_{camp}-1)$. In the base cell (s ∈ {4, 8, 16}), whenever $s > \rho\,(n_{camp}-1)$ the misaligned camp flipped
(57/57 runs). Below that threshold it resisted in 208/243 runs. At s = 16, 78 runs have compliance share
exactly 1, 19 have 0, and 3 fall in between. Resilience is 0 at every s: a camp that flipped together has nobody
left to pull it back. **The response classification measures camp size, not individual agents.**

### F4. The null is degenerate

* Per step, the null's targets come from a fresh permutation, so each pair's target is ≈ 0 or ≈ 1 at random. A link
  born at weight φT ≈ 0.05 must decay in about $\ln(0.2)/\ln(0.95) \approx 31$ consecutive low-target steps
  before it drops below w_min, with probability ≈ $2^{-31}$. So links are practically never cut, and the network
  grows to density 0.95.
* At strength ≈ 80, the coupling forces global consensus: 50/100 seeds end all positive (no misaligned agents,
  excluded from the shares), 42 all negative (everyone misaligned, nobody can flip at s ≤ 8), and 7 have not
  settled at t = 100.
* Its flat "compliance" of 0.14 for s = 1…8 comes from those 7 unsettled runs converging to + after t = 100
  whatever s is. It is 0.08 at s = 0 too.
* The prototype's fixed-permutation null (one permutation per run, persistent fake partners) degenerates
  in the same way without a budget (density 0.92, consensus 0.96). The problem is not only the redrawing. Any
  rule without link costs densifies when the beliefs it reads don't sort into camps.

### F5. Budget variant

* The budget holds: the worst row-sum deviation at t = 100 is 0.07 %.
* But the support still grows to density 0.54, so attention is spread thin across a whole camp (mean weight 0.18).
  The weights are uncapped: max weight 1.8 on average and 10.0 at worst (one agent with one remaining tie).

## 3. Problems with the current design

| # | Problem | Evidence | Consequence |
|---|---|---|---|
| P1 | **Cutting removes the only counter-pressure.** Dissimilar ties always decay, with no floor and no tolerance | F1, F3 | Every homophilic run becomes an echo chamber before t = 100, and the pressure meets a sorted population |
| P2 | **No cost or capacity for links** (`budget="none"`) | strength ×5.3, cliques | Homophily is confounded with stronger coupling. ρ effectively becomes ρ·5 |
| P3 | **Null without a budget is not a control** | F4 | H3 is uninterpretable, and the stated purpose of the null (§1 of the design) is not met |
| P4 | **Timescales are not separated.** Sorting finishes by t ≈ 50, and rewiring continues during the pressure | trace in F1, components rise to 1.83 at t = 200 | We can't tell "pre-sorted network" from "network reacting to the pressure" |
| P5 | **The target is effectively binary.** 92–100 % of agents are extreme, so δ ∈ {≈ 0, ≈ 2} | F1 | The planned sweep over d ∈ {0.25, 0.5, 1.0} will barely matter after the early phase. Any d in (0.2, 1.8) acts alike |
| P6 | **The response classification breaks under consensus and block flips** | F3, F4 | Shares are dominated by camp size or by unsettled runs. "Resilience" can't occur in cliques |
| P7 | Uncapped budget weights (up to 10) | F5 | One tie carrying a whole budget is implausible. It is rare (median 1.18) but should be reported |
| P8 | No snapshots between t = 1 and t = 91 in ensemble mode, and per-run analysis needs ~40 min of I/O | — | The segregation phase is invisible. Analyses are slow |

## 4. Alternatives

Each alternative below names the `AdaptiveNetwork` parameters that implement it (design: [adaptive-network.md](adaptive-network.md),
naming of the runs: [adaptive-network.md](adaptive-network.md) §5). The table comes from a throwaway prototype
that has since been deleted; the package reproduces it (next subsection).

*Historical: the rows with a tolerance, split budget or floor describe removed rules (v4 note at the top).*

The prototype ran 50 seeds on the base cell, with the same seeds and the same initial conditions as the stored
runs. Resistance shares are among misaligned agents. Tests are Mann–Whitney against the stored budget runs
(seeds 0–49).

| Rule | cross share t=100 | resistant s=2 | s=4 | s=8 | resilient s=4 |
|---|---|---|---|---|---|
| static (reference) | 0.405 | 0.74 | 0.30 | 0.05 | 0.41 |
| budget (current) | 0.002 | 0.94 | 0.62 | 0.05 | 0.15 |
| **per-step null + budget** | 0.438 | 0.70 | 0.30 | 0.04 | 0.42 |
| **fixed-perm null + budget** | 0.417 | 0.71 | 0.31 | 0.05 | 0.42 |
| tolerance θ = 0.3 + Sinkhorn budget | 0.004 | 0.94 | 0.62 | 0.05 | 0.16 |
| **tolerance θ = 0.1 + split budget** | 0.058 | 0.93 | 0.55 | 0.05 | 0.24 |
| **tolerance θ = 0.3 + split budget** | 0.176 | 0.88 | 0.46 | 0.05 | 0.34 |
| structural floor 0.2 + budget | 0.070 | 0.91 | 0.52 | 0.05 | 0.26 |

Against budget at s = 4: per-step null δ = +0.94 (p < 1e-15), tolerance θ = 0.3 split δ = +0.53 (p = 4e-6),
floor δ = +0.33 (p = 0.005), tolerance θ = 0.1 split δ = +0.22 (p = 0.06). At s = 8 nothing differs (p > 0.2).
Strong pressure overrides the network in every variant.

### Check of the package against the prototype

One-off run (not a test, 5 variants × s ∈ {0, 2, 4, 8} × seeds 0–49, base cell, the package's `AdaptiveNetwork`
with `tolerance`, `budget`, `floor`, `null=True`) against the prototype pickle on the same seeds. Mann–Whitney
(package vs prototype), n = 50 per side. The resistance share is among misaligned agents at s = 2/4/8; the cross
share at t = 100 is measured before the pressure, so it is the same for every s and is tested once (s = 0, 50 seeds).
Pooling the four s values would count each run four times. δ is Cliff's δ (package − prototype). The smallest
uncorrected p over the 20 tests is 0.22 (1.0 after Holm).

| Variant | cross share t=100 (pkg / proto, p) | resistance s=2 (pkg / proto, p) | s=4 | s=8 |
|---|---|---|---|---|
| tolerance θ = 0.1 + split | 0.056 / 0.058 (p = 0.22) | 0.925 / 0.927 (0.95) | 0.554 / 0.551 (0.92) | 0.054 / 0.053 (0.96) |
| tolerance θ = 0.3 + split | 0.171 / 0.176 (p = 0.25) | 0.885 / 0.883 (0.78) | 0.457 / 0.459 (1.00) | 0.051 / 0.052 (0.86) |
| tolerance θ = 0.3 + strength | 0.0039 / 0.0038 (p = 0.94) | 0.941 / 0.938 (0.82) | 0.623 / 0.623 (0.97) | 0.051 / 0.051 (0.96) |
| floor 0.2 + strength | 0.0703 / 0.0703 (p = 1) | 0.913 / 0.913 (1) | 0.518 / 0.518 (1) | 0.051 / 0.051 (1) |
| per-step null + strength | 0.440 / 0.438 (p = 0.92) | 0.713 / 0.700 (0.62) | 0.292 / 0.296 (0.61) | 0.041 / 0.041 (0.83) |

**Verdict.** No test separates the package from the prototype (all uncorrected p > 0.2), so the numbers in the table
above and in A1–A3 hold for the package. The floor variant is identical to the last digit: the rule and the
RNG draws are the same. The remaining differences are small and have known causes:

* **Dissent shares are computed once at the start of the pass.** The prototype recomputes $o_i$ at the turn of each
  pair, so it sees the ties already changed earlier in the same pass, and the outcome depends on the random agent
  order. The package takes one snapshot per pass. The split variants (and θ = 0.3 + strength) therefore draw
  different random numbers and differ run by run. The cross share is a little lower in the package for both
  split variants (−0.002 and −0.005, δ = −0.14 and −0.13, p = 0.22 and 0.25), the one consistent direction in the table.
  A plausible reason: the live share rises as dissenting ties are tolerated and new similar ties come in, which
  freezes a few more dissenting ties near the threshold than the start-of-pass share does. This is a reading, not
  something we tested.
* **The per-step null** draws its permutation at the same point as before, but the package's other draws moved, so
  it matches in distribution only (cross share 0.440 / 0.438).
* **The split budget warns.** The package raises its "budget not met after 20 scaling steps" `RuntimeWarning`
  (3939 times in 1000 runs, all from the split variants), which the prototype did not. Row sums are then up to
  about 57 % off their target in single steps (the similar sub-matrix often cannot hold $s^0_i - D_i$). The
  prototype scaled silently with the same 20 steps. This does not change the results above, but a split sweep should
  expect these warnings and `docu/adaptive-network.md` should say so.

### A1. Budget-matched null (do this first)

Package: `null=True` with `budget="strength"` (per-step permutation). The fixed permutation and the replayed-network
null are not implemented.

Run the null with the **same budget** as the homophilic run it is compared with, and drop the `none`-budget null
or flag it as a densification control. Both null forms match the static model under the budget, which gives the
clean decomposition static ≈ dynamic-null < homophilic. A per-step and a fixed permutation behave the same, so
keep the per-step one (it is already implemented).

A stronger null for later, the **replayed-network null**: run the beliefs on the homophilic run's own
sequence $A(t)$ with the node labels permuted once. Topology, weights and their timing are then identical, and
only the alignment with beliefs is broken. This needs $A$ at every step (detail mode) or two models
stepped in lockstep.

### A2. Tolerance with a split attention budget (your idea, made to work)

**Tested, removed in v4 to reduce parameters.** What follows is the record of the idea and its prototype result.

Was: `tolerance=θ` with `budget="split"` (`tolerance` alone, with `budget="none"` or `"strength"`, is the
ordinary tolerance rule, the "Sinkhorn budget" row of the table). The two-sided band and heterogeneous θ are not
implemented.

Each agent splits its fixed budget $s^0_i$ into a **dissent** part and an **agreement** part:

1. A link whose target says "dissimilar" ($T < \tfrac12$) is **kept unchanged** while both partners' dissent
   shares $o_i = \sum_k A_{ik}[T_{ik} < \tfrac12]/s_i$ are ≤ θ. Only above θ does it decay (and get cut below
   w_min). Too much negative influence → cut.
2. Similar links and new candidates grow towards T as now. The agent keeps looking for new contacts.
3. After the pass, only the **similar** links are rescaled (symmetric Sinkhorn on that sub-matrix) so that
   each row sums to $s^0_i - D_i$, where $D_i$ is the dissent weight. Too much positive influence can't build
   up: new friends compete with old friends, not with the dissenters.

The prototype shows why step 3 is needed. With the ordinary Sinkhorn over all links, the kept dissenting ties are
diluted as similar ties accumulate, and the rule has no effect (row "tolerance θ = 0.3 + Sinkhorn budget").

What it gives: θ is one interpretable parameter ("how much disagreement an agent tolerates in its attention").
θ → 0 gives back the segregated budget run, and large θ approaches the static network. With θ = 0.3, 18 % of
link weight stays cross-camp (less than 30 %, because agents also assimilate across the kept ties), and
resilience comes back. Under pressure, an agent that complies keeps up to θ of ties to its old camp, which is the
mechanism that makes a temporary change (resilience) possible.

Extensions:
* **Two-sided band** $[\theta_{lo}, \theta_{hi}]$: below $\theta_{lo}$ the agent actively accepts dissimilar
  candidates (novelty seeking, so echo chambers become uncomfortable).
* **Heterogeneous θ** (per-agent `(N,)`, which the package already supports for agent parameters), to link
  tolerance to compliance and resistance at the individual level.

Open points: θ is checked on the turn of the first agent of a pair, against both shares. In the package the shares
are taken once at the start of the pass and not updated during an agent's own turn (a deliberate choice in v3; the dissent
rules were removed in v4, so `_rewire` and `_dissent_mask` no longer exist). The two-compartment budget was not exact
when a tie changed class during the pass: v3 classified dissent after the pass from `seen`, so the row sums can miss the target (see the warning note above).

### A3. Structural floor (two-layer network)

**Merged into `w_min` in v4**: the initial ties never fall below `w_min` (default 0.1). The text below is the original floor idea (separate `floor=f`, 0.2 in the prototype, with `w_min` = 0.01).

The initial ER ties are "structural" (family, work) and never fall below a floor (0.2 in the prototype). The ties
an agent acquires follow the current rule. It is simple, adds one parameter, and keeps a mild cross-camp
pull (0.07). It is weaker than A2 at the same complexity, but easy to explain and to defend empirically.

### A4. Link costs instead of free growth

**Tested, removed in v4 to reduce parameters.** Was: `cost=c`, the drift towards $T(\delta) - c$, together with a `w_min`
that could be any float (`-inf` switched the cut-off off). The degree-cap (slots) form was never implemented.

Replace the unlimited growth of `budget="none"` with a maintenance cost: every link drifts towards
$T(\delta) - c$, or there is a degree cap ("slots", in the style of Holme & Newman 2006: a dissimilar tie is
*rewired* to a similar candidate instead of a new one being added). This keeps density near its initial value,
gives local structure beyond "two cliques", and removes the strength confound in P2 without the uncapped
Sinkhorn weights (P7).

### A5. Separate the timescales

Package: `phi` and `rewire_until` (a sweep factor, no new code).

* Lower φ (0.005–0.01), so sorting is still incomplete at t = 100. Then the network state at the pressure
  onset becomes a variable rather than a constant.
* Run each setting with `rewire_until = 101` and with `None`. The difference is the effect of the network
  *reacting* to the pressure (agents who comply lose their old camp).

### A6. A richer similarity measure (P5)

Not implemented; `d` and `sigma` still act on the focal belief only.

With extreme focal beliefs δ is binary, so d and σ hardly matter. Options: compute the similarity over all M
beliefs, over the belief networks (Ω distance), or over a moving average of $x_{foc}$. Each is still
cheap at N = 100.

### A7. Signed ties (negative influence), if that is what "a link turns negative" means

**Rejected.** The original model has no negative ties (weights are in [0, 1]), so signed ties would not extend the
model but replace its social term. Not implemented, and not planned.

Letting $A_{ik} < 0$ turns the social term into repulsion: an agent lowers its dissonance by *disagreeing* with
a negative tie. This is a known polarisation mechanism (Flache & Macy 2011, Baldassarri & Bearman 2007), but it
changes the social term of the paper's eq. 1 and produces polarisation by construction. That makes it a different
research question from "does homophilic rewiring create resistance".

### A8. Measurement fixes

Partly in `anb.analysis.adaptive` (the consensus and unsettled runs are listed apart, the table and figures take
the comparisons of §2); the per-step scalars and the summary at simulation time are not implemented.

* Report runs in global consensus, and runs still unsettled in 91–100, separately (or exclude them) before
  computing response shares (P6).
* Add block-level outcomes: the share of a camp that flips, and the camp size versus $s/\rho$.
* Record `cross_share`, `soc_homophily` and the density at every step as cheap scalars, or add snapshot times
  10/20/50 (P8).
* Write a per-run summary at simulation time, so analyses don't re-read 44 GB of `.npz`.

## 5. Suggested next sweep

On the base cell plus μ ∈ {0.01, 0.1}, s ∈ {0, 2, 4, 8}, 100 seeds:

| Factor | Levels |
|---|---|
| network rule | budget (current), tolerance + split budget θ ∈ {0.1, 0.2, 0.3, 0.5}, floor 0.2 + budget (v3 plan; in v4 replaced by `w_min` ∈ {0.05, 0.1, 0.2} × budget ∈ {none, strength} × null, see [adaptive-network.md](adaptive-network.md) §3) |
| null | per-step null **with budget** for each rule family |
| φ | 0.01, 0.05 |
| `rewire_until` | None, 101 |

Drop `budget="none"` from the main analysis (keep it as a documented densification extreme). A2 was implemented in
`anb/networks.py` for v3 and removed again in v4 (see the note at the top).

## 6. Reproduce

Run the sweeps with the package: one `ModelSpec` per cell, with `AdaptiveNetwork` and its parameters in
`network_kwargs`, and `Testbed(spec, config).save_ensemble(seeds, out_dir, n_jobs=…)` (the quick start in
[README.md](README.md), `notebooks/testbed.ipynb`). Each run writes its CSV and the `.npz` of adjacency snapshots,
named by the parameters. Then analyse the folder against a folder of static runs of the same setup:

```bash
conda activate anb
python -m anb.analysis simOut_dynamic_model figs --baseline simOut_new_model --jobs 4
```

* `--baseline` is the static folder. Without it the adaptive items are skipped.
* `--hsoc` is no longer needed: static runs get their network from `static_adjacency` (see above), not from `Hsoc`.
* `--jobs` is the number of workers that read the runs (I/O bound; fewer on an HDD, the first extraction took ~40 min).
  The extracts are cached in `figs/cache`, so later calls are fast.
* The frozen PNGs in `docu/img/adaptive-analysis/` map to `adaptive_responses` (responses_base.png) and
  `adaptive_pull` (field_vs_response.png); the package writes them into the output folder under its own names.
* `--figs adaptiveResponses,adaptivePull,adaptiveArchetypes,adaptiveState,adaptiveResponseTable` picks the adaptive items only; see
  [analysis-package.md](analysis-package.md) for the items, the variant names and the comparisons.

The network numbers at t = 1 use the beliefs at t = 0.

### Static runs get their real network

A static run writes no snapshots, only the degrees (`n_nbs`), but its network is known. `ModelSpec.build` draws the
agent state first and the Erdős–Rényi graph second from one `default_rng(seed)`, and `AdaptiveNetwork.build` draws the
same graph, so an adaptive run with the same seed, N, link probability and agent parameters (ω₀, ε, μ, β, M, τ,
`fixedBNat100`) starts from exactly the static run's network. `anb.analysis.adaptive.static_adjacency(row,
adaptive_index)` returns that adjacency, the same at every time point:

* **Borrowing.** The partner is the t = 0 snapshot (`.npz`) of a run in `adaptive_index` (the `index_folder` frame of the
  adaptive folder; `extract` and `adaptive_runs` pass it on) that matches on those fields. The pressure and the
  adaptive parameters are free, since they don't touch t = 0. Ensemble runs are preferred over detailed ones.
* **Fallback.** Without a matching adaptive run the graph is rebuilt from the seed with the package's own builders
  (`default_rng(seed)`, the agent's `init_state`, `ErdosRenyiNetwork.build`; `rebuild_adjacency`). It is the same
  matrix: the extract gives the same numbers with and without the adaptive folder.
* **Check.** Either way the degrees must equal the static CSV's `n_nbs` at t = 0, else `NetworkMismatch` (a
  `ValueError` naming the run) is raised. That catches a partner from another setup and static runs whose seeds
  weren't drawn this way, notably the legacy `ANBmodel.py` output (`simOut_old_model`), which uses another random
  stream. Checked on real folders: 60 of 60 sampled `simOut_new_model` runs borrow from `simOut_dynamic_model_v1`
  and match, 60 of 60 `simOut_M20` runs match by the fallback, and `simOut_old_model` raises.

The measures of a static run are then the adaptive run's (`_net_stats` on the constant adjacency: density, strength,
cross-camp share, isolated share, belief assortativity and components at t = 0 / 1 / 100 / 200, `density_150`,
`maxw_all` = 1, `budget_dev_100` = 0), and its agents' `field100` is ρ Σ A x, also for x = 0. This replaces the earlier
degree-based numbers and the reconstruction from `Hsoc` (exact only for x = ±1, NaN for x = 0). **The static rows of
`adaptive_state` and the extract therefore changed deliberately**: `assort_100` and `components_100` were NaN, and
`cross_share_100` (an approximation for x ≠ ±1) and the agents' `field100` are now exact; strength and density were
already the degrees. The adaptive rows are unchanged. The extract cache version was set to 2 here (it is 3 since the all-agent extract; old caches are recomputed), and
the `hsoc` option is kept for the old call signature but has no effect.

### Measures of the all-agent extract

`extract` keeps **every agent** of every ensemble run (rows = runs × N), not only the misaligned ones, with its paper
response type (`resp`: compliant, resilient, resistant, latecompliant, classified once from the t = 95.5 window means,
misaligned agents only) or `aligned`. The per-agent measures are pure functions in `anb.analysis.adaptive.measures`;
degenerate input gives NaN, never an error. Each is computed at t = 100, 150 and 200 and stored as `<name><t>`.

| column | definition | NaN when |
|---|---|---|
| `x` | the focal belief; at t = 150 the window mean of t = 141–150 | |
| `strength` (`strength(a)`) | the agent's row sum of the adjacency at that time | |
| `isolated` (`isolated(a)`) | strength 0 (no tie, or only zero weights) | |
| `homophily` (`local_homophily(a, x)`) | own-camp share of the tie weight: weight to neighbours of the same focal sign over the strength. A neighbour with belief 0 has no camp: its tie counts in the strength but is nobody's own camp. In a single camp every agent with ties has 1. | the agent has no tie weight, or its own belief is 0 |
| `frustration` (`belief_frustration(w, x)`) | unweighted share of the agent's belief-network edges with sign(ω_mn) · sign(x_m x_n) < 0, among edges with \|ω\| ≥ 0.05 and both beliefs non-zero | no such edge |
| `frustration_w` (`..., weighted=True`) | frustrated \|ω\| / total \|ω\| over the same edges | no such edge |
| `Hpers` | personal dissonance, from the CSV | |

Where each number comes from: the network (strength, isolation, homophily) from the `.npz` snapshot of that time (a
static run's adjacency is constant), the beliefs, edges and `Hpers` from the CSV row of t = 100 or t = 200, and at
t = 150 from the window-mean row (145.5), because the ensemble CSV holds only t = 0, 100, 200 and the three window means.
So the t = 150 camps (`homophily150`) use the window-mean focal signs, and `frustration150` is the frustration of the
mean belief network: an approximation that can differ from the value at t = 150 itself.

**Tertiles.** `frustration_tertile100` and `Hpers_tertile100` (`tertiles(values)`) label an agent `low`, `mid` or `high`
by its place among the t = 100 values of its own (variant, cell), pooled over all pressures and seeds of that group. The
place is the mean rank, so ties never split across two labels (a group whose values are mostly equal can have no `high`
third; a constant group is all `mid`); missing values stay `None`.

**Toy check** (the tests' hand-computed cases): two triangles joined by one unit tie, the camps the two triangles, give
the two bridge ends a homophily of 2/3 and everybody else 1; with a bridge weight 2 the ends have 1/2. Beliefs (1, 1, 1)
with edges (0.5, −0.1, 0.4) have one frustrated edge in three (1/3) and 0.1 of the weight 1.0 (0.1).

**F2, `adaptive_archetypes`** places each response type in the network at t = 100: local homophily, strength, `Hpers` and
frustration of the agents of each type (and of the aligned ones), per variant. One number per run (the mean over the
agents of that type), at the lowest pressure above 0 that all the variants of the cell share (the response types need a
pressure; t = 100 does not depend on it; the tests ignore `s`, so the variants must sit at the same one; with no common
pressure, the one most variants have is used and the others are left out), flagged runs included. The tests are `archetype_comparisons`: `compare` between variants on those run
numbers (Mann–Whitney, Cliff's δ, Holm over the response types of a pair and measure), not on agents, so the pseudo-replication
of 100 agents per run never enters. The extract cache version is now 4 (see the next section).

### Run-level sorting measures and F5 (hysteresis)

The run frame (`extract(...).runs`, one row per ensemble run) gains, at t = 100, 150 and 200 (`<name>_<t>`), how strongly
the network is sorted by the agents' beliefs. They are pure functions of an adjacency `a`, the focal beliefs `x`, the
M-belief vectors and the 45 belief-network edge weights per agent (`anb.analysis.adaptive.measures`); degenerate input
(no tie weight, a single camp, a constant vector) gives NaN, never an error. Beliefs and belief networks come from the CSV
row of t = 100 / 200 and, at t = 150, from the window mean of t = 141–150 (the same approximation as the agent measures);
the network is the `.npz` snapshot of that time (a static run's network is constant). `cross_share_150` and
`assort_150` are new next to the old ones.

| column | definition | NaN when |
|---|---|---|
| `modularity` (`leiden_communities`) | Newman's weighted modularity of the best of 10 Leiden runs (igraph, modularity objective, weighted, one generator seeded with 0, the previous igraph generator is restored afterwards) | no tie weight |
| `nmi` (`camp_nmi`) | normalised mutual information 2I/(H(u)+H(v)) between the Leiden communities and the focal-sign camps; agents without a camp (belief 0) or without tie weight are left out | a single camp or a single community is left |
| `content_sim` (`tie_similarity_content`) | the cosine of the two M-belief vectors, averaged over the ties with the tie weight as weight | no usable tie (zero belief vectors are left out) |
| `structure_sim` (`tie_similarity_structure`) | the Pearson correlation of the two agents' 45 edge weights, averaged over the ties with the tie weight | no usable tie (an agent with constant edge weights is left out) |
| `assort_excess`, `content_excess`, `structure_excess` (`shuffle_null`) | observed − mean over the shuffles of the same measure (assortativity of the focal belief, `content_sim`, `structure_sim`) | the measure is NaN |
| `assort_null_sd`, `content_null_sd`, `structure_null_sd` | the sample sd (ddof 1) over the shuffles | fewer than two finite shuffles |
| `rel_change_150`, `rel_change_200` (`relative_change`) | ‖A_t − A₁₀₀‖ / ‖A₁₀₀‖, Frobenius norms | A₁₀₀ has no tie weight |

**The shuffle null.** The beliefs, focal beliefs and belief-network edges of the agents are permuted together (so a
belief network stays with its beliefs) over the nodes while the network stays fixed; 20 shuffles from
`np.random.default_rng(0)` (no global generator is touched), so the numbers are reproducible. `observed − mean(null)`
tells sorting beyond what the belief distribution alone would give on that network; the sd says how far it must be
from 0 to matter. Leiden is run on the observed network only, not on the shuffles.

**Toy checks** (the tests'): two 4-cliques joined by one unit tie have 13 ties, 6 inside each clique and a degree sum of
13 of 26 per clique, so Q = 2 (6/13 − 1/4) = 11/26 ≈ 0.423, the communities are the cliques and the NMI against the camps
is 1; one camp gives NaN. With the cliques believing (1, …) and (−1, …) the content similarity is (12 − 1)/13 = 11/13
(the bridge tie has cosine −1). A perfectly sorted network scores more than 3 null sd above its null, a random one is
within 3 sd of it.

**Leiden is not deterministic across igraph versions**, even with a seed (the generator's stream and the algorithm's
internals change). The figures must not hinge on exact modularity values; `modularity` and `nmi` of one run can differ in
the later digits (or the partition) between versions. The fixed seed makes one machine reproducible only.

**F5, `adaptive_hysteresis`** asks whether the pressure leaves a lasting rewiring. It shows the network measures at t = 100,
150, 200 (`cross_share`, `assort`, `modularity`, `nmi`, `content_excess`, `structure_excess`) and `rel_change`
(t = 150, 200) of every variant of the base cell under pressure (s > 0), against the control `rewire_until = 100`
(variant label token `rewire100`, e.g. `homophilic·rewire100`): there the network is frozen at the onset, so its
`rel_change` is 0 and any change in the sorting measures comes from the beliefs alone. The figure draws each variant at its
highest pressure; `data` has all pressures. The tests, `hysteresis_comparisons`, compare each variant with its
control on one number per run (Mann–Whitney, Cliff's δ, Holm over cells, pressures and times of a pair and measure), flagged runs
(consensus, unsettled) included. Without a `rewire100` variant in the base cell the item is skipped with a
`FigureNotApplicable`.

### F3, F4 and F6: coherence, feedback and minorities

Three window figures on the all-agent extract (`extract(...).agents`, one row per agent of every ensemble run). Each
reduces the agents to **one number per run** (the mean over the agents of a group), and the tests (`compare`:
Mann–Whitney, Cliff's δ, Holm) are on those run numbers, never on agents. Flagged runs (consensus, unsettled) are kept,
with their flags in `data`. All three skip with a `FigureNotApplicable` when the adaptive runs or the baseline folder
are missing; F4 also when the base cell has no `rewire_until` = 100 run.

**F3, `adaptive_coherence`.** Tests whether coherent agents resist because they sit in homogeneous clusters. The agents
of a (variant, BN cell) are split into thirds of their belief-network frustration at t = 100 (`low` = coherent, `high` =
conflicted; see `tertiles`: ties share a label). Per run and tertile: `homophily` = the mean local homophily at t = 100
of the agents in the tertile (NaN agents left out), and `resistant_share` = resistant agents over the misaligned agents
of the tertile (NaN with no misaligned agent). The runs are the base cell's at the lowest pressure above 0 that its
variants share, as in F2. If coherent agents resist because of their clusters, both measures are higher in the `low` tertile; if the
resistance gap survives where the homophily gap is small (static, where the network doesn't sort), it is not the clusters.
`coherence_comparisons` tests `low` against `high` per variant and measure, Holm over the variants.

**F4, `adaptive_feedback`.** Whether the network amplifies or punishes a response. The measure is the change of an
agent's **own-camp tie share**, `homophily150 − homophily100`: the share of its tie weight that goes to neighbours of
its own focal sign at t = 150 minus that at t = 100. The camps are those of each time, so an agent that complied is
measured in the camp it joined (a positive value after compliance means its new ties follow it; a negative one that it
now stands among the old camp). t = 150 beliefs are the window mean of t = 141–150 (as in the agent frame); agents without
an own-camp share at either time (isolated, belief 0) are left out. Per run and response type (`compliant`,
`resilient`, `resistant`, `latecompliant`, `aligned`): the mean over the agents of that type, for every pressure above 0.
The control is `rewire_until = 100` (label token `rewire100`): the network is frozen at the onset, so its change is what
the beliefs alone do; the difference to the continuing variant is what the rewiring adds. `feedback_comparisons` tests
each variant against its control per response type, cell and pressure (Holm over cells and pressures of that pair and
type).

**F6, `adaptive_minorities`.** What happens to minority agents. **Minority definition:** an agent whose local homophily
at t = 100 is below 0.5, i.e. less than half of its tie weight goes to its own camp (`minority_agents`; an isolated
agent or one without a camp has NaN homophily and is not a minority; exactly 0.5 is not). By t = 150 and t = 200, per run
and over the run's minority agents (every pressure above 0): `strength_change` = (strength_t − strength₁₀₀) / strength₁₀₀
(`strength_change`; ≈ −1 means pushed out), `isolated` = the share without any tie weight at t, `converted` = the share
whose focal sign differs from that at t = 100 (`converted`; a belief of exactly 0 has no camp and never counts). A run
with no minority agent has NaN values (and `n_minority` = 0), so it drops out of means and tests. The t = 150 state again
comes from the snapshot at 150 and the window-mean beliefs of 141–150. `minority_comparisons` tests the default pairs
(variant against `static`, rule against its `·null`) per measure, cell, pressure and time,
Holm over the cells, pressures and times of a pair and measure; a pair is only tested where both variants have at least
5 runs with a minority, so a variant whose network leaves no minority at t = 100 (e.g. a strongly sorted one) has no test.

### Trajectories and F1 (sorting over time)

The ensemble output cannot show the network between t = 0, 100, 150 and 200, so F1 reads the **detailed** runs (every step
t = 0…200: the CSV has beliefs and belief-network edges, the `.npz` the adjacency; a static detailed run's network is the
constant one of `static_adjacency`). `anb.analysis.adaptive.trajectories`:

- **Cheap measures, every step** (`step_measures`, vectorised over the steps; run frame columns): `cross_share`, `assort`
  (as in the extract), `homophily_mean` / `homophily_median` (local homophily over the agents that have one),
  `minority_share` (share of those agents below 0.5), `strength_mean`, `Hpers_mean`, `frustration_mean` /
  `frustration_w_mean`, `focal_polarization` (the population sd of the focal beliefs). A step without tie weight gives NaN
  for the network measures (a toy path 0-1-2-3 with camps (+,+,-,-): cross share 1/3, assortativity 1/3, homophily
  (1, .5, .5, 1)).
- **Expensive measures** (`sorting_measures`): `modularity`, `nmi`, `content_sim`, `structure_sim`, `*_excess`, `*_null_sd`,
  at the steps of `expensive_steps`: every 5th and every step of 91–100, 141–150, 191–200; NaN at other steps.
- **Agent frame**: `t`, `id`, `x`, `Hpers`, `homophily`, `strength`, `frustration` for every agent and step.
- **Cache**: one pickle per run in `cache_dir/trajectories/` (`cache_dir` is `out_dir/cache` in `make_all`; never in the
  simulation folder), valid while the run's CSV and snapshot file (a static run's: its partner's) name, size and mtime and the
  `TrajectorySettings` (steps, shuffles, Leiden runs, seed) are unchanged.

**F1, `adaptive_sorting_over_time`**: six panels (cross share, assortativity, modularity, NMI, content and structure
similarity minus null), the focal polarization dashed on a right axis, the pressure (t = 101–150) shaded, mean ± 1.96
standard errors over the seeds of the pressure `s` (default: the highest with an adaptive detailed run; only that
pressure is read). Descriptive: with ~10 detailed seeds no test is run. Skipped, with a `FigureNotApplicable`, when the base
has no detailed runs.

### F7 and the unsettled validation

Both read the detailed runs, are descriptive (no tests) and skip, with a `FigureNotApplicable`, a base without detailed runs.

**F7, `adaptive_example_layouts`**: the network of one detailed run at t = 0, 100, 150 and 200 as in the paper's Fig. 2.
Four panels, one force-directed layout (Fruchterman–Reingold, `layout_positions`) per time point, drawn with the same
`layout_seed` (default 0), so the figure is the same on every call; the start positions come from that seed alone, so the
panels start alike, but the layouts are not aligned: positions are comparable within a panel, not across panels. Ties have
a width and opacity proportional to their weight, agents are coloured by focal belief and marked by response type.
The response type is the paper's, fixed per agent: window means of t = 91–100, 141–150, 191–200 (`response_labels`;
before < 0 and during ≥ 0 and after ≥ 0 is compliant, − + − resilient, − − − resistant, − − + latecompliant, all others
`aligned`; a mean of exactly 0 counts as positive). **The run** is chosen among the detailed runs of the base cell by
`variant`, `s` and `seed`; the default is deterministic: the first adaptive variant in the variants' order (`homophilic`,
`strength`, a null after its rule; `static` only when nothing else exists), at its highest pressure, its lowest
seed. A static run's network is its adaptive partner's (`static_adjacency`). Which run is typical is a judgement; pick
`variant` / `seed` for the illustration the thesis needs. Layouts depend on the networkx version; the figure should not hinge
on exact coordinates.

**`adaptive_unsettled_validation`**: the ensemble CSV has no t = 91–100 beliefs, so the extract's `unsettled_agents` counts
the agents whose focal sign differs between the window mean (the 95.5 row) and t = 100. On a detailed run both are
available per agent: the **window-mean flag** (sign of the t = 91–100 mean against the sign at t = 100, `unsettled_flags`)
and the **true flag** (any step of t = 91–100 with a focal sign opposite to the sign at t = 100: an agent that flips and
returns inside the window counts, though its endpoints agree; the shortcut stands for this test). A mean of the opposite
sign needs such a step, so the true flag is implied by the window-mean flag in a detailed run and `window_only` is 0 there;
the shortcut can only miss (`true_only`). A belief of
exactly 0 has sign 0 and is not flagged. Per (variant, cell) the table counts the agents with both flags (`both`), only
the shortcut's (`window_only`, false alarms), only the true one (`true_only`, misses) or neither; these four add up to
`agents` (= runs × N), `disagree` is `window_only` + `true_only`. Per run the same four counts of runs (`runs_*`), a run
being flagged by a source when at least `unsettled` agents are (default 1, as `flag_runs`). Pressure acts only from t = 101,
so every pressure of one seed gives the same counts; `s` restricts the runs anyway. The figure to cite is `disagree_share`
for the agents and `runs_window_only` + `runs_true_only` out of `runs` for the run flag the figures use.

### Caveats in one place

What to keep in mind when reading or citing any of the adaptive items:

- **Leiden is not deterministic across igraph versions**, even with the fixed seed: `modularity` and `nmi` (extract, F5,
  F1) can differ in later digits, or in the partition, between machines and versions. Do not hinge a conclusion on exact
  values. Layouts of F7 likewise depend on the networkx version.
- **The ρ = 1/3 name.** Runs use ρ = 1/3 and their file names carry `rho0.33`. The index reads `rho0.33` back as exactly 1/3
  (`anb.io.parse_filename`) and the base config writes it as `rho=0.33` (`PAPER.rho`), which matches; the name is rounded
  to two decimals, so a run with a different ρ that rounds to 0.33 would not be told apart by its name.
- **The static baseline changed.** Static runs get their real network (`static_adjacency`) instead of the degree-based
  reconstruction, so the static rows of `adaptive_state` and the extract differ from older output on purpose (see "Static runs
  get their real network"). A folder whose seeds were not drawn the package's way, such as the legacy `simOut_old_model`,
  raises `NetworkMismatch`.
- **t = 150 is a window mean.** The ensemble CSV holds t = 0, 100, 200 and the window means 95.5 / 145.5 / 195.5, so every
  t = 150 value of the extract (focal belief, camps, `homophily150`, `frustration150`, the sorting measures at 150) comes from
  the mean of t = 141–150 and can differ from the value at t = 150 itself. The network at 150 is the real snapshot. Detailed
  runs (F1, F7, the validation table) have every step.
- **Unsettled is a shortcut.** On ensemble runs it compares the 95.5 window mean with t = 100, not every step of t = 91–100
  with t = 100; `adaptive_unsettled_validation` measures the difference on the detailed runs.
- **The `*_1` columns use t = 0 beliefs.** The run frame has network columns at t = 1 (the `.npz` has that snapshot), but an
  ensemble CSV has no t = 1 row, so the belief-dependent ones (`cross_share_1`, `assort_1`, ...) are computed with the
  beliefs of t = 0. Read them as the network after one step against the initial beliefs.
- **`leiden_communities` resets igraph's random generator.** igraph's generator is set to a seeded one for the Leiden runs and
  afterwards to igraph's default (the `random` module), not to whatever a caller had set before. Code that sets its own
  igraph generator must set it again after calling the sorting measures.
- **Focal polarization** is the population standard deviation (ddof 0) of the agents' focal beliefs at one time (F1, dashed).
- **F4 measures the camps at each time**: `homophily150 − homophily100` uses the focal signs of t = 150 for the t = 150 share,
  so an agent that complied is measured in the camp it joined.
- **Statistics are on runs, never on agents**: each figure reduces the agents of a run to one number before testing
  (Mann–Whitney, Cliff's δ, Holm). F1 and F7 are descriptive. Flagged runs (consensus, unsettled) are kept in F2–F6.
- **Caches** (`extract` and `trajectories`) live in `out_dir/cache`, never in the simulation folder, and are rebuilt when a
  file or the extract's `CACHE_VERSION` changes.

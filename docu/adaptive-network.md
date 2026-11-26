# Adaptive social network: design decisions

**Status:** implemented in `anb/` (`AdaptiveNetwork`, the `Network.update` hook, the network metrics, snapshots, filename
suffixes and `anb/network_summaries.py`). Agreed in a design session (2026-11-05). The second Numba call per step is
recorded in [adr-003-network-update-hook.md](adr-003-network-update-hook.md).

This extends the ANB model with route (2) of `projectIdea.md`: *social interaction becomes adaptive, and agents
choose their connections each time step by comparing focal beliefs.* The belief dynamics, belief-network learning
(ε, μ, λ), the pressure protocol and the response classification stay as they are. Only the social network
$A$ changes over time.

## 1. Goal

Make the social network dynamic. Links between agents with similar focal beliefs grow stronger, and links between
dissimilar agents fade and eventually vanish. Two controls let us tell what causes an effect:

- a **static limit** (φ = 0) that reproduces today's model exactly, and
- a **permutation null** that rewires at the same rate and with the same distribution of targets, but without
  reference to the partner's actual belief. This separates the effect of homophily from that of having a
  dynamic network at all.

Three **budget variants** (`none`, `strength`, `split`; §2.4) separate *whom* an agent listens to from *how much* social pressure it feels. This matters
because the social input on the focal belief is a sum, $\rho\sum_k A_{ik}x^{(k)}_{foc}$, so total link weight is
social influence strength. Three further rules (v3, §2.3a) shape the rewiring: a **tolerance** θ for dissent, a
structural **floor** below which initial ties never fall, and a link **cost**.

## 2. The dynamic network

### 2.1 Links

- $A$ is a **symmetric, continuous, non-negative** weight matrix: $A_{ik} = A_{ki} \ge 0$, with a zero diagonal.
- **Initial state:** Erdős–Rényi $G(N, \text{link\_prob})$ with weight 1 on every link, the same as the static model.
  Every variant starts from this.
- A link "exists" when $A_{ik} > 0$. The existing metric `n_nbs` (nonzero entries per row) therefore stays
  meaningful.

### 2.2 Order within one time step

1. **Belief sweep**, unchanged: `Agent.sweep`, random-sequential, reading the current $A$.
2. **Rewiring phase**, only if φ > 0 and $t <$ `rewire_until`. Agents take turns in a **fresh shuffled order**
   (drawn from the run's RNG). Each agent sees the link changes made by agents earlier in this step, which mirrors
   the random-sequential belief update.
3. **Budget scaling**, budget variants only, after the rewiring pass: `"strength"` scales the whole matrix,
   `"split"` only the similar links (§2.4).

Inside the rewiring pass the rules apply in this order: the tolerance check (§2.3a), the drift towards the
cost-adjusted target $T'$, the structural floor, then the cut. The floor therefore comes **before** the budget.

In code, `ANBModel.step` calls `network.update(state, t, rng)` after the sweep. That is a second Numba call
per step, which deviates from ADR-002 ("one sweep call per step is the Numba boundary"). The deviation is recorded in
[adr-003-network-update-hook.md](adr-003-network-update-hook.md). `Agent` and `Network` stay decoupled.

### 2.3 One agent's turn

When it is agent $i$'s turn:

1. **Collect the pairs to update:**
   - every current neighbour $k$ (with $A_{ik} > 0$), plus
   - **K candidates** (`discovery="sampled"`). Each candidate is independently
     - a **friend of a friend** with probability **q**: draw a friend $j \propto A_{ij}$, then $k \propto A_{jk}$,
       so strong ties make introductions more often;
     - otherwise a **random stranger**, drawn uniformly from all agents $\ne i$.
   - With `discovery="dense"`, all agents $k \ne i$ are considered and K and q are ignored.
   - An agent with **no neighbours** has no friend to ask, so a friend-of-friend draw **falls back to a random
     stranger**. This keeps K candidates per turn for isolated agents.
   - Self, duplicates and pairs already updated this step are skipped. **Each pair updates at most once per step**,
     on the turn of whichever of the two agents comes first. φ is therefore a rate per pair per step, whatever the
     topology.
   - A skipped candidate is **not redrawn**, so K is the number of draws, not of new contacts. A friend-of-friend draw
     often returns the agent itself (probability about 1/degree in a sparse graph, since $A_{ji} > 0$) or an existing
     neighbour (already updated this turn), and is then spent. Effective new contacts per turn are below K.
2. **Drift each selected pair towards its similarity target:**

    $$
    A_{ik} = A_{ki} \;\leftarrow\; A_{ik} + \varphi\,\big(T(\delta_{ik}) - A_{ik}\big),
    \qquad \delta_{ik} = |x^{(i)}_{foc} - x^{(k)}_{foc}| \in [0, 2]
    $$

    $$
    T(\delta) = \frac{1}{1 + \exp\!\big((\delta - d)/\sigma\big)}
    $$

   $T$ is a logistic step. Agents closer than $d$ have targets near 1, and agents farther apart have targets near 0.
   σ sets how sharp the step is, and **σ → 0 gives hard bounded confidence** ($T = 1$ if $\delta < d$, else 0).
   This one function covers both the threshold idea and the smooth-weights idea.

3. **Cut-off:** after the drift, if the link is below $w_{min}$ (default 0.01, any float or $-\infty$, §3) **and** it
   decreased in this update **or** its target $T'(\delta_{ik}) = \max(T - c, 0)$ is below $w_{min}$ (with the cost
   $c = 0$, $T' = T$; §2.3a), set it to exactly 0, so the link is gone. Only a link heading for
   $T' \ge w_{min}$ may sit below $w_{min}$, so similar pairs can still form a link from 0 when φ·T' < $w_{min}$.
   Why the second clause: with σ > 0, $T > 0$ for every pair, and a growing link was never cut, so every selected pair
   became a permanent tiny link (sampled discovery drifted from density 0.10 to 0.86 by t = 200, dense discovery
   reached density 1 at t = 1). Under the null, $T$ is the one from the permuted beliefs, the same the drift used.
   Because drift moves A towards $T \in [0,1]$, weights stay in $[0, 1]$ without budget scaling.

### 2.3a Tolerance, floor and cost (v3)

All three are off by default, and at their defaults the kernel makes the same RNG draws and the same arithmetic as before
(bit-identical; `tests/data/adaptive_defaults_golden.npz`).

- **Tolerance θ (`tolerance`).** A link is a *dissenting* tie when its raw target is $T(\delta_{ik}) < \tfrac12$
  (the raw $T$, not the cost-adjusted one, so a cost doesn't turn every weak tie into dissent). Agent $i$'s
  **dissent share** is weight-based, $o_i = \sum_k A_{ik}[T_{ik} < \tfrac12] / s_i$ (0 for $s_i = 0$). The shares are
  computed **once at the start of each rewiring pass**, from the beliefs the pass sees, so the result does not
  depend on the random agent order. When a pair with $A_{ik} > 0$ and $T < \tfrac12$ comes up, it is **skipped
  entirely** (no drift, no cut) while $o_i \le \theta$ **and** $o_k \le \theta$. Once either share is above θ, the tie
  drifts and can be cut as before. Pairs at weight 0 are handled as today.
- **Structural floor $f$ (`floor`).** The initial ER links form a fixed boolean mask (`AdaptiveNetwork.structural`,
  built at construction, unaffected by the null). After a structural pair drifts its weight is $\max(\text{new}, f)$
  and the cut is skipped, so it never goes below $f$ and is never cut. `floor = 0` means no floor.
  The floor acts **before the budget**, so under `"strength"` the effective floor is $f$ times the row's scaling
  factor: the budget keeps the row sums exact and may push a structural tie below $f$ (or above it).
- **Cost $c$ (`cost`).** Every link drifts towards $T'(\delta) = \max(T(\delta) - c, 0)$, and the cut rule reads $T'$:
  a link is cut if it ends below $w_{min}$ and decreased or has $T' < w_{min}$, i.e. links with
  $T < c + w_{min}$ die and the stationary weight is $T - c$. The floor overrides the cost on structural ties.
  Under `budget="strength"` the cost is largely absorbed by the scaling (it rescales all weights back to $s^0$) and
  mostly shifts where links get cut.
- **`w_min` takes any float.** For $w_{min} \le 0$ (including $-\infty$) nothing is ever cut, since weights never
  go below 0 and all such values behave the same. Without a budget this densifies the network (every selected pair keeps
  a tiny weight; the F4 mechanism of the first sweep). With the null, the dissent classification, the split budget
  and the drift all read the same permuted beliefs.

### 2.4 Budget variants

- **`budget="none"`:** total link weight per agent changes freely. An agent whose neighbours all drift away loses
  its links and **escapes social pressure**. This possibility is intentional.
- **`budget="strength"`:** each agent's strength $s_i = \sum_k A_{ik}$ is held at its initial value $s_i^0$ (its
  initial ER degree). After the rewiring pass, a few iterations of symmetric Sinkhorn scaling

$$
A \leftarrow D A D, \qquad D = \operatorname{diag}\!\Big(\sqrt{s^0_i / s_i}\Big)
$$

  restore the row sums approximately (about 1 % off) while keeping $A$ symmetric. The budget therefore holds at
  step boundaries, which is when the next belief sweep reads $A$. Attention is a fixed resource that an agent
  redistributes, so homophily changes *whom* it listens to but not *how much* social pressure it feels.
  **Weights are not capped:** scaling can push the few remaining links of an isolated agent above 1. Capping would
  let such agents partly escape and blur the contrast with `budget="none"`. The realised strength and the largest
  weight are recorded, so extreme cases show up.
  An agent with $s_i = 0$ (no links left) cannot be rescaled. It stays isolated until a candidate link forms.
- **`budget="split"`** (needs a `tolerance`): the tolerance protects dissenting ties, so only the *similar* ties
  compete for the rest of the attention. After the rewiring pass each existing link is classified as dissent
  ($T < \tfrac12$, from the same `seen` beliefs, permuted under the null) or similar. Dissent weights stay put, with
  $D_i = \sum_k A_{ik}[\text{dissent}]$, and the similar sub-matrix is scaled symmetrically (the same helper as
  `"strength"`: iteration limit 20, relative tolerance $10^{-3}$, same RuntimeWarning) towards $r_i = s^0_i - D_i$.
  Rows with $r_i \le 0$ (dissent already uses the whole budget) or without similar links get factor 1 and are left
  unscaled, so a transient overshoot clears itself through the tolerance rule. As with `"strength"`, targets that
  the support cannot hold (rows sharing one tie but with different $r_i$) are reported by the warning.
  **Expect these warnings in a split sweep.** On sparse similar support the scaling does not reach the targets within
  its 20 steps and emits `RuntimeWarning: budget not met` (about 3900 times in the 1000 runs of the prototype check,
  all from the split variants). Single steps can then be far off their row sums. The results were not affected
  (the package matches the prototype in distribution), so the warning can be filtered in a sweep.

### 2.5 Null model (`null=True`)

The **permutation null.** Everything is identical to the homophilic rule (candidates, φ, cut-off, budget),
except that $\delta_{ik}$ is computed from a **randomly shuffled copy of the focal beliefs**, redrawn once per
step. The targets have the same distribution as in the homophilic run, but they no longer relate to the partner's
actual belief. The tolerance classification (which ties are dissent, and so each share $o_i$) and the split budget's
dissent weights read the same permuted beliefs as the drift, so the null freezes the ties that are dissenting under the
permuted beliefs, not under the real ones.

### 2.6 Static limit

With **φ = 0**, the rewiring phase is skipped entirely and **draws no random numbers**. A run is then bit-identical
to the static model with the same seed. A deterministic test checks this. The saved output is the static run's too:
same CSV bytes, no adaptive parameter columns, no `.npz` and no snapshots (§4.2).

## 3. New parameters

All of them are parameters of the new `AdaptiveNetwork(Network)`, passed via `ModelSpec.network_kwargs`.

| Param | Symbol | Default | Range / values | Meaning |
|-------|--------|---------|----------------|---------|
| `link_prob` | $p$ | (as now) | (0, 1] | Link probability of the initial ER network (weights 1). Unchanged, now also sets each agent's budget $s^0_i$. |
| `phi` | φ | 0.05 | [0, 1] | Rewiring rate: the fraction of the gap to the target $T$ closed per pair per step. **φ = 0 gives the static model.** |
| `d` | $d$ | 0.5 | ≥ 0 (no upper bound) | Confidence bound: the focal-belief distance at which $T = 0.5$. Small $d$ means only near-identical agents attract each other. $d \ge 2$ means everyone does. |
| `sigma` | σ | 0.1 | ≥ 0 (σ = 0 is the hard step) | Sharpness of $T$ around $d$. Small σ gives a hard threshold, large σ a smooth decline with distance. |
| `w_min` | $w_{min}$ | 0.01 | any float except $+\infty$ and NaN; $-\infty$ allowed | Cut-off: a link below this is removed (set to 0) if it decayed or its target $T'$ is below it. Only links heading for $T' \ge w_{min}$ may stay below it. $w_{min} \le 0$ never cuts. |
| `discovery` | – | `"sampled"` | `"sampled"`, `"dense"` | Which non-neighbours an agent considers each turn. `"sampled"`: K candidates. `"dense"`: all agents. |
| `K` | $K$ | 2 | int ≥ 0 | Number of candidate new contacts per agent per turn (`"sampled"` only). |
| `q` | $q$ | 0.5 | [0, 1] | Probability that a candidate is a friend of a friend rather than a random stranger. q = 0: random only, q = 1: triadic only. |
| `budget` | – | `"none"` | `"none"`, `"strength"`, `"split"` | `"strength"` holds each agent's total link weight at its initial value (symmetric Sinkhorn). `"none"` lets it change, so agents can escape. `"split"` (needs `tolerance`) holds only the similar ties at $s^0_i - D_i$. |
| `tolerance` | θ | `None` | `None` or [0, 1] | A dissenting tie ($T < \tfrac12$) is frozen while both partners' dissent shares are ≤ θ. `None`: no tolerance. |
| `floor` | $f$ | 0.0 | [0, 1] | The initial ER links never fall below $f$ and are never cut. 0: no floor. |
| `cost` | $c$ | 0.0 | [0, 1) | Links drift towards $\max(T - c, 0)$, and the cut reads it. |
| `null` | – | `False` | bool | Permutation null: targets from shuffled focal beliefs. |
| `rewire_until` | – | `None` | int ≥ 0 or `None` | Rewiring runs only while $t <$ `rewire_until`. `None` means the whole run. Mirrors `learning_until`. Example: 101 freezes the network before the pressure. |

**First sweep** (historical; it only had budget none and strength; starting values, to check against a few detailed runs before committing): φ ∈ {0, 0.01, 0.05,
0.2} × d ∈ {0.25, 0.5, 1.0} × budget ∈ {none, strength} × null ∈ {False, True}, on the paper's base configuration.

## 4. New metrics and outputs

New outputs are **only appended**, as extra CSV columns or a separate file. Existing columns keep their
meaning, so the frozen `analyse_*.py` scripts and `anb.analysis` keep working unchanged, and the analyses of the adaptive network (`adaptive_state`, `adaptive_response_table`, `adaptive_responses`,
`adaptive_pull` in `anb.analysis.adaptive`, see [adaptive-network-analysis.md](adaptive-network-analysis.md) and
[analysis-package.md](analysis-package.md)) have the data they need.

### 4.1 Per-agent columns (new `Metric` classes, one value per agent and tracked step)

| Column | Formula | Meaning |
|--------|---------|---------|
| `n_nbs` (existing) | $\#\{k : A_{ik} > 0\}$ | Number of links. Already exists, and with continuous weights it counts nonzero links. |
| `soc_strength` | $s_i = \sum_k A_{ik}$ | Weighted degree: the total weight on agent $i$'s social input. Under `budget="strength"` it should stay ≈ $s^0_i$, and under `"none"` its fall to 0 marks an agent escaping. |
| `soc_homophily` | $\sum_k A_{ik}\,\delta_{ik} \,/\, s_i$ (NaN if $s_i = 0$) | Local homophily: the A-weighted mean focal-belief distance to one's neighbours, in [0, 2]. Low values mean the agent mostly listens to like-minded agents. |
| `soc_max_w` | $\max_k A_{ik}$ | Largest link weight. Mainly a diagnostic for the uncapped budget scaling. |

These three are the very last columns of the saved frame, after the parameter columns (the adaptive ones included).

Existing metrics that read $A$ already handle weights. `Hsoc` divides by $\sum_k |A_{ik}|$ (known issue #1 still
applies), and the μ term uses the A-weighted mean belief network of the neighbours.

### 4.2 Adjacency snapshots

At every tracked time step, the full $A$ (N × N, float) is saved to a `.npz` next to the run's CSV (same stem). It
holds two arrays: `times` (`(n_times,)`, the tracked steps) and `adjacency` (`(n_times, N, N)`). In detail mode
that is every step, in ensemble mode the tracked steps. Runs on `ErdosRenyiNetwork` write no `.npz`; every `AdaptiveNetwork` run with φ > 0 does. The static limit φ = 0 saves exactly like `ErdosRenyiNetwork` (static filename and columns, no `.npz`). On a `SimulationResult` they
are `snapshots` and `snapshot_times`. It is small at N = 100 and means new questions don't require re-running.

### 4.3 Population summaries (post-processing from the snapshots)

Computed from the `.npz` (plus the run's CSV for beliefs), not stored in the CSV and not run during a simulation.
They live in `anb/network_summaries.py`. Each takes the loaded `Snapshots` and returns one value per snapshot time:

```python
from anb.network_summaries import load_snapshots, focal_beliefs, summarise
snaps = load_snapshots("simOut/…seed3_phi0.05_….csv")      # reads the .npz with the same stem
focal = focal_beliefs(pd.read_csv("simOut/…seed3_phi0.05_….csv"), snaps)   # (n_times, N), from x_focal
# detail run: every step. Ensemble CSV: only the config's snapshot times (t = 0, 3, 9 in a small config), NaN elsewhere,
# with a warning (with an odd window_len the window-mean labels are integers too, and only t = 0 is read)
summarise(snaps, focal)    # DataFrame: t, components, density, total_weight, modularity, budget_deviation, assortativity
```

| Function | Value |
|----------|-------|
| `assortativity(snaps, focal)` | **focal-belief assortativity**: weighted correlation of $x_{foc}$ across links (Newman's r). > 0 means like links to like. NaN without links |
| `components(snaps)` | number of **connected components** (links are $A > 0$, isolated agents count) |
| `modularity(snaps, seed=0)` | weighted **modularity** of the Louvain partition, NaN without links |
| `total_weight(snaps)`, `density(snaps)` | **total weight** $\sum_{i<k} A_{ik}$ and **link density** (share of the N(N-1)/2 pairs with $A > 0$) |
| `budget_deviation(snaps, s0=None)` | $\max_i \|s_i - s^0_i \| / s^0_i$ over agents with $s^0_i > 0$ (budget variant): checks the Sinkhorn approximation. $s^0$ defaults to the row sums of the t = 0 snapshot, which is recorded before any rewiring |

## 5. Naming and analysis

The suffix order is `_phi{.2f}_d{.2f}_sig{.2f}_K{int}_q{.2f}`, then `_budget` (`budget="strength"`, or `_split` for
`"split"`) and `_null`, then `_wmin{.3f}` (also for values ≤ 0 and `-inf`; `+inf` is rejected; a value that rounds to the default 0.010 gets no token, other values that do not round-trip at 3 places raise), `_dense`, `_rewire{int}`, `_tol{.2f}`,
`_floor{.2f}` and `_cost{.3f}` only when they differ from their defaults, before `_detailed`. A value the name's
precision would change (e.g. `tolerance=0.123`) raises `ValueError`, and so does a per-agent value. The parameter
columns are appended after `rewire_until` in the order `tolerance`, `floor`, `cost`. The `.npz`
has the CSV's stem. Details: `anb.io.legacy_filename` and `parse_filename`.

`legacy_filename` and `parse_filename` (in `anb/io.py`) get **optional suffixes** for the new parameters, e.g.
`…_seed3_phi0.05_d0.50_sig0.10_K2_q0.50_budget_null`. With φ = 0 (or the static `ErdosRenyiNetwork`), **no suffix
is written**, so existing folders and names parse as before. `anb.analysis` then sees adaptive runs as extra
parameter dimensions, and the existing figures work on them (e.g. compared per φ). Both functions change together,
as CLAUDE.md requires.

## 6. Testing

- **Static limit:** φ = 0 is bit-identical to `ErdosRenyiNetwork` with the same seed (deterministic test). The
  rewiring phase must not consume RNG when φ = 0.
- **Invariants:** $A$ stays symmetric with a zero diagonal and non-negative. Without a budget, $A \in [0, 1]$.
  Each pair updates at most once per step. A link below `w_min` is cut only if it decayed or its target is below `w_min`. Under the budget, row sums are within
  tolerance of $s^0$.
- **Limits:** σ → 0 gives hard bounded confidence. `discovery="dense"` considers all pairs. q = 0 and q = 1 draw only
  strangers and only friends-of-friends, respectively.
- **Null:** same target distribution as the homophilic rule, no correlation with actual belief distance.
- **v3 rules** (`tests/test_adaptive_rules.py`, `tests/test_adaptive_rule_filenames.py`): defaults bit-identical to a
  recorded pre-change run (same RNG stream; to an ulp without the JIT); a tolerated tie unchanged, and drifting or cut
  once a partner's share exceeds θ; the frozen set independent of agent order; split row sums $s^0_i - D_i$ at the
  tracked steps of a `Testbed` run (checked on steps whose scaling converged), dissent weights untouched, symmetry,
  zero diagonal; $D_i \ge s^0_i$ leaves the row unscaled; the frozen set checked non-vacuously (ties are frozen, others are not, the result identical for every
  order); the null reading permuted beliefs in the classification and the budget (a case where the frozen set differs
  between real and permuted beliefs, and the null result follows the permuted one); the classification reading the raw
  $T$, not $T'$ (a case where $T'$ would freeze a tie that raw $T$ lets drift); structural ties at or above the floor
  and never cut, also with a floor below $w_{min}$, acquired ties cut as usual, the floor overriding the cost; stationary weight $T - c$ and the cut at $T < c + w_{min}$; $w_{min} \le 0$ and $-\infty$ never cutting, $+\infty$ and NaN rejected;
  every validation error; name round-trips.
- Must also pass with `NUMBA_DISABLE_JIT=1`.

## 7. Out of scope (for now)

- Further analyses beyond those implemented in `anb.analysis.adaptive` (see
  [adaptive-network-analysis.md](adaptive-network-analysis.md)), such as assortativity over time or the link between
  network position and compliance/resistance.
- Directed links, similarity based on whole belief networks, influencer agents, heterogeneous φ.
- `ANBmodel.py` stays frozen. All of this lives in `anb/`.

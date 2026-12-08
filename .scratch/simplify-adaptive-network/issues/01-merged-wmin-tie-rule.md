# 01: Merged `w_min` tie rule in `AdaptiveNetwork`

**Labels:** ready-for-agent

**What to build:** `AdaptiveNetwork` runs the simplified rule from the spec. Tolerance (the freeze of dissenting
ties), the `"split"` budget, the link cost and the separate structural floor are gone from the constructor and the
rewiring kernel. One threshold, `w_min`, does both jobs. A structural tie (a link of the initial Erdős–Rényi network)
drifts with `new = max(old + φ (T − old), w_min)` and is never cut. An acquired tie is set to 0 when it ends below
`w_min` and either decreased in this update or has a target T below `w_min`. T is the raw similarity. The clamp acts
before the Sinkhorn scaling, so under `"strength"` a structural tie may end below `w_min`.

`w_min` defaults to 0.1 and must be a single finite number with 0 < `w_min` ≤ 1. The default changes in the network,
in `anb.io.ADAPTIVE_DEFAULTS["w_min"]` and in the analysis selection's `w_min` default **in the same change**. If they
differ, a default run is saved under a name and columns that don't match how it ran. The keys `tolerance`, `floor`
and `cost` **stay** in `ADAPTIVE_DEFAULTS` for now (removed in ticket 03), so naming and analysis keep working.

This changes the default dynamics on purpose. The defaults golden file is regenerated in this change, and the
commit message says so.

**Blocked by:** None (can start immediately)

**Status:** done

- [x] Constructor parameters are `adjacency, link_prob, phi, d, sigma, w_min, discovery, K, q, budget, null,
      rewire_until`. Passing `tolerance=`, `cost=` or `floor=` raises `TypeError`.
- [x] `BUDGET` is `("none", "strength")`. `budget="split"` raises a `ValueError` that lists both remaining budgets.
- [x] `w_min` ∈ {0, −0.1, `-inf`, `+inf`, NaN, 1.5, an array} raises `ValueError`. `w_min = 1` is accepted. The
      default is 0.1.
- [x] The dissent mask, the dissent shares and the split branch are deleted. `update` is the rewiring pass (unless
      φ = 0 or past `rewire_until`), then Sinkhorn scaling for `"strength"`. The kernel signature carries only the
      remaining parameters. The null draws its permutation in the same place as before, so the order of the
      remaining RNG draws is unchanged.
- [x] The structural mask is the initial links, is always used and ignores the null.
- [x] Seam-1 tests on small hand-built adjacencies:
  - structural ties stay ≥ `w_min` after many steps and are never cut, even with target ~0;
  - acquired ties below `w_min` are cut when decreasing or when T < `w_min`;
  - acquired ties survive while growing towards T ≥ `w_min` (`w_min` = 0.2, small φ);
  - the mask ignores the null;
  - a structural tie may end below `w_min` under `"strength"`.
- [x] The existing invariants still pass: symmetry, zero diagonal, non-negativity, weights in [0, 1] without budget,
      each pair updated at most once per step, `"strength"` row sums near `s⁰`, null target distribution.
- [x] Every tolerance, split, dissent-share, cost and `w_min` ≤ 0/`-inf` test is deleted. The floor tests are
      rewritten for the merged `w_min`.
- [x] `ADAPTIVE_DEFAULTS["w_min"]` and the analysis `Baseline.w_min` are 0.1.
- [x] The defaults golden file is regenerated and reproduces the adjacencies and RNG stream bit for bit (to an ulp
      without the JIT). φ = 0 stays bit-identical to `ErdosRenyiNetwork` with the same seed.
- [x] `pytest` and `NUMBA_DISABLE_JIT=1 pytest` pass.

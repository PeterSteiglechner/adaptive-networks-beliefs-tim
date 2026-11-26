# 03: Floor, cost, any-float w_min

**Labels:** ready-for-agent
**Status:** done
**Blocked by:** 01

**What to build:** `AdaptiveNetwork(floor=f, cost=c, w_min=any float)` per spec (A3, A4, stories 12–21). The initial ER links form a fixed structural mask: after drifting they stay ≥ f and are never cut. Every link drifts towards T′ = max(T − c, 0), and the cut reads T′. The floor overrides the cost on structural ties. `w_min ≤ 0` (including −∞) never cuts. The floor is applied before the budget.

- [x] Defaults are bit-identical
- [x] Structural ties never go below the floor and are never cut; acquired ties are cut as usual; the mask is unaffected by the null
- [x] Cost cuts links with T < c + w_min; the stationary weight is T − c
- [x] `w_min ≤ 0` and `w_min = −∞` never cut
- [x] ValueError: floor outside [0, 1], cost outside [0, 1), per-agent values
- [x] `_floor{.2f}` / `_cost{.3f}` tokens and `_wmin` ≤ 0 / `-inf` round-trip; non-round-tripping values raise; `floor`, `cost` columns appended
- [x] `docu/adaptive-network.md`: effective floor under a budget, cost absorbed by `"strength"`, densification at `w_min ≤ 0` without a budget

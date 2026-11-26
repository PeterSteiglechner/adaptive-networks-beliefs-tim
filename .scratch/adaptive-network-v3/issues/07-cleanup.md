# 07: Cleanup

**Labels:** ready-for-agent
**Status:** open
**Blocked by:** 04 (signed off), 06

**What to build:** One source of truth. The analysis doc points at the package, and the throwaway code is gone.

- [ ] `docu/adaptive-network-analysis.md` §4 points at the package parameters, §6 uses `python -m anb.analysis … --baseline …`, A7 marked rejected (the original model has no negative ties)
- [ ] Deleted: `.scratch/adaptive-network-v2/`, `.scratch/adaptive-network/`, `analyse_adaptive_extract.py`, `analyse_adaptive_network.py`, `figs/adaptive/prototype.pkl`
- [ ] `pytest` and `NUMBA_DISABLE_JIT=1 pytest` pass
- [ ] `.scratch/adaptive-network-v3/` deleted once shipped

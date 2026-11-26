# 01: Prefactor: generalise the budget scaling helper

**Labels:** ready-for-agent
**Status:** done
**Blocked by:** None (can start immediately)

**What to build:** The symmetric Sinkhorn scaling takes a target vector and a link mask instead of always scaling all links to s⁰. `budget="strength"` calls it with s⁰ and the mask of all links, and its output stays bit-identical to today.

- [x] One helper with target vector + mask, same iteration limit, relative tolerance and RuntimeWarning
- [x] `budget="strength"` routed through it; no duplicated scaling code
- [x] Existing adaptive tests pass unchanged, also with `NUMBA_DISABLE_JIT=1`

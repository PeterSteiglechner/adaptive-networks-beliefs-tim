# 03: Filenames and CSV columns describe only the remaining parameters

**Labels:** done

**What to build:** A run of the simplified model writes a short filename and a CSV that describe only the
parameters that still exist, and `anb.analysis` can index a new sweep folder from those names.
`ADAPTIVE_DEFAULTS` loses `tolerance`, `floor` and `cost`. The appended parameter columns follow its order.
`legacy_filename` writes `_budget` only for `"strength"`, never writes `_tol`, `_floor`, `_cost` or `_split`, and
writes `_wmin{.3f}` only when `w_min` rounded to 3 places differs from 0.100. The lossless check stays. Naming of
negative and `-inf` `w_min` is removed. `parse_filename` reads back exactly what `legacy_filename` writes. A name
with a removed token is not parsed as an adaptive run. The filename-repair tool matches the new scheme. There is no
backward compatibility for old adaptive filenames or columns.

**Blocked by:** 01 (Merged `w_min` tie rule in `AdaptiveNetwork`), 02 (Analysis drops the removed rules)

**Status:** done

- [x] `ADAPTIVE_DEFAULTS` has no `tolerance`, `floor` or `cost`. `w_min` is 0.1.
- [x] A `Testbed` run's saved CSV has no `tolerance`, `floor` or `cost` columns.
- [x] `legacy_filename` writes no `_tol`/`_floor`/`_cost`/`_split` tokens, and no `_wmin` token at 0.1. It writes a
      `_wmin` token at other values and raises for a `w_min` that does not round-trip.
- [x] The `parse_filename` regex loses the `_split`, `_tol`, `_floor` and `_cost` groups and the negative/`-inf`
      `w_min` alternatives. Every remaining parameter round-trips.
- [x] A name containing `_split`, `_tol`, `_floor` or `_cost` is not parsed as an adaptive run.
- [x] The repair tool drops `tolerance`, `floor` and `cost` from its float list and its special cases. Its tests
      follow.
- [x] The adaptive filename and lossless-filename tests are updated. Tests of removed tokens are deleted.
- [x] `pytest` and `NUMBA_DISABLE_JIT=1 pytest` pass.

**Implementation note (deviation, accepted in review):** the "rounded to 3 places" rule was not taken literally.
`_wmin` is written when `w_min` differs from 0.1 by more than `NAME_TOLERANCE` (1e-9), at 3 decimals or more if 3
would change it (up to 8). Under the literal rule `w_min = 0.1004` would get no token and then fail the lossless
check. Now it is named `_wmin0.1004` and round-trips, the same way every other non-default `w_min` is named.

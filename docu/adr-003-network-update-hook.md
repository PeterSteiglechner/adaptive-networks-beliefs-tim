# ADR-003: A per-step network update hook and a second Numba call per step

**Status:** Accepted
**Date:** 2026-11-23
**Deciders:** Tim Krüger

## Context

[ADR-002](adr-002-testbed-architecture.md) (Q6, Q22) made one `Agent.sweep` call per time step the Numba boundary and
kept `Network` static, leaving open whether adaptive rewiring would run between sweeps or inside the sweep kernel.
The adaptive network ([adaptive-network.md](adaptive-network.md)) rewires the social network once per step.

## Decision

1. `Network` gains a hook `update(state, t, rng)`. `ANBModel.step` calls it after `Agent.sweep`, with the run's
   single RNG. The base implementation does nothing and draws no random numbers, so static networks and their
   validation are untouched.
2. Rewiring is a **second Numba call per step** (the rewiring kernel of `AdaptiveNetwork.update`), not part of the
   sweep kernel. This deviates from ADR-002's "one sweep call per step".
3. `Agent` and `Network` stay decoupled. The network reads the agent state (focal beliefs) and never writes it. The
   agent never sees the hook.
4. With φ = 0, or at `t >= rewire_until`, `AdaptiveNetwork.update` returns before drawing any random number, so a
   φ = 0 run is bit-identical to an `ErdosRenyiNetwork` run with the same seed. Its saved output is identical too (no
   adaptive columns, no snapshots, no `.npz`).

## Consequences

- Belief rules and network rules vary independently: a new agent type needs no change for adaptive networks, and the
  other way round.
- Per step the cost is one more kernel call. The rewiring kernel is compiled once and cached like the sweep kernel.
- Order within a step is fixed: belief sweep, rewiring, budget scaling.

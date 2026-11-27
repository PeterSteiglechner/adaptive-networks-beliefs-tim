"""The adaptive network's analysis: per-run and per-agent extracts, variant labels, comparisons, responses, figures.

Replaces the loose adaptive analysis scripts (see `docu/adaptive-network-analysis.md`); built on the folder index, `FigureResult` and `make_all`. A sweep of `AdaptiveNetwork` runs (`phi > 0`, each with an `.npz` of
adjacency snapshots) is read together with a **baseline** folder of static runs of the same setup. Each run becomes
one row of numbers at t = 0 / 1 / 100 / 200 and each agent one row with its t = 100 / 150 / 200 measures (`extract`, cached); the variants are named from their parameters
(`variant_label`), compared with Mann–Whitney tests (`compare`, `default_comparisons`) and shown in two tables and
two figures.

The subpackage, in import order: `labels` (variant names and their order), `measures` (the numbers of a run and its
flags, the per-agent measures), `static_network` (a static run's adjacency), `extract` (the single-time extract, the cache, `adaptive_runs`), `stats` (comparisons, per-run summaries),
`trajectories` (the per-step measures of the detailed runs, cached per run), `examples` (F7, the example run's layouts, and the
`unsettled` validation table), `figures` and `tables`.

What the ensemble output stores decides two things:

- t = 91–100 is **not** in an ensemble CSV: it holds t = 0, 100, 200 and the window means 95.5 / 145.5 / 195.5. (The
  `.npz` has the adjacency at every tracked step, the beliefs don't.) A run is `unsettled` when the focal sign of
  at least `unsettled` agents differs between the 95.5 window mean and t = 100 (`unsettled_agents`): the t = 91
  against t = 100 comparison of the spec, with the window mean for t = 91. Changes the mean doesn't show are missed.
- The static runs have no snapshots, but their network is known (`static_adjacency`): the t = 0 snapshot of an
  adaptive run of the same seed and parameters, or a rebuild from the seed, checked against the run's `n_nbs`. Their
  network numbers are computed like an adaptive run's, constant over time. (`hsoc` is kept for the old call
  signature and has no effect.)
"""

import hashlib
import warnings
from pathlib import Path
from typing import NamedTuple

from .extract import (AGENT_TIMES, BEFORE, CACHE_VERSION, COLUMNS, HSOC, ONSET, RESPONSE_COLUMNS, SETUP_FIELDS, SNAPSHOTS, T_END,
                      Extract, _base_cell, _cache_file, _cell_name, _extract_run, _fingerprint, _in_setup,
                      _is_adaptive, _name, _not_applicable, adaptive_runs, extract)
from .examples import (LAYOUT_SEED, LAYOUT_TIMES, RESPONSE_MARKERS, adaptive_example_layouts, adaptive_unsettled_validation,
                       layout_positions, response_labels, unsettled_flags)
from .figures import (PALETTE, _colours, _style, adaptive_archetypes, adaptive_coherence, adaptive_feedback,
                      adaptive_hysteresis, adaptive_minorities, adaptive_pull, adaptive_responses,
                      adaptive_sorting_over_time)
from .labels import (SEP, STATIC, _is_null, _latex_label, _missing, _ordered, _parameter, variant_label)
from .measures import (CONSENSUS, MINORITY_HOMOPHILY, FRUSTRATION_MIN_WEIGHT, LEIDEN_RUNS, MISALIGNED, NULL_MEASURES, NULL_SHUFFLES, RESPONSES,
                       SORTING_SEED, STATE_LABELS, UNSETTLED, _belief_stats, _net_stats, _snapshot, belief_frustration,
                       camp_nmi, converted, flag_runs, isolated, leiden_communities, local_homophily, minority_agents, nmi, relative_change,
                       shuffle_null, sorting_measures, strength, strength_change, tertiles, tie_similarity_content,
                       tie_similarity_structure, weighted_assortativity)
from .static_network import NetworkMismatch, find_partner, rebuild_adjacency, static_adjacency
from .stats import (ARCHETYPE_LABELS, ARCHETYPE_MEASURES, COHERENCE_MEASURES, COHERENCE_TERTILES, MINORITY_MEASURES,
                    MINORITY_TIMES, _coherence, _feedback, _minorities, coherence_comparisons, feedback_comparisons,
                    minority_comparisons, HYSTERESIS_CONTROL, HYSTERESIS_MEASURES, RESPONSE_ORDER, TESTED, _archetypes, _default_pairs, _lowest,
                    _responses, _continuing, _hysteresis, _is_control, _state, archetype_comparisons, compare, default_comparisons,
                    hysteresis_comparisons)
from .trajectories import (AGENT_MEASURES, CHEAP_MEASURES, EXPENSIVE_MEASURES, Trajectories, Trajectory, TrajectorySettings,
                           adaptive_trajectories, expensive_steps, run_trajectory, step_measures)
from .tables import _pm, _table, adaptive_response_table, adaptive_state

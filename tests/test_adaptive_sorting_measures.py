"""The run-level sorting measures (ticket 07) on toy graphs with hand-computed answers.

Leiden modularity, NMI against the focal camps, tie similarity in content and structure, the shuffle null and the
relative change of a network. All pure functions; degenerate input gives NaN, never an error.
"""

import numpy as np
import pytest

from anb.analysis.adaptive import (camp_nmi, leiden_communities, nmi, relative_change, shuffle_null, sorting_measures,
                                   tie_similarity_content, tie_similarity_structure, weighted_assortativity)

nan = np.nan


def cliques(k=4, bridge=1.0):
    """Two k-cliques (weight 1) joined by one tie between their last and first node; camps + and -."""
    n = 2 * k
    a = np.zeros((n, n))
    for group in (range(k), range(k, n)):
        for i in group:
            for j in group:
                if i != j:
                    a[i, j] = 1.0
    a[k - 1, k] = a[k, k - 1] = bridge
    return a, np.r_[np.full(k, 0.8), np.full(k, -0.8)]


def sorted_beliefs(k=4, M=4):
    """Both cliques agree inside and disagree across: clique 1 believes (1, 1, ...), clique 2 the opposite."""
    beliefs = np.r_[np.ones((k, M)), -np.ones((k, M))]
    edges = np.r_[np.tile([0.5, 0.2, -0.3, 0.4, 0.1, -0.2], (k, 1)), np.tile([-0.5, -0.2, 0.3, -0.4, -0.1, 0.2], (k, 1))]
    return beliefs, edges


# Leiden modularity and NMI

def test_two_cliques_joined_by_one_tie_have_the_hand_computed_modularity_and_split_into_the_cliques():
    a, x = cliques()

    q, membership = leiden_communities(a)

    # 13 ties, each clique 6 inside and a degree sum of 13 of 26: Q = 2 (6/13 - 1/4) = 11/26
    assert q == pytest.approx(11 / 26)
    assert len(set(membership[:4])) == len(set(membership[4:])) == 1 and membership[0] != membership[-1]
    assert camp_nmi(membership, x, a) == pytest.approx(1.0)


def test_the_weighted_modularity_grows_when_the_bridge_gets_weaker():
    strong, _ = leiden_communities(cliques(bridge=1.0)[0])
    weak, _ = leiden_communities(cliques(bridge=0.1)[0])

    assert weak > strong


def test_leiden_is_reproducible_and_leaves_the_igraph_generator_as_it_found_it():
    import igraph
    import random

    a, _ = cliques(6)
    a += np.triu(np.random.default_rng(1).random(a.shape) < 0.2, 1) * 0.5
    a = np.maximum(a, a.T)

    first, second = leiden_communities(a, seed=3), leiden_communities(a, seed=3)

    assert first[0] == second[0] and (first[1] == second[1]).all()
    assert igraph._igraph.__name__  # igraph is still usable, drawing from the `random` module again
    random.seed(0)
    one = random.random()
    random.seed(0)
    leiden_communities(a, seed=3)
    assert random.random() == one  # the global generator is not consumed


def test_a_single_camp_gives_a_nan_nmi_and_the_camps_against_one_community_too():
    a, _ = cliques()
    _, membership = leiden_communities(a)

    assert np.isnan(camp_nmi(membership, np.full(8, 0.5), a))
    assert np.isnan(camp_nmi(np.zeros(8, int), np.r_[np.ones(4), -np.ones(4)], a))


def test_nmi_of_independent_labelings_is_zero_and_of_a_relabeling_one():
    assert nmi([0, 0, 1, 1], [5, 5, 3, 3]) == pytest.approx(1.0)
    assert nmi([0, 0, 1, 1], [0, 1, 0, 1]) == pytest.approx(0.0)
    assert np.isnan(nmi([0, 0, 0], [0, 1, 1])) and np.isnan(nmi([], []))


def test_the_nmi_leaves_out_agents_without_a_camp_or_without_ties():
    a, x = cliques()
    a[0, :] = a[:, 0] = 0  # agent 0 isolated
    x = x.copy()
    x[7] = 0.0  # agent 7 without a camp
    membership = np.r_[0, 0, 0, 0, 1, 1, 1, 1]

    assert camp_nmi(membership, x, a) == pytest.approx(1.0)


def test_modularity_of_an_empty_network_is_nan_without_failing():
    q, membership = leiden_communities(np.zeros((5, 5)))
    assert np.isnan(q) and membership.shape == (5,)
    assert np.isnan(leiden_communities(np.zeros((0, 0)))[0])


# Tie similarity

def test_content_similarity_is_the_weighted_cosine_over_the_ties():
    a = np.zeros((3, 3))
    a[0, 1] = a[1, 0] = 3.0
    a[1, 2] = a[2, 1] = 1.0
    beliefs = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])

    # cos(0,1) = 1/sqrt2, cos(1,2) = 1/sqrt2
    assert tie_similarity_content(a, beliefs) == pytest.approx(1 / np.sqrt(2))
    beliefs = np.array([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])  # cos 1 (weight 3) and -1 (weight 1): (3 - 1) / 4
    assert tie_similarity_content(a, beliefs) == pytest.approx(0.5)


def test_structure_similarity_is_the_weighted_pearson_of_the_edge_weights():
    a = np.zeros((3, 3))
    a[0, 1] = a[1, 0] = 1.0
    a[1, 2] = a[2, 1] = 1.0
    edges = np.array([[0.1, 0.2, 0.3], [0.2, 0.4, 0.6], [0.3, 0.2, 0.1]])  # 0~1: r = 1, 1~2: r = -1

    assert tie_similarity_structure(a, edges) == pytest.approx(0.0)
    a[1, 2] = a[2, 1] = 3.0  # (1 - 3) / 4
    assert tie_similarity_structure(a, edges) == pytest.approx(-0.5)


def test_similarities_are_nan_on_degenerate_input_and_skip_unusable_ties():
    a, _ = cliques()
    beliefs, edges = sorted_beliefs()

    assert np.isnan(tie_similarity_content(np.zeros((8, 8)), beliefs))
    assert np.isnan(tie_similarity_structure(np.zeros((8, 8)), edges))
    assert np.isnan(tie_similarity_content(np.zeros((0, 0)), np.zeros((0, 4))))
    assert np.isnan(tie_similarity_structure(a, np.full((8, 6), 0.3)))  # constant edge weights have no correlation
    zero = beliefs.copy()
    zero[0] = 0  # an agent without any belief: its ties have no cosine, the others' are still averaged
    assert np.isfinite(tie_similarity_content(a, zero))


def test_a_perfectly_sorted_network_has_similarity_one_inside_and_the_single_bridge_pulls_it_down():
    a, _ = cliques()
    beliefs, edges = sorted_beliefs()

    # 12 inside ties of cosine 1, the bridge tie of -1: (12 - 1) / 13
    assert tie_similarity_content(a, beliefs) == pytest.approx(11 / 13)
    assert tie_similarity_structure(a, edges) == pytest.approx(11 / 13)


# The shuffle null

def test_a_perfectly_sorted_network_scores_clearly_above_its_null_and_a_random_one_near_zero():
    a, x = cliques(10)
    beliefs, edges = sorted_beliefs(10)

    sorted_ = shuffle_null(a, x, beliefs, edges, seed=0)
    assert sorted_["assort_observed"] > 0.9
    for name in ("assort", "content", "structure"):
        assert sorted_[f"{name}_excess"] > 3 * sorted_[f"{name}_null_sd"] > 0

    rng = np.random.default_rng(5)
    n = 60
    random_a = np.triu(rng.random((n, n)) < 0.15, 1).astype(float)
    random_a += random_a.T
    value = shuffle_null(random_a, rng.normal(size=n), rng.normal(size=(n, 5)), rng.normal(size=(n, 10)), seed=0)
    for name in ("assort", "content", "structure"):
        assert abs(value[f"{name}_excess"]) < 3 * value[f"{name}_null_sd"]


def test_the_null_is_reproducible_by_seed_and_does_not_touch_the_global_generator():
    a, x = cliques()
    beliefs, edges = sorted_beliefs()
    np.random.seed(0)
    state = np.random.get_state()[1].copy()

    first = shuffle_null(a, x, beliefs, edges, seed=4)
    second = shuffle_null(a, x, beliefs, edges, seed=4)
    other = shuffle_null(a, x, beliefs, edges, seed=5)

    assert first == second and first != other
    assert (np.random.get_state()[1] == state).all()
    assert first["assort_excess"] == pytest.approx(first["assort_observed"] - first["assort_null_mean"])
    assert shuffle_null(a, x, beliefs, edges, n_shuffles=7)["assort_null_sd"] >= 0


def test_the_null_of_an_empty_network_is_nan():
    value = shuffle_null(np.zeros((6, 6)), np.arange(6.0), np.ones((6, 3)), np.ones((6, 3)))

    assert all(np.isnan(v) for v in value.values())


def test_sorting_measures_collect_the_run_level_numbers():
    a, x = cliques(10)
    beliefs, edges = sorted_beliefs(10)

    result = sorting_measures(a, x, beliefs, edges)

    assert set(result) == {"modularity", "nmi", "content_sim", "structure_sim", "assort_excess", "assort_null_sd",
                           "content_excess", "content_null_sd", "structure_excess", "structure_null_sd"}
    assert result["nmi"] == pytest.approx(1.0) and result["modularity"] > 0.4
    assert result["content_sim"] == pytest.approx(tie_similarity_content(a, beliefs))
    assert sorting_measures(a, x, beliefs, edges) == result  # seeded
    empty = sorting_measures(np.zeros((6, 6)), np.arange(6.0), np.ones((6, 3)), np.ones((6, 3)))
    assert all(np.isnan(v) for v in empty.values())


# Relative change and assortativity

def test_the_relative_change_is_the_frobenius_ratio():
    before = np.array([[0.0, 3.0], [3.0, 0.0]])
    after = np.array([[0.0, 3.0], [3.0, 0.0]]) + np.array([[0.0, 4.0], [4.0, 0.0]]) * 0.5

    assert relative_change(before, before) == 0.0
    assert relative_change(before, after) == pytest.approx(2 / 3)  # sqrt(2 * 4) / sqrt(2 * 9)
    assert np.isnan(relative_change(np.zeros((2, 2)), before))


def test_assortativity_of_two_camps_joined_by_one_tie_is_the_hand_value_and_nan_when_degenerate():
    a, x = cliques()

    # r = (sum over ties of x_i x_j) / (sum of strengths x_i^2) with mean 0: (12 - 1) / 13 for x = ±1
    assert weighted_assortativity(a, np.sign(x)) == pytest.approx(11 / 13)
    assert np.isnan(weighted_assortativity(a, np.full(8, 0.3)))
    assert np.isnan(weighted_assortativity(np.zeros((8, 8)), x))

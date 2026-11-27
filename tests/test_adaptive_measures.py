"""The per-agent measures of the adaptive analysis on toy graphs with hand-computed answers.

Local homophily, strength, isolation, belief-network frustration (unweighted and weighted) and the tertile labels are
pure functions; degenerate input gives NaN (or an empty result), never an error.
"""

import numpy as np
import pytest

from anb.analysis.adaptive import (belief_frustration, isolated, local_homophily, strength, tertiles)

nan = np.nan


def two_cliques(bridge=1.0):
    """Nodes 0-2 and 3-5 are triangles (weight 1) joined by the tie 2-3; camps + (0-2) and - (3-5)."""
    a = np.zeros((6, 6))
    for group in ((0, 1, 2), (3, 4, 5)):
        for i in group:
            for j in group:
                if i != j:
                    a[i, j] = 1.0
    a[2, 3] = a[3, 2] = bridge
    return a, np.array([0.8, 0.5, 0.2, -0.2, -0.5, -0.9])


def test_local_homophily_of_two_cliques_joined_by_one_tie():
    a, x = two_cliques()

    assert local_homophily(a, x) == pytest.approx([1, 1, 2 / 3, 2 / 3, 1, 1])


def test_local_homophily_weights_the_ties():
    a, x = two_cliques(bridge=2.0)

    assert local_homophily(a, x)[[2, 3]] == pytest.approx([0.5, 0.5])  # 2 own of 4


def test_local_homophily_of_a_single_camp_is_one_for_every_agent_with_ties():
    a, _ = two_cliques()

    assert local_homophily(a, np.full(6, 0.4)) == pytest.approx(np.ones(6))


def test_local_homophily_of_an_isolated_agent_or_one_without_a_belief_is_nan():
    a, x = two_cliques()
    a[0, :] = a[:, 0] = 0
    x = x.copy()
    x[5] = 0.0

    result = local_homophily(a, x)

    assert np.isnan(result[0]) and np.isnan(result[5])
    assert result[1] == pytest.approx(1.0)  # its neighbour 0 is now not a neighbour; 2 remains
    assert result[4] == pytest.approx(0.5)  # tie to the belief-less agent 5 counts in the strength, not as own camp


def test_local_homophily_of_an_empty_network_is_nan_and_of_no_agents_is_empty():
    assert np.isnan(local_homophily(np.zeros((3, 3)), np.array([1.0, -1.0, 1.0]))).all()
    assert local_homophily(np.zeros((0, 0)), np.zeros(0)).shape == (0,)


def test_agents_with_only_zero_weights_are_isolated():
    a, _ = two_cliques()
    a[:, 1] = a[1, :] = 0

    assert strength(a) == pytest.approx([1, 0, 2, 3, 2, 2])
    assert isolated(a).tolist() == [False, True, False, False, False, False]
    assert not isolated(np.zeros((0, 0))).size


# Frustration: three beliefs, the edges in the order w01, w02, w12

def test_a_balanced_belief_network_has_no_frustration_and_a_fully_frustrated_one_has_all():
    x = np.array([1.0, 1.0, 1.0])

    assert belief_frustration(np.array([0.5, 0.3, 0.9]), x) == 0.0
    assert belief_frustration(np.array([-0.5, -0.3, -0.9]), x) == 1.0
    mixed = np.array([1.0, -1.0, 1.0])  # products of the beliefs: -1, +1, -1
    assert belief_frustration(np.array([-0.5, 0.3, -0.9]), mixed) == 0.0
    assert belief_frustration(np.array([0.5, -0.3, 0.9]), mixed) == 1.0


def test_frustration_is_the_share_of_edges_and_the_weighted_one_the_share_of_weight():
    x = np.array([1.0, 1.0, 1.0])
    omega = np.array([0.5, -0.1, 0.4])

    assert belief_frustration(omega, x) == pytest.approx(1 / 3)
    assert belief_frustration(omega, x, weighted=True) == pytest.approx(0.1 / 1.0)


def test_frustration_leaves_out_weak_edges_and_beliefs_of_zero():
    x = np.array([1.0, 1.0, 1.0])
    assert belief_frustration(np.array([0.5, -0.01, -0.5]), x) == pytest.approx(0.5)  # the weak edge isn't counted
    assert belief_frustration(np.array([0.5, -0.01, -0.5]), x, weighted=True) == pytest.approx(0.5)
    assert belief_frustration(np.array([0.5, -0.05, -0.5]), x) == pytest.approx(2 / 3)  # |w| = 0.05 is counted
    # beliefs (1, 0, 1): only w02 has two non-zero beliefs, and it is frustrated
    assert belief_frustration(np.array([0.5, -0.5, -0.5]), np.array([1.0, 0.0, 1.0])) == pytest.approx(1.0)


def test_frustration_is_nan_without_a_usable_edge():
    x = np.array([1.0, 1.0, 1.0])
    assert np.isnan(belief_frustration(np.zeros(3), x))
    assert np.isnan(belief_frustration(np.array([0.5, 0.5, 0.5]), np.zeros(3)))
    assert np.isnan(belief_frustration(np.array([0.5, 0.5, 0.5]), np.zeros(3), weighted=True))
    assert np.isnan(belief_frustration(np.array([0.04, -0.04, 0.01]), x))
    assert np.isnan(belief_frustration(np.zeros(0), np.array([1.0])))  # one belief: no edges


def test_frustration_of_many_agents_is_one_value_per_row():
    x = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    omega = np.array([[0.5, 0.3, 0.9], [-0.5, -0.3, -0.9], [0.5, 0.3, 0.9]])

    result = belief_frustration(omega, x)

    assert result[:2] == pytest.approx([0.0, 1.0]) and np.isnan(result[2])


def test_frustration_checks_the_edge_count_against_the_beliefs():
    with pytest.raises(ValueError, match="edges"):
        belief_frustration(np.zeros(4), np.ones(3))


# Tertiles

def test_tertiles_split_the_values_in_thirds_and_keep_ties_together():
    values = np.arange(1.0, 10.0)

    assert tertiles(values).tolist() == ["low"] * 3 + ["mid"] * 3 + ["high"] * 3
    tied = np.array([0, 0, 0, 0, 0, 0, 0, 5.0, 6.0])
    assert len(set(tertiles(tied)[:7])) == 1  # equal values never end in different groups


def test_tertiles_keep_missing_values_missing_and_a_constant_is_mid():
    labels = tertiles(np.array([3.0, nan, 1.0, 2.0]))

    assert labels.tolist() == ["high", None, "low", "mid"]
    assert set(tertiles(np.ones(5))) == {"mid"}
    assert tertiles(np.zeros(0)).tolist() == []

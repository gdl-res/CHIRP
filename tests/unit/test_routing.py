"""Unit tests for the routing module: policy interface, baseline policies
(random, coverage/nearest, stratified), and the graph helpers they build on.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.routing import (
    CoveragePolicy,
    NearestPolicy,
    RandomRoutePolicy,
    RoutePolicy,
    StratifiedPolicy,
    euclidean_distance_matrix,
    make_policy,
    route_length_m,
)


def _is_permutation(order: np.ndarray, n: int) -> bool:
    order = np.asarray(order)
    return order.shape == (n,) and set(order.tolist()) == set(range(n))


# ---------------------------------------------------------------------------
# graph helpers
# ---------------------------------------------------------------------------


def test_euclidean_distance_matrix_symmetric_zero_diagonal() -> None:
    x_m = np.array([0.0, 3.0, 3.0])
    y_m = np.array([0.0, 0.0, 4.0])
    dist = euclidean_distance_matrix(x_m, y_m)

    assert dist.shape == (3, 3)
    np.testing.assert_allclose(np.diag(dist), 0.0)
    np.testing.assert_allclose(dist, dist.T)
    # 3-4-5 triangle
    assert dist[0, 1] == pytest.approx(3.0)
    assert dist[1, 2] == pytest.approx(4.0)
    assert dist[0, 2] == pytest.approx(5.0)


def test_route_length_hand_checked() -> None:
    # Base at origin; two waypoints on the axes.
    x_m = np.array([10.0, 0.0])
    y_m = np.array([0.0, 10.0])
    order = np.array([0, 1])
    length = route_length_m(order, x_m, y_m, base_x_m=0.0, base_y_m=0.0)
    # base->(10,0)=10, (10,0)->(0,10)=sqrt(200), (0,10)->base=10
    expected = 10.0 + np.sqrt(200.0) + 10.0
    assert length == pytest.approx(expected)


def test_route_length_empty_order_is_zero() -> None:
    assert route_length_m(np.array([], dtype=int), np.array([]), np.array([]), 0.0, 0.0) == 0.0


# ---------------------------------------------------------------------------
# shared permutation validity across all policies
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "policy",
    [
        RandomRoutePolicy(),
        CoveragePolicy(),
        StratifiedPolicy(strata=np.array([0, 1, 0, 1, 2])),
        StratifiedPolicy(),  # no strata -> random fallback
    ],
)
def test_policies_return_valid_permutation(policy: RoutePolicy) -> None:
    gen = np.random.default_rng(42)
    x_m = np.array([0.0, 5.0, 10.0, 2.0, 8.0])
    y_m = np.array([0.0, 5.0, 0.0, 8.0, 3.0])
    order = policy.order(x_m, y_m, base_x_m=0.0, base_y_m=0.0, gen=gen)
    assert _is_permutation(order, 5)


def test_policies_handle_empty_input() -> None:
    x_m = np.array([])
    y_m = np.array([])
    gen = np.random.default_rng(0)
    for policy in (RandomRoutePolicy(), CoveragePolicy(), StratifiedPolicy()):
        order = policy.order(x_m, y_m, base_x_m=0.0, base_y_m=0.0, gen=gen)
        assert order.shape == (0,)


# ---------------------------------------------------------------------------
# RandomRoutePolicy: reproducibility
# ---------------------------------------------------------------------------


def test_random_policy_reproducible_with_same_seed() -> None:
    x_m = np.arange(10.0)
    y_m = np.zeros(10)
    policy = RandomRoutePolicy()

    order_a = policy.order(x_m, y_m, 0.0, 0.0, gen=np.random.default_rng(7))
    order_b = policy.order(x_m, y_m, 0.0, 0.0, gen=np.random.default_rng(7))
    np.testing.assert_array_equal(order_a, order_b)


def test_random_policy_differs_across_seeds() -> None:
    x_m = np.arange(10.0)
    y_m = np.zeros(10)
    policy = RandomRoutePolicy()

    order_a = policy.order(x_m, y_m, 0.0, 0.0, gen=np.random.default_rng(1))
    order_b = policy.order(x_m, y_m, 0.0, 0.0, gen=np.random.default_rng(2))
    assert not np.array_equal(order_a, order_b)


# ---------------------------------------------------------------------------
# CoveragePolicy: greedy-nearest tour quality and starting point
# ---------------------------------------------------------------------------


def test_coverage_policy_starts_near_base() -> None:
    # Waypoint 2 is closest to the base at (0, 0).
    x_m = np.array([100.0, 50.0, 1.0, 80.0])
    y_m = np.array([100.0, 50.0, 1.0, 80.0])
    policy = CoveragePolicy()
    order = policy.order(x_m, y_m, base_x_m=0.0, base_y_m=0.0, gen=np.random.default_rng(0))
    assert order[0] == 2


def test_coverage_policy_shorter_than_average_random_route() -> None:
    rng = np.random.default_rng(123)
    # Grid of points spread over a moderate area.
    xs, ys = np.meshgrid(np.arange(5) * 20.0, np.arange(5) * 20.0)
    x_m = xs.ravel()
    y_m = ys.ravel()
    base_x_m, base_y_m = -10.0, -10.0

    coverage_order = CoveragePolicy().order(x_m, y_m, base_x_m, base_y_m, gen=rng)
    coverage_length = route_length_m(coverage_order, x_m, y_m, base_x_m, base_y_m)

    random_lengths = []
    random_policy = RandomRoutePolicy()
    for seed in range(20):
        order = random_policy.order(x_m, y_m, base_x_m, base_y_m, gen=np.random.default_rng(seed))
        random_lengths.append(route_length_m(order, x_m, y_m, base_x_m, base_y_m))

    assert coverage_length <= float(np.mean(random_lengths))


def test_nearest_policy_is_coverage_policy_alias() -> None:
    assert NearestPolicy is CoveragePolicy


# ---------------------------------------------------------------------------
# StratifiedPolicy: interleaving across strata
# ---------------------------------------------------------------------------


def _stratum_change_count(order: np.ndarray, strata: np.ndarray) -> int:
    visited_strata = strata[order]
    return int(np.sum(visited_strata[1:] != visited_strata[:-1]))


def test_stratified_policy_interleaves_strata() -> None:
    # Two strata, 4 members each, arranged so that a grouped visit would
    # give only 1 stratum change but an interleaved visit gives many.
    strata = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    rng = np.random.default_rng(3)
    x_m = rng.uniform(0.0, 100.0, size=8)
    y_m = rng.uniform(0.0, 100.0, size=8)

    policy = StratifiedPolicy(strata=strata)
    order = policy.order(x_m, y_m, base_x_m=0.0, base_y_m=0.0, gen=np.random.default_rng(0))
    assert _is_permutation(order, 8)

    interleaved_changes = _stratum_change_count(order, strata)

    # A route that is grouped by stratum (all of stratum 0, then all of
    # stratum 1) has exactly one stratum change.
    grouped_order = np.argsort(strata, kind="stable")
    grouped_changes = _stratum_change_count(grouped_order, strata)

    assert grouped_changes == 1
    assert interleaved_changes > grouped_changes


def test_stratified_policy_without_strata_falls_back_to_random() -> None:
    policy = StratifiedPolicy()
    x_m = np.arange(6.0)
    y_m = np.zeros(6)

    order_a = policy.order(x_m, y_m, 0.0, 0.0, gen=np.random.default_rng(5))
    order_b = policy.order(x_m, y_m, 0.0, 0.0, gen=np.random.default_rng(5))
    np.testing.assert_array_equal(order_a, order_b)
    assert _is_permutation(order_a, 6)


def test_stratified_policy_rejects_mismatched_strata_shape() -> None:
    policy = StratifiedPolicy(strata=np.array([0, 1, 0]))
    x_m = np.arange(5.0)
    y_m = np.zeros(5)
    with pytest.raises(ValueError):
        policy.order(x_m, y_m, 0.0, 0.0, gen=np.random.default_rng(0))


# ---------------------------------------------------------------------------
# make_policy factory
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected_type"),
    [
        ("random", RandomRoutePolicy),
        ("coverage", CoveragePolicy),
        ("nearest", CoveragePolicy),
        ("stratified", StratifiedPolicy),
    ],
)
def test_make_policy_returns_expected_type(name: str, expected_type: type) -> None:
    policy = make_policy(name)
    assert isinstance(policy, expected_type)


def test_make_policy_forwards_kwargs() -> None:
    strata = np.array([0, 1, 0])
    policy = make_policy("stratified", strata=strata)
    assert isinstance(policy, StratifiedPolicy)
    np.testing.assert_array_equal(policy.strata, strata)


def test_make_policy_unknown_name_raises() -> None:
    with pytest.raises(ValueError):
        make_policy("not-a-policy")

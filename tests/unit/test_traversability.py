"""Unit tests for the UGV traversability field and routing graph (Milestone 4)."""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.config import TraversabilityCfg, load_config
from forest_acoustics.environment import (
    AmbientNoiseModel,
    Environment,
    Grid,
    build_environment,
    build_traversability_graph,
    passable_mask,
    traversability_field,
)
from forest_acoustics.simulation.seeds import SeedManager

M4_CONFIG_PATH = "configs/experiments/m4_ugv.yaml"


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _small_environment(
    ground_elevation_m: np.ndarray,
    canopy_height_m: np.ndarray,
    canopy_cover: np.ndarray | None = None,
    resolution_m: float = 10.0,
) -> Environment:
    """Build a small, fully hand-controlled `Environment` for graph tests.

    Bypasses `build_environment`/synthetic field generation so tests can pin
    down exact elevation/canopy patterns (a ramp, a roughness spike, a
    vegetation "wall") without fighting stochastic synthesis.
    """
    shape = ground_elevation_m.shape
    grid = Grid(
        width_m=shape[1] * resolution_m,
        height_m=shape[0] * resolution_m,
        resolution_m=resolution_m,
    )
    if canopy_cover is None:
        canopy_cover = np.zeros(shape, dtype=np.float64)
    habitat_class = np.zeros(shape, dtype=np.int64)
    return Environment(
        grid=grid,
        ground_elevation_m=ground_elevation_m.astype(np.float64),
        canopy_height_m=canopy_height_m.astype(np.float64),
        habitat_class=habitat_class,
        canopy_cover=canopy_cover.astype(np.float64),
        ambient_noise=AmbientNoiseModel(base_db=35.0),
    )


def _flat_environment(shape: tuple[int, int] = (10, 10), resolution_m: float = 10.0) -> Environment:
    return _small_environment(
        np.zeros(shape), np.full(shape, 10.0), np.zeros(shape), resolution_m=resolution_m
    )


def _corridor_environment(elevation_row: np.ndarray, canopy_row: np.ndarray) -> Environment:
    """A 1-cell-wide (single row) corridor so the routing path is forced."""
    return _small_environment(
        elevation_row.reshape(1, -1), canopy_row.reshape(1, -1), resolution_m=10.0
    )


def _m4_environment() -> Environment:
    cfg = load_config(M4_CONFIG_PATH)
    sm = SeedManager(master_seed=cfg.simulation.master_seed)
    return build_environment(cfg, sm)


# --------------------------------------------------------------------------
# traversability_field / passable_mask
# --------------------------------------------------------------------------


def test_traversability_field_shapes_and_range() -> None:
    env = _m4_environment()
    cfg = TraversabilityCfg()
    tau, obstacle_mask = traversability_field(env, cfg, gen=np.random.default_rng(1))
    assert tau.shape == env.grid.shape
    assert obstacle_mask.shape == env.grid.shape
    assert obstacle_mask.dtype == np.bool_
    assert np.all(tau >= 0.0) and np.all(tau <= 1.0)


def test_passable_mask_shape_and_dtype() -> None:
    env = _m4_environment()
    cfg = TraversabilityCfg()
    tau, obstacle_mask = traversability_field(env, cfg, gen=np.random.default_rng(1))
    passable = passable_mask(tau, obstacle_mask, cfg)
    assert passable.shape == env.grid.shape
    assert passable.dtype == np.bool_
    expected = (tau >= cfg.passable_threshold) & ~obstacle_mask
    assert np.array_equal(passable, expected)


def test_obstacle_mask_matches_requested_density() -> None:
    env = _flat_environment((10, 10))
    cfg = TraversabilityCfg(obstacle_density=0.2)
    _tau, obstacle_mask = traversability_field(env, cfg, gen=np.random.default_rng(7))
    n_cells = env.grid.shape[0] * env.grid.shape[1]
    assert obstacle_mask.sum() == round(0.2 * n_cells)


def test_zero_obstacle_density_and_flat_terrain_no_obstacles() -> None:
    env = _flat_environment((10, 10))
    cfg = TraversabilityCfg(obstacle_density=0.0)
    _tau, obstacle_mask = traversability_field(env, cfg, gen=np.random.default_rng(3))
    assert not obstacle_mask.any()


def test_flat_uniform_environment_has_zero_slope_and_roughness_penalty() -> None:
    # Flat terrain + homogeneous canopy + zero vegetation cover + zero
    # obstacle density: every penalty term is 0, so tau == sigmoid(intercept)
    # everywhere.
    env = _flat_environment((8, 8))
    cfg = TraversabilityCfg(obstacle_density=0.0)
    tau, obstacle_mask = traversability_field(env, cfg, gen=np.random.default_rng(0))
    expected_tau = 1.0 / (1.0 + np.exp(-cfg.intercept))
    assert np.allclose(tau, expected_tau)
    assert not obstacle_mask.any()


# --------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------


def test_traversability_field_deterministic_with_same_seed() -> None:
    env = _m4_environment()
    cfg = TraversabilityCfg()
    tau1, mask1 = traversability_field(env, cfg, gen=np.random.default_rng(42))
    tau2, mask2 = traversability_field(env, cfg, gen=np.random.default_rng(42))
    assert np.array_equal(tau1, tau2)
    assert np.array_equal(mask1, mask2)


def test_traversability_field_deterministic_default_rng_without_gen() -> None:
    env = _m4_environment()
    cfg = TraversabilityCfg()
    tau1, mask1 = traversability_field(env, cfg)
    tau2, mask2 = traversability_field(env, cfg)
    assert np.array_equal(tau1, tau2)
    assert np.array_equal(mask1, mask2)


def test_build_traversability_graph_deterministic_costs() -> None:
    env = _m4_environment()
    cfg = TraversabilityCfg()
    graph1 = build_traversability_graph(env, cfg, gen=np.random.default_rng(11))
    graph2 = build_traversability_graph(env, cfg, gen=np.random.default_rng(11))
    assert graph1.n_nodes == graph2.n_nodes
    if graph1.n_nodes > 1:
        costs1 = graph1.single_source_costs(0)
        costs2 = graph2.single_source_costs(0)
        assert np.allclose(costs1, costs2, equal_nan=False)


# --------------------------------------------------------------------------
# Impassable cells excluded from the graph
# --------------------------------------------------------------------------


def test_impassable_cells_are_not_nodes() -> None:
    env = _flat_environment((6, 6))
    cfg = TraversabilityCfg(obstacle_density=0.3)
    graph = build_traversability_graph(env, cfg, gen=np.random.default_rng(5))
    obstacle_iy, obstacle_ix = np.nonzero(~graph.passable)
    for iy, ix in zip(obstacle_iy.tolist(), obstacle_ix.tolist(), strict=True):
        assert graph.node_index(iy, ix) is None
    assert graph.n_nodes == int(graph.passable.sum())


def test_world_to_node_on_impassable_cell_snaps_to_nearest_passable_neighbor() -> None:
    # A single impassable cell (dense vegetation "wall", tau below
    # threshold) surrounded by passable cells: querying its own world
    # coordinates must return a neighboring passable node, not `None` and
    # not that cell's own (nonexistent) node. The nearest passable
    # candidates (by Euclidean cell-center distance) are its 4 orthogonal
    # neighbors; ties among those are broken by row-major (iy, then ix)
    # order, so the documented snap rule picks the north neighbor (1, 2).
    shape = (5, 5)
    canopy_cover = np.zeros(shape)
    canopy_cover[2, 2] = 1.0
    env = _small_environment(np.zeros(shape), np.full(shape, 10.0), canopy_cover=canopy_cover)
    cfg = TraversabilityCfg(obstacle_density=0.0, vegetation_coef=5.0)

    tau, obstacle_mask = traversability_field(env, cfg, gen=np.random.default_rng(0))
    passable = passable_mask(tau, obstacle_mask, cfg)
    assert not passable[2, 2]
    assert passable[1, 2] and passable[3, 2] and passable[2, 1] and passable[2, 3]

    graph = build_traversability_graph(env, cfg, gen=np.random.default_rng(0))
    assert graph.node_index(2, 2) is None

    x_m, y_m = env.grid.index_to_world(2, 2)
    node = graph.world_to_node(float(x_m), float(y_m))
    assert node == graph.node_index(1, 2)


def test_world_to_node_on_passable_cell_returns_its_own_node() -> None:
    env = _flat_environment((8, 8))
    cfg = TraversabilityCfg(obstacle_density=0.0)
    graph = build_traversability_graph(env, cfg, gen=np.random.default_rng(0))
    x_m, y_m = env.grid.index_to_world(2, 3)
    node = graph.world_to_node(float(x_m), float(y_m))
    assert node == graph.node_index(3, 2)


def test_world_to_node_returns_none_when_nothing_passable_nearby() -> None:
    # The entire map is impassable (full vegetation cover plus an extreme
    # vegetation coefficient pushes tau below threshold everywhere): no
    # snap target exists.
    shape = (6, 6)
    env = _small_environment(np.zeros(shape), np.full(shape, 10.0), np.ones(shape))
    cfg = TraversabilityCfg(obstacle_density=0.0, vegetation_coef=100.0)
    tau, obstacle_mask = traversability_field(env, cfg, gen=np.random.default_rng(0))
    passable = passable_mask(tau, obstacle_mask, cfg)
    assert not passable.any()
    graph = build_traversability_graph(env, cfg, gen=np.random.default_rng(0))
    assert graph.n_nodes == 0
    x_m, y_m = env.grid.index_to_world(3, 3)
    assert graph.world_to_node(float(x_m), float(y_m)) is None


# --------------------------------------------------------------------------
# Cost rises with slope / roughness; monotonicity in edge weights
# --------------------------------------------------------------------------


def test_path_cost_rises_with_slope() -> None:
    n = 6
    flat = np.zeros(n)
    ramp = np.zeros(n)
    # A modest step (not so steep it pushes the field below the passable
    # threshold) so both corridors stay fully connected and only the edge
    # cost's |elev_v - elev_u| term differs.
    ramp[n // 2 :] = 5.0

    flat_env = _corridor_environment(flat, np.full(n, 10.0))
    ramp_env = _corridor_environment(ramp, np.full(n, 10.0))
    cfg = TraversabilityCfg(obstacle_density=0.0)

    flat_graph = build_traversability_graph(flat_env, cfg, gen=np.random.default_rng(0))
    ramp_graph = build_traversability_graph(ramp_env, cfg, gen=np.random.default_rng(0))
    assert flat_graph.n_nodes == n
    assert ramp_graph.n_nodes == n

    src, dst = 0, n - 1
    flat_cost = flat_graph.shortest_path_cost(src, dst)
    ramp_cost = ramp_graph.shortest_path_cost(src, dst)
    assert ramp_cost > flat_cost


def test_path_cost_rises_with_roughness() -> None:
    n = 6
    smooth_canopy = np.full(n, 10.0)
    rough_canopy = np.full(n, 10.0)
    rough_canopy[n // 2] = 25.0  # one spike of high local variation

    smooth_env = _corridor_environment(np.zeros(n), smooth_canopy)
    rough_env = _corridor_environment(np.zeros(n), rough_canopy)
    # A reduced roughness_coef keeps the spike cell's tau above threshold
    # (roughness_penalty is normalized against the scenario's own maximum,
    # so a single spike always reaches penalty 1.0 there) so both corridors
    # stay fully connected and only the edge cost's roughness_avg term
    # differs.
    cfg = TraversabilityCfg(obstacle_density=0.0, roughness_coef=0.5)

    smooth_graph = build_traversability_graph(smooth_env, cfg, gen=np.random.default_rng(0))
    rough_graph = build_traversability_graph(rough_env, cfg, gen=np.random.default_rng(0))
    assert smooth_graph.n_nodes == n
    assert rough_graph.n_nodes == n

    src, dst = 0, n - 1
    smooth_cost = smooth_graph.shortest_path_cost(src, dst)
    rough_cost = rough_graph.shortest_path_cost(src, dst)
    assert rough_cost > smooth_cost


def test_increasing_edge_slope_weight_raises_path_cost_monotonically() -> None:
    n = 6
    ramp = np.zeros(n)
    ramp[n // 2 :] = 5.0
    env = _corridor_environment(ramp, np.full(n, 10.0))

    low_cfg = TraversabilityCfg(obstacle_density=0.0, edge_slope_weight=1.0)
    high_cfg = TraversabilityCfg(obstacle_density=0.0, edge_slope_weight=5.0)

    low_graph = build_traversability_graph(env, low_cfg, gen=np.random.default_rng(0))
    high_graph = build_traversability_graph(env, high_cfg, gen=np.random.default_rng(0))
    assert low_graph.n_nodes == n
    assert high_graph.n_nodes == n

    src, dst = 0, n - 1
    low_cost = low_graph.shortest_path_cost(src, dst)
    high_cost = high_graph.shortest_path_cost(src, dst)
    assert high_cost > low_cost


# --------------------------------------------------------------------------
# Unreachable -> inf, connected components
# --------------------------------------------------------------------------


def test_vegetation_wall_disconnects_graph_into_unreachable_components() -> None:
    # A full-height column of dense vegetation (tau below threshold) splits
    # a flat, otherwise-uniform map into a left half and a right half that
    # are not connected under 8-connectivity.
    shape = (10, 10)
    mid = shape[1] // 2
    canopy_cover = np.zeros(shape)
    canopy_cover[:, mid] = 1.0
    env = _small_environment(np.zeros(shape), np.full(shape, 10.0), canopy_cover=canopy_cover)
    cfg = TraversabilityCfg(obstacle_density=0.0, vegetation_coef=5.0)

    tau, obstacle_mask = traversability_field(env, cfg, gen=np.random.default_rng(0))
    passable = passable_mask(tau, obstacle_mask, cfg)
    assert not passable[:, mid].any()
    assert passable[:, mid - 1].all() and passable[:, mid + 1].all()

    graph = build_traversability_graph(env, cfg, gen=np.random.default_rng(0))

    left_node = graph.node_index(shape[0] // 2, mid - 1)
    right_node = graph.node_index(shape[0] // 2, mid + 1)
    assert left_node is not None
    assert right_node is not None

    assert graph.shortest_path_cost(left_node, right_node) == float("inf")
    assert graph.shortest_path(left_node, right_node) == []
    assert not graph.is_reachable(left_node, right_node)

    labels = graph.connected_components()
    assert labels[left_node] != labels[right_node]
    assert len(np.unique(labels)) > 1


def test_high_obstacle_density_can_disconnect_map() -> None:
    """A high `obstacle_density` on a small map reliably yields >1 component."""
    env = _flat_environment((6, 6))
    cfg = TraversabilityCfg(obstacle_density=0.55)
    graph = build_traversability_graph(env, cfg, gen=np.random.default_rng(123))
    labels = graph.connected_components()
    assert len(np.unique(labels)) > 1
    unique_labels = np.unique(labels)
    first_label_nodes = np.nonzero(labels == unique_labels[0])[0]
    other_label_nodes = np.nonzero(labels == unique_labels[1])[0]
    a, b = int(first_label_nodes[0]), int(other_label_nodes[0])
    assert graph.shortest_path_cost(a, b) == float("inf")
    assert graph.shortest_path(a, b) == []
    assert not graph.is_reachable(a, b)


# --------------------------------------------------------------------------
# Geometric distance >= straight-line distance
# --------------------------------------------------------------------------


def test_path_length_m_is_at_least_straight_line_distance() -> None:
    env = _m4_environment()
    cfg = TraversabilityCfg()
    graph = build_traversability_graph(env, cfg, gen=np.random.default_rng(2))
    if graph.n_nodes < 2:
        pytest.skip("not enough passable nodes in this scenario")

    reachable = graph.reachable_mask(0)
    reachable_nodes = np.nonzero(reachable)[0]
    if reachable_nodes.size < 2:
        pytest.skip("fewer than 2 reachable nodes from node 0")

    rng = np.random.default_rng(4)
    sample = rng.choice(reachable_nodes, size=min(5, reachable_nodes.size), replace=False)
    for dst in sample.tolist():
        length_m = graph.path_length_m(0, dst)
        if not np.isfinite(length_m):
            continue
        xa, ya = graph.node_xy(0)
        xb, yb = graph.node_xy(dst)
        straight = float(np.hypot(xb - xa, yb - ya))
        assert length_m >= straight - 1e-9


def test_path_length_m_zero_for_same_node() -> None:
    env = _flat_environment((5, 5))
    cfg = TraversabilityCfg(obstacle_density=0.0)
    graph = build_traversability_graph(env, cfg, gen=np.random.default_rng(0))
    assert graph.path_length_m(0, 0) == pytest.approx(0.0)
    assert graph.shortest_path_cost(0, 0) == pytest.approx(0.0)
    assert graph.shortest_path(0, 0) == [0]


# --------------------------------------------------------------------------
# reachable_mask / connected_components on a fully connected map
# --------------------------------------------------------------------------


def test_fully_traversable_map_is_one_component_and_all_reachable() -> None:
    env = _flat_environment((6, 6))
    cfg = TraversabilityCfg(obstacle_density=0.0)
    graph = build_traversability_graph(env, cfg, gen=np.random.default_rng(0))
    assert graph.n_nodes == 36
    labels = graph.connected_components()
    assert len(np.unique(labels)) == 1
    assert graph.reachable_mask(0).all()

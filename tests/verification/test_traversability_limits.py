"""Verification tests: UGV traversability-field and routing-graph
limiting-case invariants (CLAUDE.md's "Traversability" section, "Tests must
verify..." bullets; math-model doc SS4.4/SS12.2).

Targets CLAUDE.md's traversability acceptance bullets verbatim:

- "impassable cells are excluded";
- "path cost increases with slope or roughness";
- "unreachable sites return an explicit failure state";
- "graph distance is never less than straight-line distance under
  nonnegative costs".

This is a verification-layer re-establishment of those invariants against
the real shipped Milestone-4 scenario (``configs/experiments/m4_ugv.yaml``),
matching the pattern ``tests/verification/test_uav_mission_limits.py`` uses
for Milestone 3 (a verification-layer check against the actual shipped
configuration, independent of ``tests/unit/test_platforms_ugv.py``, which
exercises the same underlying functions in isolation with ad hoc synthetic
environments/parameters).

Import order note: mirrors ``tests/verification/test_static_survey_limits.py``
/``test_uav_mission_limits.py`` (``config``, ``environment``,
``simulation.seeds``, with ``forest_acoustics.inference`` never imported at
all here) to avoid the ``forest_acoustics.inference`` <->
``forest_acoustics.simulation.engine`` circular-import fragility documented
in ``tests/verification/test_occupancy_recovery.py``'s module docstring (a
pre-existing, already-reported source issue, not fixed here per this task's
tests-only scope; this file does not touch ``forest_acoustics.inference`` at
all, so it is not at risk of triggering it, but the safe import order is
kept anyway for consistency).
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.config import RunConfig, TraversabilityCfg, load_config
from forest_acoustics.environment import (
    Environment,
    build_environment,
    build_traversability_graph,
    passable_mask,
    traversability_field,
)
from forest_acoustics.simulation.seeds import SeedManager

M4_CONFIG_PATH = "configs/experiments/m4_ugv.yaml"


def _m4_config() -> RunConfig:
    return load_config(M4_CONFIG_PATH)


def _m4_env() -> Environment:
    cfg = _m4_config()
    sm = SeedManager(cfg.simulation.master_seed)
    return build_environment(cfg, sm)


def _m4_trav_cfg() -> TraversabilityCfg:
    cfg = _m4_config()
    tcfg = cfg.environment.traversability_params
    assert tcfg is not None
    return tcfg


def _largest_component_nodes(graph) -> np.ndarray:  # type: ignore[no-untyped-def]
    """Node ids belonging to `graph`'s largest connected component.

    The real m4 scenario's default (`obstacle_density=0.15`) traversability
    graph is already fragmented into several components (documented
    finding, not a test bug -- see this module's report), so an arbitrarily
    chosen node (e.g. node 0) is not reliably connected to more than
    itself. Tests that need "several reachable node pairs" draw them from
    the largest component instead, which is guaranteed to have more than
    one member whenever `graph.n_nodes` is large enough (checked at each
    call site).
    """
    labels = graph.connected_components()
    counts = np.bincount(labels)
    biggest_label = int(np.argmax(counts))
    return np.nonzero(labels == biggest_label)[0]


# ---------------------------------------------------------------------------
# "Impassable cells are excluded."
# ---------------------------------------------------------------------------


def test_graph_nodes_are_exactly_the_independently_computed_passable_cells() -> None:
    """Every graph node's underlying grid cell is confirmed passable by
    independently recomputing `traversability_field` + `passable_mask` from
    an identically-seeded fresh generator, and the node set matches that
    mask exactly cell-for-cell (not merely a subset). No impassable cell
    (low `tau` or explicit obstacle) is ever assigned a node id.
    """
    env = _m4_env()
    tcfg = _m4_trav_cfg()
    seed = 12345

    graph = build_traversability_graph(env, tcfg, np.random.default_rng(seed))
    tau, obstacle_mask = traversability_field(env, tcfg, np.random.default_rng(seed))
    expected_passable = passable_mask(tau, obstacle_mask, tcfg)

    assert graph.n_nodes > 0
    assert np.array_equal(graph.passable, expected_passable)
    assert graph.n_nodes == int(expected_passable.sum())

    for node in range(graph.n_nodes):
        iy = int(graph.node_iy[node])
        ix = int(graph.node_ix[node])
        assert bool(expected_passable[iy, ix])
        assert bool(tau[iy, ix] >= tcfg.passable_threshold)
        assert not bool(obstacle_mask[iy, ix])


# ---------------------------------------------------------------------------
# "Graph distance is never less than straight-line distance under
# nonnegative costs."
# ---------------------------------------------------------------------------


def test_path_length_m_never_less_than_straight_line_distance() -> None:
    """For several reachable node pairs on the real m4 graph,
    `path_length_m` (the physical, graph-routed distance) is never smaller
    than the straight-line (Euclidean) distance between the same two cell
    centers -- an 8-connected grid path can only ever be as long as, or
    longer than, a direct line between its endpoints.
    """
    env = _m4_env()
    tcfg = _m4_trav_cfg()
    graph = build_traversability_graph(env, tcfg, np.random.default_rng(1))
    assert graph.n_nodes > 1

    component = _largest_component_nodes(graph)
    assert component.size > 5
    src = int(component[0])

    rng = np.random.default_rng(2)
    reachable = np.nonzero(graph.reachable_mask(src))[0]
    reachable = reachable[reachable != src]
    assert reachable.size > 0
    sample = rng.choice(reachable, size=min(8, reachable.size), replace=False)

    n_pairs_checked = 0
    for dst in sample.tolist():
        length_m = graph.path_length_m(src, int(dst))
        xa, ya = graph.node_xy(src)
        xb, yb = graph.node_xy(int(dst))
        straight_m = float(np.hypot(xb - xa, yb - ya))
        assert np.isfinite(length_m)
        assert length_m >= straight_m - 1e-6
        n_pairs_checked += 1

    assert n_pairs_checked >= 5


# ---------------------------------------------------------------------------
# "Path cost increases with slope or roughness."
# ---------------------------------------------------------------------------


def test_path_cost_monotone_nondecreasing_in_roughness_weight() -> None:
    """Increasing `edge_roughness_weight` (holding every other coefficient
    fixed) never decreases `shortest_path_cost` between a fixed reachable
    node pair.

    This holds by construction, not merely empirically: for any single
    fixed path P, its cost is affine and non-decreasing in
    `edge_roughness_weight` (the per-edge `roughness_avg` term is always
    >= 0), so the graph-wide shortest-path cost -- a minimum, over all
    paths, of those affine functions -- is itself a non-decreasing function
    of the weight (a pointwise minimum of non-decreasing functions is
    non-decreasing). m4's canopy has real spatial variation
    (`std_height_m=5`, `configs/defaults/base.yaml`), so `roughness_penalty`
    is not uniformly zero here, and the cost is checked to *strictly*
    increase across the weight sweep below (not merely assumed to).

    `edge_roughness_weight` only rescales edge costs; it does not change
    `tau`/`passable_mask` (those depend on `roughness_coef`, a different
    field), so the same seed yields an identical node/edge set at every
    weight in the sweep -- the fixed node pair is picked once, from the
    first graph built, and reused unchanged for every other weight.
    """
    env = _m4_env()
    base_tcfg = _m4_trav_cfg()
    seed = 7

    weights = [0.0, 1.0, 5.0, 20.0]
    costs: list[float] = []
    src_dst: tuple[int, int] | None = None
    for w in weights:
        tcfg = base_tcfg.model_copy(update={"edge_roughness_weight": w})
        graph = build_traversability_graph(env, tcfg, np.random.default_rng(seed))
        if src_dst is None:
            component = _largest_component_nodes(graph)
            assert component.size > 1
            src_dst = (int(component[0]), int(component[-1]))
        cost = graph.shortest_path_cost(*src_dst)
        assert np.isfinite(cost)
        costs.append(cost)

    for c_prev, c_next in zip(costs[:-1], costs[1:], strict=True):
        assert c_next >= c_prev - 1e-9
    assert costs[-1] > costs[0]


def test_path_cost_invariant_to_slope_weight_on_currently_flat_terrain() -> None:
    """A stronger, verifiable companion to the "increases with slope"
    invariant above: `forest_acoustics.environment.build_environment`
    currently always synthesizes flat terrain (`flat_terrain`) regardless
    of `EnvironmentCfg.map_type`, so `ground_elevation_m` is uniformly 0 and
    the graph's raw per-edge elevation-difference slope term
    (`abs(elev_v - elev_u)`) is structurally 0 on every edge. Consequently
    `shortest_path_cost` between a fixed reachable node pair must be
    completely *unchanged* as `edge_slope_weight` increases on any
    environment built via `build_environment` today -- a degenerate but
    genuine special case of "does not decrease with slope weight" (0 slope
    contributes 0 regardless of its weight). If this ever fails, either
    terrain synthesis stopped being flat-only or the edge-cost slope term
    stopped reading raw elevation -- both would be genuine regressions
    worth flagging, not something this test papers over.
    """
    env = _m4_env()
    assert np.all(env.ground_elevation_m == 0.0)
    base_tcfg = _m4_trav_cfg()
    seed = 7

    weights = [0.0, 1.0, 10.0, 100.0]
    costs: list[float] = []
    src_dst: tuple[int, int] | None = None
    for w in weights:
        tcfg = base_tcfg.model_copy(update={"edge_slope_weight": w})
        graph = build_traversability_graph(env, tcfg, np.random.default_rng(seed))
        if src_dst is None:
            reachable = np.nonzero(graph.reachable_mask(0))[0]
            reachable = reachable[reachable != 0]
            assert reachable.size > 0
            src_dst = (0, int(reachable[-1]))
        costs.append(graph.shortest_path_cost(*src_dst))

    # Also literally satisfies "does not decrease" (non-decreasing), since
    # every value is expected to be exactly equal.
    for c_prev, c_next in zip(costs[:-1], costs[1:], strict=True):
        assert c_next >= c_prev - 1e-9
    for c in costs[1:]:
        assert c == pytest.approx(costs[0])


# ---------------------------------------------------------------------------
# "Unreachable sites return an explicit failure state."
# ---------------------------------------------------------------------------


def test_high_obstacle_density_disconnects_graph_and_reports_unreachable_explicitly() -> None:
    """A high `obstacle_density` genuinely fragments the 8-connected m4
    grid into multiple connected components (verified computationally
    below via `connected_components`, not assumed): for a node pair drawn
    from two different components, `shortest_path_cost` is exactly `inf`,
    `shortest_path` is the empty list, and `is_reachable` is `False` --
    an explicit failure state, never a crash, a silent default distance,
    or a wrong-but-finite number.
    """
    env = _m4_env()
    tcfg = _m4_trav_cfg().model_copy(update={"obstacle_density": 0.5})
    graph = build_traversability_graph(env, tcfg, np.random.default_rng(99))

    assert graph.n_nodes > 0
    labels = graph.connected_components()
    n_components = int(labels.max()) + 1
    assert n_components > 1

    src = 0
    src_label = int(labels[src])
    other_node = next(i for i in range(graph.n_nodes) if int(labels[i]) != src_label)
    dst = other_node
    dst_label = int(labels[dst])
    assert dst_label != src_label

    assert graph.shortest_path_cost(src, dst) == float("inf")
    assert graph.shortest_path(src, dst) == []
    # NOTE: `is_reachable` is annotated `-> bool` but actually returns
    # `numpy.isfinite(...)`, i.e. a `numpy.bool_` scalar -- not a Python
    # `bool` (`numpy.bool_` is not a `bool` subclass; `np.False_ is False`
    # is itself `False`). Compared by truthiness/equality here rather than
    # `is False` for that reason; see this task's report for the finding.
    assert graph.is_reachable(src, dst) == False  # noqa: E712

    # Sanity check the mask is self-consistent with the component labeling:
    # the reachable set from `src` never includes any node with a
    # different component label.
    reachable_mask = graph.reachable_mask(src)
    assert not np.any(reachable_mask & (labels != src_label))

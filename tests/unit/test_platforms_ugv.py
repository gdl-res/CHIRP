"""Unit tests for the Milestone-4 UGV platform.

Covers `platforms.payload` (`ugv_effective_speed_ms`, `ugv_sensor_quality_db`),
the UGV addition to `platforms.energy` (`ugv_drive_power_w`), and
`platforms.ugv` (self-noise, recording position, and -- the
acceptance-critical invariants -- graph-constrained mission planning that
respects obstacles, reports inaccessible targets, and always returns to base
before violating the energy reserve).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from forest_acoustics.config import TraversabilityCfg, UGVCfg, load_config
from forest_acoustics.environment import (
    Environment,
    Grid,
    build_environment,
    build_traversability_graph,
)
from forest_acoustics.environment.ambient_noise import AmbientNoiseModel
from forest_acoustics.environment.traversability import TraversabilityGraph
from forest_acoustics.platforms.energy import ugv_drive_power_w
from forest_acoustics.platforms.payload import ugv_effective_speed_ms, ugv_sensor_quality_db
from forest_acoustics.platforms.ugv import UGVMission, plan_mission, self_noise_db
from forest_acoustics.simulation.records import StationLayout
from forest_acoustics.simulation.seeds import SeedManager

_REPO_ROOT = Path(__file__).resolve().parents[2]
_M4_EXPERIMENT_PATH = _REPO_ROOT / "configs" / "experiments" / "m4_ugv.yaml"
_UGV_PATH = _REPO_ROOT / "configs" / "platforms" / "ugv_default.yaml"


# ---------------------------------------------------------------------------
# Shared fixtures/helpers
# ---------------------------------------------------------------------------


def _ugv_cfg(**overrides: object) -> UGVCfg:
    cfg = UGVCfg.from_yaml(_UGV_PATH)
    if overrides:
        cfg = cfg.model_copy(update=overrides)
    return cfg


def _m4_env_and_graph() -> tuple[Environment, TraversabilityGraph]:
    """The real Milestone-4 scenario's environment and traversability graph."""
    run_cfg = load_config(_M4_EXPERIMENT_PATH)
    sm = SeedManager(run_cfg.simulation.master_seed)
    env = build_environment(run_cfg, sm)
    tcfg = run_cfg.environment.traversability_params
    assert tcfg is not None
    graph = build_traversability_graph(env, tcfg, gen=sm.generator("routing"))
    return env, graph


def _flat_env_and_graph(
    width_m: float = 200.0, height_m: float = 200.0, resolution_m: float = 20.0
) -> tuple[Environment, TraversabilityGraph]:
    """A fully flat, fully passable, deterministic environment + graph.

    No slope, no canopy roughness, no vegetation, and no obstacles: every
    cell is passable and the 8-connected grid graph is fully connected. Used
    by tests that need a stable, obstacle-free map (battery/payload/sensor/
    determinism checks) so results are not confounded by which cells happen
    to be randomly obstructed.
    """
    grid = Grid(width_m=width_m, height_m=height_m, resolution_m=resolution_m)
    ny, nx = grid.shape
    ground_elevation_m = np.zeros((ny, nx), dtype=np.float64)
    canopy_height_m = np.zeros((ny, nx), dtype=np.float64)
    habitat_class = np.zeros((ny, nx), dtype=np.int64)
    canopy_cover = np.zeros((ny, nx), dtype=np.float64)
    ambient_noise = AmbientNoiseModel(base_db=35.0)
    env = Environment(
        grid=grid,
        ground_elevation_m=ground_elevation_m,
        canopy_height_m=canopy_height_m,
        habitat_class=habitat_class,
        canopy_cover=canopy_cover,
        ambient_noise=ambient_noise,
    )
    tcfg = TraversabilityCfg(obstacle_density=0.0)
    graph = build_traversability_graph(env, tcfg, gen=np.random.default_rng(0))
    return env, graph


def _barrier_env_and_graph() -> tuple[Environment, TraversabilityGraph]:
    """A flat environment with a hand-built impassable wall splitting it in two.

    A 200 m x 200 m, 20 m-resolution (10x10 cell) grid, flat everywhere
    except for an extreme elevation cliff along the middle columns. The
    resulting slope penalty saturates the traversability sigmoid there,
    making those columns impassable and fully disconnecting the left half
    of the domain (x < 80 m) from the right half (x >= 140 m); 8-connected
    stepping cannot bridge the multi-cell-wide wall.
    """
    grid = Grid(width_m=200.0, height_m=200.0, resolution_m=20.0)
    ny, nx = grid.shape
    ground_elevation_m = np.zeros((ny, nx), dtype=np.float64)
    mid = nx // 2
    ground_elevation_m[:, mid] = 1000.0
    canopy_height_m = np.zeros((ny, nx), dtype=np.float64)
    habitat_class = np.zeros((ny, nx), dtype=np.int64)
    canopy_cover = np.zeros((ny, nx), dtype=np.float64)
    ambient_noise = AmbientNoiseModel(base_db=35.0)
    env = Environment(
        grid=grid,
        ground_elevation_m=ground_elevation_m,
        canopy_height_m=canopy_height_m,
        habitat_class=habitat_class,
        canopy_cover=canopy_cover,
        ambient_noise=ambient_noise,
    )
    tcfg = TraversabilityCfg(obstacle_density=0.0)
    graph = build_traversability_graph(env, tcfg, gen=np.random.default_rng(0))
    return env, graph


def _all_impassable_env_and_graph() -> tuple[Environment, TraversabilityGraph]:
    """A flat environment where every cell is a synthetic obstacle.

    ``obstacle_density=1.0`` marks every cell impassable, so the graph has
    zero nodes and `TraversabilityGraph.world_to_node` returns `None`
    everywhere (no passable cell exists at any snap radius) -- used to
    exercise the "base is unplaceable" error path.
    """
    grid = Grid(width_m=100.0, height_m=100.0, resolution_m=20.0)
    ny, nx = grid.shape
    ground_elevation_m = np.zeros((ny, nx), dtype=np.float64)
    canopy_height_m = np.zeros((ny, nx), dtype=np.float64)
    habitat_class = np.zeros((ny, nx), dtype=np.int64)
    canopy_cover = np.zeros((ny, nx), dtype=np.float64)
    ambient_noise = AmbientNoiseModel(base_db=35.0)
    env = Environment(
        grid=grid,
        ground_elevation_m=ground_elevation_m,
        canopy_height_m=canopy_height_m,
        habitat_class=habitat_class,
        canopy_cover=canopy_cover,
        ambient_noise=ambient_noise,
    )
    tcfg = TraversabilityCfg(obstacle_density=1.0)
    graph = build_traversability_graph(env, tcfg, gen=np.random.default_rng(0))
    return env, graph


def _grid_layout(env: Environment, n: int) -> StationLayout:
    """`n` candidate sites on an interior line spanning `env`'s extent."""
    width_m = env.grid.width_m
    height_m = env.grid.height_m
    xs = np.linspace(0.15 * width_m, 0.85 * width_m, n)
    ys = np.full(n, 0.5 * height_m)
    z_m = env.ground_elevation_m_at(xs, ys)
    habitat_covariate = np.zeros(n, dtype=np.float64)
    return StationLayout(
        site_id=np.arange(n, dtype=np.int64),
        x_m=xs,
        y_m=ys,
        z_m=np.asarray(z_m, dtype=np.float64),
        habitat_covariate=habitat_covariate,
    )


# ---------------------------------------------------------------------------
# platforms.payload: ugv_effective_speed_ms, ugv_sensor_quality_db
# ---------------------------------------------------------------------------


def test_ugv_effective_speed_decreases_with_payload() -> None:
    v_light = ugv_effective_speed_ms(_ugv_cfg(payload_mass_kg=1.0))
    v_heavy = ugv_effective_speed_ms(_ugv_cfg(payload_mass_kg=10.0))
    assert v_heavy < v_light
    assert v_light > 0.0
    assert v_heavy > 0.0


def test_ugv_effective_speed_zero_payload_equals_max_speed() -> None:
    cfg = _ugv_cfg(payload_mass_kg=0.0)
    assert ugv_effective_speed_ms(cfg) == pytest.approx(cfg.max_speed_ms)


def test_ugv_sensor_quality_increases_with_payload_and_gain() -> None:
    base = _ugv_cfg(payload_mass_kg=2.0, sensor_quality_gain_per_kg=0.5)
    more_payload = _ugv_cfg(payload_mass_kg=8.0, sensor_quality_gain_per_kg=0.5)
    more_gain = _ugv_cfg(payload_mass_kg=2.0, sensor_quality_gain_per_kg=1.0)
    assert ugv_sensor_quality_db(more_payload) > ugv_sensor_quality_db(base)
    assert ugv_sensor_quality_db(more_gain) > ugv_sensor_quality_db(base)


def test_ugv_sensor_quality_zero_gain_is_equal_sensor_ablation() -> None:
    cfg = _ugv_cfg(payload_mass_kg=8.0, sensor_quality_gain_per_kg=0.0)
    assert ugv_sensor_quality_db(cfg) == 0.0


# ---------------------------------------------------------------------------
# platforms.energy: ugv_drive_power_w
# ---------------------------------------------------------------------------


def test_ugv_drive_power_increases_with_payload_at_fixed_speed() -> None:
    fixed_speed_ms = 1.0
    light = _ugv_cfg(payload_mass_kg=1.0)
    heavy = _ugv_cfg(payload_mass_kg=10.0)
    assert ugv_drive_power_w(heavy, fixed_speed_ms) > ugv_drive_power_w(light, fixed_speed_ms)


def test_ugv_drive_power_increases_with_speed() -> None:
    cfg = _ugv_cfg()
    assert ugv_drive_power_w(cfg, 2.0) > ugv_drive_power_w(cfg, 1.0)


# ---------------------------------------------------------------------------
# platforms.ugv: self_noise_db
# ---------------------------------------------------------------------------


def test_self_noise_mode_ordering_default_cfg() -> None:
    cfg = _ugv_cfg()
    transit = self_noise_db(cfg, "transit")
    settling = self_noise_db(cfg, "settling")
    recording = self_noise_db(cfg, "recording")
    assert transit >= settling >= recording


def test_self_noise_unknown_mode_raises() -> None:
    cfg = _ugv_cfg()
    with pytest.raises(ValueError, match="mode"):
        self_noise_db(cfg, "hover")


# ---------------------------------------------------------------------------
# platforms.ugv: plan_mission -- paths respect obstacles
# ---------------------------------------------------------------------------


def test_plan_mission_paths_respect_obstacles() -> None:
    env, graph = _m4_env_and_graph()
    layout = _grid_layout(env, n=10)
    cfg = _ugv_cfg()

    mission = plan_mission(cfg, env, graph, layout)

    assert mission.log.waypoints_visited > 0

    base_x_m = cfg.base_x_m if cfg.base_x_m is not None else env.grid.width_m / 2.0
    base_y_m = cfg.base_y_m if cfg.base_y_m is not None else env.grid.height_m / 2.0
    base_node = graph.world_to_node(base_x_m, base_y_m)
    assert base_node is not None

    # Every visited waypoint sits exactly on a passable graph node.
    node_sequence = [base_node]
    for wp in mission.visited:
        node = graph.world_to_node(wp.x_m, wp.y_m)
        assert node is not None
        iy, ix = int(graph.node_iy[node]), int(graph.node_ix[node])
        assert bool(graph.passable[iy, ix])
        node_sequence.append(node)
    node_sequence.append(base_node)

    # Every leg's shortest path (base -> waypoints -> base) never traverses
    # an impassable cell.
    for src, dst in zip(node_sequence[:-1], node_sequence[1:], strict=True):
        path = graph.shortest_path(src, dst)
        assert len(path) > 0
        for node in path:
            iy, ix = int(graph.node_iy[node]), int(graph.node_ix[node])
            assert bool(graph.passable[iy, ix])


# ---------------------------------------------------------------------------
# platforms.ugv: plan_mission -- inaccessible targets are reported
# ---------------------------------------------------------------------------


def test_plan_mission_reports_inaccessible_sites() -> None:
    env, graph = _barrier_env_and_graph()
    cfg = _ugv_cfg(base_x_m=50.0, base_y_m=100.0)

    # Left of the wall (x < 80 m): reachable. Right of the wall (x >= 140 m):
    # unreachable (disconnected component).
    x_m = np.array([30.0, 50.0, 70.0, 150.0, 170.0, 190.0])
    y_m = np.full(6, 100.0)
    layout = StationLayout(
        site_id=np.arange(6, dtype=np.int64),
        x_m=x_m,
        y_m=y_m,
        z_m=np.zeros(6, dtype=np.float64),
        habitat_covariate=np.zeros(6, dtype=np.float64),
    )

    mission = plan_mission(cfg, env, graph, layout)

    assert mission.log.waypoints_inaccessible == 3
    assert set(mission.log.inaccessible_site_ids) == {3, 4, 5}
    visited_site_ids = {wp.site_id for wp in mission.visited}
    assert visited_site_ids.isdisjoint({3, 4, 5})
    assert visited_site_ids <= {0, 1, 2}


def test_plan_mission_base_unplaceable_raises() -> None:
    env, graph = _all_impassable_env_and_graph()
    cfg = _ugv_cfg(base_x_m=50.0, base_y_m=50.0)
    layout = _grid_layout(env, n=3)
    with pytest.raises(ValueError, match="base"):
        plan_mission(cfg, env, graph, layout)


# ---------------------------------------------------------------------------
# platforms.ugv: plan_mission -- return before reserve violation
# ---------------------------------------------------------------------------


def test_plan_mission_small_battery_visits_fewer_and_never_violates_reserve() -> None:
    env, graph = _flat_env_and_graph()
    layout = _grid_layout(env, n=5)

    small = _ugv_cfg(battery_wh=15.0)
    large = _ugv_cfg(battery_wh=2000.0)

    mission_small = plan_mission(small, env, graph, layout)
    mission_large = plan_mission(large, env, graph, layout)

    assert mission_small.log.waypoints_visited < mission_large.log.waypoints_visited
    assert mission_large.log.waypoints_visited == layout.n_sites

    for mission, cfg in ((mission_small, small), (mission_large, large)):
        assert mission.log.returned_to_base is True
        assert mission.log.reserve_violated is False
        eps = 1e-6 * cfg.battery_wh
        assert mission.log.energy_wh <= cfg.battery_wh * (1.0 - cfg.reserve_fraction) + eps


# ---------------------------------------------------------------------------
# platforms.ugv: plan_mission -- payload lowers speed, raises energy use
# ---------------------------------------------------------------------------


def test_plan_mission_heavier_payload_visits_no_more_waypoints() -> None:
    env, graph = _flat_env_and_graph()
    layout = _grid_layout(env, n=6)

    light = _ugv_cfg(payload_mass_kg=0.5)
    heavy = _ugv_cfg(payload_mass_kg=20.0)

    mission_light = plan_mission(light, env, graph, layout)
    mission_heavy = plan_mission(heavy, env, graph, layout)

    assert mission_heavy.log.effective_speed_ms < mission_light.log.effective_speed_ms
    assert mission_heavy.log.waypoints_visited <= mission_light.log.waypoints_visited


# ---------------------------------------------------------------------------
# platforms.ugv: plan_mission -- determinism
# ---------------------------------------------------------------------------


def test_plan_mission_deterministic() -> None:
    env, graph = _flat_env_and_graph()
    layout = _grid_layout(env, n=6)
    cfg = _ugv_cfg()

    mission_1 = plan_mission(cfg, env, graph, layout)
    mission_2 = plan_mission(cfg, env, graph, layout)

    assert mission_1.log == mission_2.log
    assert mission_1.arrival_times_s == mission_2.arrival_times_s
    assert mission_1.visited == mission_2.visited


def test_ugv_mission_platform_type_and_sensor() -> None:
    env, graph = _flat_env_and_graph()
    layout = _grid_layout(env, n=3)
    cfg = _ugv_cfg()
    mission = plan_mission(cfg, env, graph, layout)
    assert isinstance(mission, UGVMission)
    assert mission.platform_type == "ugv"
    assert mission.sensor is cfg.sensor
    assert mission.sensor_quality_db == pytest.approx(ugv_sensor_quality_db(cfg))

"""Unit tests for the Milestone-3 UAV platform.

Covers `platforms.payload` (flight power, endurance), the UAV-specific
additions to `platforms.energy` (transit energy, mode power), and
`platforms.uav` (landing feasibility, recording position, self-noise,
and -- the acceptance-critical invariant -- energy-feasible mission
planning that always returns to base before violating the reserve).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from forest_acoustics.config import UAVCfg, load_config
from forest_acoustics.environment import Environment, build_environment
from forest_acoustics.platforms import (
    UAVMission,
    flight_power_w,
    is_landing_feasible,
    max_endurance_s,
    plan_mission,
    recording_mode_power_w,
    recording_position,
    self_noise_db,
    transit_energy_wh,
    transit_time_s,
)
from forest_acoustics.simulation.records import Route
from forest_acoustics.simulation.seeds import SeedManager

_REPO_ROOT = Path(__file__).resolve().parents[2]
_M3_EXPERIMENT_PATH = _REPO_ROOT / "configs" / "experiments" / "m3_uav.yaml"
_UAV_PATH = _REPO_ROOT / "configs" / "platforms" / "uav_default.yaml"


def _env() -> Environment:
    cfg = load_config(_M3_EXPERIMENT_PATH)
    sm = SeedManager(cfg.simulation.master_seed)
    return build_environment(cfg, sm)


def _uav_cfg(**overrides: object) -> UAVCfg:
    uav = UAVCfg.from_yaml(_UAV_PATH)
    if overrides:
        uav = uav.model_copy(update=overrides)
    return uav


def _route(env: Environment, n: int, mode: str = "hover") -> Route:
    """A small hand-built route of `n` waypoints spread across `env`'s extent.

    Waypoints are placed on a line strictly inside the domain so straight-
    line transit legs never leave the surveyed rectangle.
    """
    width_m = env.grid.width_m
    height_m = env.grid.height_m
    xs = np.linspace(0.2 * width_m, 0.8 * width_m, n)
    ys = np.full(n, 0.5 * height_m)
    z_m = env.ground_elevation_m_at(xs, ys) + 30.0
    return Route(
        site_id=np.arange(n, dtype=np.int64),
        x_m=xs,
        y_m=ys,
        z_m=np.asarray(z_m, dtype=np.float64),
        mode=np.full(n, mode, dtype=object),
        base_x_m=0.0,
        base_y_m=0.5 * height_m,
    )


# ---------------------------------------------------------------------------
# platforms.payload
# ---------------------------------------------------------------------------


def test_flight_power_w_arithmetic() -> None:
    cfg = _uav_cfg(
        power_flight_base_w=150.0,
        power_flight_payload_w_per_kg=20.0,
        power_flight_payload_w_per_kg2=2.0,
        payload_mass_kg=1.5,
    )
    expected = 150.0 + 20.0 * 1.5 + 2.0 * 1.5**2
    assert flight_power_w(cfg) == pytest.approx(expected)


def test_max_endurance_s_arithmetic() -> None:
    cfg = _uav_cfg(power_flight_base_w=150.0, battery_wh=200.0, payload_mass_kg=0.0)
    expected = 200.0 / 150.0 * 3600.0
    assert max_endurance_s(cfg) == pytest.approx(expected)


def test_payload_increases_power_and_decreases_endurance() -> None:
    light = _uav_cfg(payload_mass_kg=0.1, power_flight_payload_w_per_kg=20.0)
    heavy = _uav_cfg(payload_mass_kg=2.0, power_flight_payload_w_per_kg=20.0)
    assert flight_power_w(heavy) > flight_power_w(light)
    assert max_endurance_s(heavy) < max_endurance_s(light)


# ---------------------------------------------------------------------------
# platforms.energy: UAV additions
# ---------------------------------------------------------------------------


def test_transit_energy_wh_arithmetic() -> None:
    assert transit_energy_wh(180.0, 3600.0) == pytest.approx(180.0)
    assert transit_energy_wh(100.0, 1800.0) == pytest.approx(50.0)


def test_recording_mode_power_w_maps_modes() -> None:
    cfg = _uav_cfg(power_hover_w=180.0, power_landed_w=5.0, power_idle_w=2.0)
    assert recording_mode_power_w(cfg, "hover") == cfg.power_hover_w
    assert recording_mode_power_w(cfg, "landed") == cfg.power_landed_w
    assert recording_mode_power_w(cfg, "idle") == cfg.power_idle_w
    assert recording_mode_power_w(cfg, "transit") == pytest.approx(flight_power_w(cfg))


def test_recording_mode_power_w_unknown_mode_raises() -> None:
    cfg = _uav_cfg()
    with pytest.raises(ValueError, match="Unknown UAV mode"):
        recording_mode_power_w(cfg, "bogus")


# ---------------------------------------------------------------------------
# platforms.uav: pure helpers
# ---------------------------------------------------------------------------


def test_transit_time_s_arithmetic() -> None:
    cfg = _uav_cfg(cruise_speed_ms=10.0)
    assert transit_time_s(100.0, cfg) == pytest.approx(10.0)


def test_self_noise_db_mode_ordering() -> None:
    cfg = _uav_cfg(
        self_noise_transit_db=60.0,
        self_noise_hover_db=55.0,
        self_noise_landed_db=25.0,
    )
    transit = self_noise_db(cfg, "transit")
    hover = self_noise_db(cfg, "hover")
    landed = self_noise_db(cfg, "landed")
    assert transit >= hover >= landed
    assert transit == cfg.self_noise_transit_db
    assert hover == cfg.self_noise_hover_db
    assert landed == cfg.self_noise_landed_db


def test_self_noise_db_unknown_mode_raises() -> None:
    cfg = _uav_cfg()
    with pytest.raises(ValueError, match="mode must be one of"):
        self_noise_db(cfg, "bogus")


def test_recording_position_hover_vs_landed() -> None:
    env = _env()
    cfg = _uav_cfg(recording_altitude_m=30.0)
    x, y = 50.0, 50.0
    ground = float(env.ground_elevation_m_at(x, y))

    hx, hy, hz = recording_position(env, x, y, cfg, "hover")
    assert (hx, hy) == (x, y)
    assert hz == pytest.approx(ground + cfg.recording_altitude_m)

    lx, ly, lz = recording_position(env, x, y, cfg, "landed")
    assert (lx, ly) == (x, y)
    assert lz == pytest.approx(ground + cfg.sensor.mounting_height_m)


def test_recording_position_unknown_mode_raises() -> None:
    env = _env()
    cfg = _uav_cfg()
    with pytest.raises(ValueError, match="mode must be 'hover' or 'landed'"):
        recording_position(env, 10.0, 10.0, cfg, "bogus")


# ---------------------------------------------------------------------------
# platforms.uav: landing feasibility
# ---------------------------------------------------------------------------


def test_landing_feasible_low_canopy_cover() -> None:
    env = _env()
    cfg = _uav_cfg(landing_canopy_cover_max=1.0)  # accept any cover
    assert is_landing_feasible(env, 50.0, 50.0, cfg) is True


def test_landing_infeasible_dense_canopy_cover() -> None:
    env = _env()
    width_m = env.grid.width_m
    height_m = env.grid.height_m
    xs = np.linspace(0.0, width_m, 8, endpoint=False) + env.grid.resolution_m / 2.0
    ys = np.linspace(0.0, height_m, 8, endpoint=False) + env.grid.resolution_m / 2.0
    covers = env.canopy_cover_at(xs, ys)
    assert np.any(covers > 0.0), "fixture environment has no positive-cover cells to test against"

    # A cell whose cover exceeds a very low threshold must be reported
    # infeasible; a cell at/below the threshold must be reported feasible.
    dense_idx = int(np.argmax(covers))
    open_idx = int(np.argmin(covers))
    cfg = _uav_cfg(landing_canopy_cover_max=float(covers[open_idx]))
    assert is_landing_feasible(env, xs[open_idx], ys[open_idx], cfg) is True
    if covers[dense_idx] > covers[open_idx]:
        assert is_landing_feasible(env, xs[dense_idx], ys[dense_idx], cfg) is False


def test_plan_mission_skips_infeasible_landed_waypoints() -> None:
    env = _env()
    route = _route(env, n=6, mode="landed")
    covers = env.canopy_cover_at(route.x_m, route.y_m)
    median_cover = float(np.median(covers))

    # A restrictive threshold: waypoints above the median cover are
    # infeasible and must be skipped (not visited), but the ones at/below it
    # remain reachable, so the mission should visit strictly fewer than all
    # planned waypoints purely due to landing infeasibility (battery is
    # large enough that energy is not the binding constraint here).
    cfg = _uav_cfg(
        recording_mode="landed",
        landing_canopy_cover_max=median_cover,
        battery_wh=100_000.0,
    )
    mission = plan_mission(cfg, env, route)
    n_feasible = int(np.sum(covers <= median_cover))
    assert mission.log.waypoints_visited == n_feasible
    assert mission.log.waypoints_visited < mission.log.waypoints_planned
    assert all(wp.mode == "landed" for wp in mission.visited)


def test_plan_mission_landed_visits_all_in_low_canopy_env() -> None:
    env = _env()
    route = _route(env, n=5, mode="landed")
    cfg = _uav_cfg(
        recording_mode="landed",
        landing_canopy_cover_max=1.0,  # accept any cover: nothing is skipped
        battery_wh=100_000.0,
    )
    mission = plan_mission(cfg, env, route)
    assert mission.log.waypoints_visited == mission.log.waypoints_planned == 5


# ---------------------------------------------------------------------------
# platforms.uav: plan_mission -- the acceptance-critical reserve invariant
# ---------------------------------------------------------------------------


def test_plan_mission_small_battery_returns_before_reserve_violation() -> None:
    env = _env()
    route = _route(env, n=10, mode="hover")
    cfg = _uav_cfg(battery_wh=20.0, reserve_fraction=0.2, dwell_s=60.0)

    mission = plan_mission(cfg, env, route)
    log = mission.log

    assert log.waypoints_visited < log.waypoints_planned
    assert log.returned_to_base is True
    assert log.reserve_violated is False
    reserve_wh = cfg.reserve_fraction * cfg.battery_wh
    remaining_wh = cfg.battery_wh - log.energy_wh
    assert remaining_wh >= reserve_wh - 1e-6
    assert log.energy_wh <= cfg.battery_wh * (1 - cfg.reserve_fraction) + 1e-6


def test_plan_mission_large_battery_visits_all_waypoints() -> None:
    env = _env()
    route = _route(env, n=6, mode="hover")
    cfg = _uav_cfg(battery_wh=100_000.0, reserve_fraction=0.2, dwell_s=60.0)

    mission = plan_mission(cfg, env, route)
    log = mission.log

    assert log.waypoints_visited == log.waypoints_planned == 6
    assert log.returned_to_base is True
    assert log.reserve_violated is False
    reserve_wh = cfg.reserve_fraction * cfg.battery_wh
    remaining_wh = cfg.battery_wh - log.energy_wh
    assert remaining_wh >= reserve_wh - 1e-6


def test_plan_mission_reserve_never_violated_across_battery_sizes() -> None:
    env = _env()
    route = _route(env, n=8, mode="hover")
    for battery_wh in (5.0, 10.0, 20.0, 50.0, 100.0, 1000.0, 50_000.0):
        cfg = _uav_cfg(battery_wh=battery_wh, reserve_fraction=0.2, dwell_s=30.0)
        mission = plan_mission(cfg, env, route)
        reserve_wh = cfg.reserve_fraction * cfg.battery_wh
        remaining_wh = cfg.battery_wh - mission.log.energy_wh
        assert mission.log.reserve_violated is False
        assert remaining_wh >= reserve_wh - 1e-6
        assert mission.log.returned_to_base is True


def test_plan_mission_payload_reduces_waypoints_visited() -> None:
    env = _env()
    route = _route(env, n=10, mode="hover")

    light_cfg = _uav_cfg(
        battery_wh=25.0,
        payload_mass_kg=0.1,
        power_flight_payload_w_per_kg=100.0,
        dwell_s=30.0,
    )
    heavy_cfg = _uav_cfg(
        battery_wh=25.0,
        payload_mass_kg=3.0,
        power_flight_payload_w_per_kg=100.0,
        dwell_s=30.0,
    )
    assert flight_power_w(heavy_cfg) > flight_power_w(light_cfg)

    light_mission = plan_mission(light_cfg, env, route)
    heavy_mission = plan_mission(heavy_cfg, env, route)

    assert heavy_mission.log.waypoints_visited <= light_mission.log.waypoints_visited
    assert heavy_mission.log.waypoints_visited < light_mission.log.waypoints_visited


# ---------------------------------------------------------------------------
# platforms.uav: energy/time accounting sanity
# ---------------------------------------------------------------------------


def test_plan_mission_recording_time_matches_dwell_times_visited() -> None:
    env = _env()
    route = _route(env, n=5, mode="hover")
    cfg = _uav_cfg(battery_wh=100_000.0, dwell_s=45.0)
    mission = plan_mission(cfg, env, route)
    assert mission.log.recording_time_s == pytest.approx(
        cfg.dwell_s * mission.log.waypoints_visited
    )
    assert mission.log.waypoints_planned == 5


def test_plan_mission_distance_nonnegative_and_zero_for_empty_route() -> None:
    env = _env()
    empty_route = Route.empty(base_x_m=100.0, base_y_m=100.0)
    cfg = _uav_cfg(battery_wh=200.0)
    mission = plan_mission(cfg, env, empty_route)
    assert mission.log.distance_m == pytest.approx(0.0)
    assert mission.log.waypoints_visited == 0
    assert mission.log.waypoints_planned == 0
    assert mission.log.recording_time_s == pytest.approx(0.0)
    assert mission.log.reserve_violated is False


def test_plan_mission_uses_route_base_when_cfg_base_is_none() -> None:
    env = _env()
    route = _route(env, n=1, mode="hover")
    assert route.base_x_m == 0.0
    cfg = _uav_cfg(battery_wh=100_000.0, base_x_m=None, base_y_m=None)
    mission = plan_mission(cfg, env, route)
    # One waypoint out, one back: total distance should be 2x the
    # straight-line distance from route.base to the (only) waypoint.
    one_way = float(np.hypot(route.x_m[0] - route.base_x_m, route.y_m[0] - route.base_y_m))
    assert mission.log.distance_m == pytest.approx(2.0 * one_way)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_plan_mission_is_deterministic() -> None:
    env = _env()
    route = _route(env, n=8, mode="hover")
    cfg = _uav_cfg(battery_wh=25.0, dwell_s=45.0)

    mission_a = plan_mission(cfg, env, route)
    mission_b = plan_mission(cfg, env, route)

    assert mission_a.log == mission_b.log
    assert len(mission_a.visited) == len(mission_b.visited)
    for wp_a, wp_b in zip(mission_a.visited, mission_b.visited, strict=True):
        assert wp_a == wp_b


def test_uav_mission_satisfies_platform_protocol() -> None:
    env = _env()
    route = _route(env, n=3, mode="hover")
    cfg = _uav_cfg(battery_wh=100_000.0)
    mission = plan_mission(cfg, env, route)
    assert isinstance(mission, UAVMission)
    assert mission.platform_type == "uav"
    assert mission.sensor is cfg.sensor

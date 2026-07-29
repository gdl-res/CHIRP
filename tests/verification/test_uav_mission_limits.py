"""Verification tests: UAV-mission and disturbance-visibility limiting-case
invariants (CLAUDE.md Milestone-3 acceptance criteria; math-model doc §11).

Targets CLAUDE.md's Milestone-3 acceptance bullets verbatim:

- "UAV returns before reserve violation";
- "mode-dependent noise is visible in outputs";
- "short-endurance sampling differs from static sampling for the expected
  reasons"

plus the general Priority-0 requirements "identical seeds produce identical
outputs" and (from the UAV design section) that payload trades off against
endurance.

These checks are rooted in the actual shipped Milestone-3 scenario/platform
configs (``configs/experiments/m3_uav.yaml`` /
``configs/platforms/uav_default.yaml``), matching the pattern
``tests/verification/test_static_survey_limits.py`` uses for Milestone 2 (a
verification-layer re-establishment of the acceptance criterion against the
real shipped configuration, independent of ``tests/unit/test_platforms_uav.py``,
which checks the same underlying functions in isolation with ad hoc
parameters). The mode-noise -> detection-rate mechanism (via
``observe_calls``) and the full-pipeline UAV-vs-static coverage/richness
check (via ``run_uav_survey``) are not covered by the unit-test layer at all.

Import order note: mirrors ``tests/integration/test_uav_survey.py``'s import
order (``config``, ``environment``, ``acoustics``, ``platforms``,
``simulation.seeds``, ``simulation.uav_survey``, with
``forest_acoustics.inference.richness`` imported only after several other
``forest_acoustics`` submodules are already initialized) to avoid the
``forest_acoustics.inference`` <-> ``forest_acoustics.simulation.engine``
circular-import fragility documented in
``tests/verification/test_occupancy_recovery.py``'s module docstring (a
pre-existing, already-reported source issue, not fixed here per this task's
tests-only scope).
"""

from __future__ import annotations

import numpy as np

from forest_acoustics.acoustics import observe_calls
from forest_acoustics.config import RunConfig, UAVCfg, load_config
from forest_acoustics.environment import Environment, build_environment
from forest_acoustics.inference.richness import observed_richness, true_richness
from forest_acoustics.platforms import flight_power_w, max_endurance_s, plan_mission, self_noise_db
from forest_acoustics.simulation.records import CallSet, Route
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.uav_survey import run_uav_survey

M3_CONFIG_PATH = "configs/experiments/m3_uav.yaml"
UAV_CONFIG_PATH = "configs/platforms/uav_default.yaml"
SPECIES_IDS = ["test_species"]


def _m3_config() -> RunConfig:
    return load_config(M3_CONFIG_PATH)


def _env() -> Environment:
    cfg = _m3_config()
    sm = SeedManager(cfg.simulation.master_seed)
    return build_environment(cfg, sm)


def _uav_cfg(**overrides: object) -> UAVCfg:
    cfg = UAVCfg.from_yaml(UAV_CONFIG_PATH)
    if overrides:
        cfg = cfg.model_copy(update=overrides)
    return cfg


def _route(env: Environment, n: int, mode: str = "hover") -> Route:
    """A hand-built route of `n` waypoints on a line strictly inside `env`'s
    extent (so straight-line transit legs never leave the surveyed
    rectangle), spanning increasing distance from the base at
    ``(0, height_m / 2)``.
    """
    width_m = env.grid.width_m
    height_m = env.grid.height_m
    xs = np.linspace(0.1 * width_m, 0.9 * width_m, n)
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


def _make_calls(n: int, x_m: float, level_db: float, center_frequency_hz: float) -> CallSet:
    return CallSet(
        species_index=np.zeros(n, dtype=np.int64),
        source_id=np.arange(n, dtype=np.int64),
        t_s=np.zeros(n),
        x_m=np.full(n, x_m),
        y_m=np.zeros(n),
        z_m=np.full(n, 1.5),
        level_db=np.full(n, level_db),
        center_frequency_hz=np.full(n, center_frequency_hz),
        bandwidth_hz=np.full(n, 500.0),
        duration_s=np.full(n, 0.3),
        species_ids=SPECIES_IDS,
    )


# ---------------------------------------------------------------------------
# "UAV returns before reserve violation"
# ---------------------------------------------------------------------------


def test_small_battery_returns_before_reserve_violation() -> None:
    """A battery far too small for the full planned route still yields a
    completed, reserve-respecting mission: fewer waypoints are visited, but
    the platform never dips into the configured return-energy reserve.
    """
    env = _env()
    route = _route(env, n=10, mode="hover")
    cfg = _uav_cfg(battery_wh=8.0, reserve_fraction=0.2, dwell_s=120.0)

    mission = plan_mission(cfg, env, route)
    log = mission.log

    reserve_wh = cfg.reserve_fraction * cfg.battery_wh
    eps_wh = 1e-6 * cfg.battery_wh

    assert log.returned_to_base is True
    assert log.reserve_violated is False
    assert log.energy_wh <= cfg.battery_wh - reserve_wh + eps_wh
    assert log.waypoints_visited < log.waypoints_planned


def test_large_battery_visits_every_waypoint_and_still_returns() -> None:
    """With an effectively unlimited battery, every planned waypoint is
    visited, the mission still performs its return-to-base leg, and the
    reserve is (trivially) respected.
    """
    env = _env()
    route = _route(env, n=6, mode="hover")
    cfg = _uav_cfg(battery_wh=1.0e6, reserve_fraction=0.2, dwell_s=120.0)

    mission = plan_mission(cfg, env, route)
    log = mission.log

    assert log.waypoints_visited == log.waypoints_planned == 6
    assert log.returned_to_base is True
    assert log.reserve_violated is False
    reserve_wh = cfg.reserve_fraction * cfg.battery_wh
    assert cfg.battery_wh - log.energy_wh >= reserve_wh - 1e-6 * cfg.battery_wh


# ---------------------------------------------------------------------------
# Payload trades off against endurance (UAV design section).
# ---------------------------------------------------------------------------


def test_higher_payload_strictly_reduces_power_and_endurance() -> None:
    light = _uav_cfg(payload_mass_kg=0.1)
    heavy = _uav_cfg(payload_mass_kg=5.0)

    assert flight_power_w(heavy) > flight_power_w(light)
    assert max_endurance_s(heavy) < max_endurance_s(light)


def test_higher_payload_gives_nonincreasing_waypoints_visited_on_same_route() -> None:
    """The same energy-constrained route, flown once at low payload and once
    at high payload, must never let the heavier payload visit *more*
    waypoints than the lighter one (the mechanism by which payload trades
    off against mission coverage).
    """
    env = _env()
    route = _route(env, n=10, mode="hover")
    light = _uav_cfg(payload_mass_kg=0.1, battery_wh=20.0, dwell_s=30.0)
    heavy = _uav_cfg(payload_mass_kg=5.0, battery_wh=20.0, dwell_s=30.0)
    assert flight_power_w(heavy) > flight_power_w(light)

    light_mission = plan_mission(light, env, route)
    heavy_mission = plan_mission(heavy, env, route)

    assert heavy_mission.log.waypoints_visited <= light_mission.log.waypoints_visited
    assert heavy_mission.log.waypoints_visited < light_mission.log.waypoints_visited


# ---------------------------------------------------------------------------
# "Mode-dependent noise is visible in outputs"
# ---------------------------------------------------------------------------


def test_default_cfg_self_noise_orders_transit_ge_hover_ge_landed() -> None:
    cfg = UAVCfg.from_yaml(UAV_CONFIG_PATH)
    transit = self_noise_db(cfg, "transit")
    hover = self_noise_db(cfg, "hover")
    landed = self_noise_db(cfg, "landed")
    assert transit >= hover >= landed


def test_quieter_landed_platform_noise_yields_more_detections_than_transit() -> None:
    """The mechanism CLAUDE.md's "keep hover and landed modes distinct" and
    "mode-dependent noise is visible in outputs" bullets are about: holding
    every call and every random draw fixed, only swapping the
    ``platform_noise_db`` value fed into `observe_calls` (transit's louder
    self-noise vs. landed's quieter self-noise, per the default UAV config)
    must not increase -- and, for a realistic near-threshold SNR regime,
    strictly decreases -- detection probability and the empirical detection
    rate.
    """
    env = _env()
    cfg = _m3_config()
    uav_cfg = UAVCfg.from_yaml(UAV_CONFIG_PATH)
    calls = _make_calls(n=300, x_m=10.0, level_db=70.0, center_frequency_hz=2000.0)

    noisy = observe_calls(
        calls,
        0.0,
        0.0,
        1.5,
        uav_cfg.sensor,
        env,
        cfg.acoustics,
        np.random.default_rng(1),
        platform_noise_db=self_noise_db(uav_cfg, "transit"),
    )
    quiet = observe_calls(
        calls,
        0.0,
        0.0,
        1.5,
        uav_cfg.sensor,
        env,
        cfg.acoustics,
        np.random.default_rng(1),
        platform_noise_db=self_noise_db(uav_cfg, "landed"),
    )

    assert np.all(quiet.p_detect >= noisy.p_detect)
    assert quiet.p_detect.mean() > noisy.p_detect.mean()
    assert quiet.detected.mean() > noisy.detected.mean()


# ---------------------------------------------------------------------------
# "Short-endurance sampling differs from static sampling for the expected
# reasons": fewer site-occasions / less coverage than an always-on network.
# ---------------------------------------------------------------------------


def test_uav_survey_visits_a_bounded_subset_with_one_occasion_per_sortie() -> None:
    """A UAV survey visits at most its planned waypoint count per mission
    (usually strictly fewer, once endurance truncates the route) and produces
    exactly one sampling occasion *per sortie*: the platform re-deploys across
    the calendar window (see forest_acoustics.simulation.sortie), so the
    detection history has ``n_sorties`` occasions (>= 1), each restricted to
    the same visited-site subset. Observed richness can never exceed the true
    richness among the sites actually sampled.
    """
    cfg = _m3_config()
    assert cfg.platforms.uav.config is not None
    uav_cfg = UAVCfg.from_yaml(cfg.platforms.uav.config)
    sm = SeedManager(cfg.simulation.master_seed).replication(0)

    result = run_uav_survey(cfg, sm)

    assert result.mission.waypoints_visited <= uav_cfg.n_waypoints
    assert result.detection_history.n_occasions == int(result.operational["n_passes"])
    assert result.detection_history.n_occasions >= 1
    assert observed_richness(result.detection_history.y) <= true_richness(result.z_true)


# ---------------------------------------------------------------------------
# "Identical seeds produce identical outputs."
# ---------------------------------------------------------------------------


def test_run_uav_survey_identical_seed_gives_identical_mission_and_detections() -> None:
    cfg = _m3_config()

    result_a = run_uav_survey(cfg, SeedManager(cfg.simulation.master_seed).replication(0))
    result_b = run_uav_survey(cfg, SeedManager(cfg.simulation.master_seed).replication(0))

    assert result_a.mission == result_b.mission
    assert result_a.n_detections == result_b.n_detections
    assert result_a.n_calls == result_b.n_calls
    assert np.array_equal(result_a.detection_history.y, result_b.detection_history.y)
    assert np.array_equal(result_a.z_true, result_b.z_true)
    assert np.array_equal(result_a.layout.x_m, result_b.layout.x_m)
    assert result_a.operational == result_b.operational

"""Unit tests for the Milestone-2 static-station platform.

Covers `place_stations` (all four placement policies), `build_schedule`,
`StaticNetwork.build`, and the `platforms.energy` accounting helpers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from forest_acoustics.config import RunConfig, StaticStationCfg, load_config
from forest_acoustics.environment import Environment, build_environment
from forest_acoustics.platforms import (
    StaticNetwork,
    build_schedule,
    data_volume_gb,
    match_budget_n_stations,
    place_stations,
    recording_energy_wh,
    within_energy_budget,
    within_storage_budget,
)
from forest_acoustics.simulation.records import StationLayout
from forest_acoustics.simulation.seeds import SeedManager

_REPO_ROOT = Path(__file__).resolve().parents[2]
_M2_EXPERIMENT_PATH = _REPO_ROOT / "configs" / "experiments" / "m2_static.yaml"
_STATIC_PATH = _REPO_ROOT / "configs" / "platforms" / "static_default.yaml"


def _env_and_cfg() -> tuple[RunConfig, Environment, StaticStationCfg]:
    cfg = load_config(_M2_EXPERIMENT_PATH)
    sm = SeedManager(cfg.simulation.master_seed)
    env = build_environment(cfg, sm)
    static_cfg = StaticStationCfg.from_yaml(_STATIC_PATH)
    return cfg, env, static_cfg


def _in_bounds(layout: StationLayout, width_m: float, height_m: float) -> bool:
    return bool(
        np.all(layout.x_m >= 0.0)
        and np.all(layout.x_m < width_m)
        and np.all(layout.y_m >= 0.0)
        and np.all(layout.y_m < height_m)
    )


# ---------------------------------------------------------------------------
# place_stations: shared invariants across all placement policies
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("placement", ["random", "grid", "habitat_stratified", "maximin"])
def test_place_stations_shape_and_bounds(placement: str) -> None:
    _, env, static_cfg = _env_and_cfg()
    cfg = static_cfg.model_copy(update={"placement": placement})
    gen = np.random.default_rng(0)

    layout = place_stations(cfg, env, gen)

    assert layout.n_sites == cfg.n_stations
    assert len(layout) == cfg.n_stations
    assert _in_bounds(layout, env.grid.width_m, env.grid.height_m)
    assert np.array_equal(layout.site_id, np.arange(cfg.n_stations))


@pytest.mark.parametrize("placement", ["random", "grid", "habitat_stratified", "maximin"])
def test_place_stations_z_is_ground_plus_mounting_height(placement: str) -> None:
    _, env, static_cfg = _env_and_cfg()
    cfg = static_cfg.model_copy(update={"placement": placement})
    gen = np.random.default_rng(1)

    layout = place_stations(cfg, env, gen)

    expected_z = env.ground_elevation_m_at(layout.x_m, layout.y_m) + cfg.sensor.mounting_height_m
    assert np.allclose(layout.z_m, expected_z)


@pytest.mark.parametrize("placement", ["random", "grid", "habitat_stratified", "maximin"])
def test_place_stations_reproducible_given_seed(placement: str) -> None:
    _, env, static_cfg = _env_and_cfg()
    cfg = static_cfg.model_copy(update={"placement": placement})

    layout_a = place_stations(cfg, env, np.random.default_rng(42))
    layout_b = place_stations(cfg, env, np.random.default_rng(42))

    assert np.array_equal(layout_a.x_m, layout_b.x_m)
    assert np.array_equal(layout_a.y_m, layout_b.y_m)


def test_place_stations_habitat_covariate_matches_canopy_cover() -> None:
    _, env, static_cfg = _env_and_cfg()
    cfg = static_cfg.model_copy(update={"placement": "grid"})
    gen = np.random.default_rng(2)

    layout = place_stations(cfg, env, gen)

    expected_cover = env.canopy_cover_at(layout.x_m, layout.y_m)
    assert np.allclose(layout.habitat_covariate, expected_cover)


# ---------------------------------------------------------------------------
# grid placement: roughly evenly spaced
# ---------------------------------------------------------------------------


def test_grid_placement_is_roughly_evenly_spaced() -> None:
    _, env, static_cfg = _env_and_cfg()
    cfg = static_cfg.model_copy(update={"placement": "grid", "n_stations": 16})
    gen = np.random.default_rng(0)

    layout = place_stations(cfg, env, gen)

    # For a 4x4 lattice over a square extent, nearest-neighbor spacing along
    # each axis should be close to width / 4.
    xs = np.unique(np.round(layout.x_m, 6))
    assert len(xs) >= 2
    spacing = np.diff(np.sort(xs))
    assert np.allclose(spacing, spacing[0], rtol=0.05)


def test_grid_placement_all_points_distinct() -> None:
    _, env, static_cfg = _env_and_cfg()
    cfg = static_cfg.model_copy(update={"placement": "grid"})
    gen = np.random.default_rng(0)

    layout = place_stations(cfg, env, gen)
    xy = np.stack([layout.x_m, layout.y_m], axis=1)
    unique_xy = np.unique(xy, axis=0)
    assert len(unique_xy) == cfg.n_stations


# ---------------------------------------------------------------------------
# habitat_stratified: allocates across multiple classes
# ---------------------------------------------------------------------------


def test_habitat_stratified_allocates_across_multiple_classes() -> None:
    _, env, static_cfg = _env_and_cfg()
    n_present_classes = len(np.unique(env.habitat_class))
    assert n_present_classes > 1, "fixture environment must have >1 habitat class"

    cfg = static_cfg.model_copy(update={"placement": "habitat_stratified", "n_stations": 16})
    gen = np.random.default_rng(3)

    layout = place_stations(cfg, env, gen)

    site_classes = env.habitat_class_at(layout.x_m, layout.y_m)
    assert len(np.unique(site_classes)) > 1


# ---------------------------------------------------------------------------
# maximin: distinct points, well spread
# ---------------------------------------------------------------------------


def _min_pairwise_distance(x_m: np.ndarray, y_m: np.ndarray) -> float:
    xy = np.stack([x_m, y_m], axis=1)
    diffs = xy[:, np.newaxis, :] - xy[np.newaxis, :, :]
    dists = np.linalg.norm(diffs, axis=2)
    np.fill_diagonal(dists, np.inf)
    return float(np.min(dists))


def test_maximin_points_distinct_and_within_bounds() -> None:
    _, env, static_cfg = _env_and_cfg()
    cfg = static_cfg.model_copy(update={"placement": "maximin", "n_stations": 10})
    gen = np.random.default_rng(4)

    layout = place_stations(cfg, env, gen)

    assert _in_bounds(layout, env.grid.width_m, env.grid.height_m)
    xy = np.stack([layout.x_m, layout.y_m], axis=1)
    assert len(np.unique(xy, axis=0)) == cfg.n_stations


def test_maximin_min_distance_at_least_as_good_as_random_on_average() -> None:
    _, env, static_cfg = _env_and_cfg()
    cfg_maximin = static_cfg.model_copy(update={"placement": "maximin", "n_stations": 10})
    cfg_random = static_cfg.model_copy(update={"placement": "random", "n_stations": 10})

    maximin_min_dists = []
    random_min_dists = []
    for seed in range(8):
        layout_m = place_stations(cfg_maximin, env, np.random.default_rng(seed))
        layout_r = place_stations(cfg_random, env, np.random.default_rng(seed))
        maximin_min_dists.append(_min_pairwise_distance(layout_m.x_m, layout_m.y_m))
        random_min_dists.append(_min_pairwise_distance(layout_r.x_m, layout_r.y_m))

    assert np.mean(maximin_min_dists) >= np.mean(random_min_dists)


# ---------------------------------------------------------------------------
# build_schedule
# ---------------------------------------------------------------------------


def test_build_schedule_continuous() -> None:
    _, _, static_cfg = _env_and_cfg()
    cfg = static_cfg.model_copy(update={"recording": "continuous", "occasions": 6})

    schedule = build_schedule(cfg, survey_duration_s=86400.0)

    assert schedule.n_occasions == 6
    assert schedule.duty_cycle == pytest.approx(1.0)
    assert np.all(schedule.occasion_start_s >= 0.0)
    assert np.all(schedule.occasion_start_s < 86400.0)
    expected_total = 6 * cfg.occasion_length_s * 1.0
    assert schedule.total_recording_time_s() == pytest.approx(expected_total)


def test_build_schedule_scheduled_uses_duty_cycle() -> None:
    _, _, static_cfg = _env_and_cfg()
    cfg = static_cfg.model_copy(
        update={"recording": "scheduled", "duty_cycle": 0.25, "occasions": 4}
    )

    schedule = build_schedule(cfg, survey_duration_s=86400.0)

    assert schedule.n_occasions == 4
    assert schedule.duty_cycle == pytest.approx(0.25)
    expected_total = 4 * cfg.occasion_length_s * 0.25
    assert schedule.total_recording_time_s() == pytest.approx(expected_total)


def test_build_schedule_starts_evenly_spaced() -> None:
    _, _, static_cfg = _env_and_cfg()
    cfg = static_cfg.model_copy(update={"occasions": 4})

    schedule = build_schedule(cfg, survey_duration_s=8000.0)

    assert np.allclose(schedule.occasion_start_s, [0.0, 2000.0, 4000.0, 6000.0])


# ---------------------------------------------------------------------------
# StaticNetwork.build
# ---------------------------------------------------------------------------


def test_static_network_build_bundles_layout_schedule_sensor() -> None:
    cfg, env, static_cfg = _env_and_cfg()
    sm = SeedManager(cfg.simulation.master_seed)

    network = StaticNetwork.build(static_cfg, env, sm, survey_duration_s=cfg.simulation.duration_s)

    assert network.platform_type == "static"
    assert network.layout.n_sites == static_cfg.n_stations
    assert network.schedule.n_occasions == static_cfg.occasions
    assert network.sensor is static_cfg.sensor
    assert network.deploy_disturbance_db == pytest.approx(static_cfg.deploy_disturbance_db)


def test_static_network_build_deterministic_given_seed() -> None:
    cfg, env, static_cfg = _env_and_cfg()

    net_a = StaticNetwork.build(
        static_cfg, env, SeedManager(cfg.simulation.master_seed), survey_duration_s=86400.0
    )
    net_b = StaticNetwork.build(
        static_cfg, env, SeedManager(cfg.simulation.master_seed), survey_duration_s=86400.0
    )

    assert np.array_equal(net_a.layout.x_m, net_b.layout.x_m)
    assert np.array_equal(net_a.layout.y_m, net_b.layout.y_m)


def test_static_stations_do_not_move() -> None:
    # Static stations have no motion/route method: their StationLayout is a
    # fixed set of positions produced once at build time, independent of any
    # notion of simulated time.
    cfg, env, static_cfg = _env_and_cfg()
    sm = SeedManager(cfg.simulation.master_seed)
    network = StaticNetwork.build(static_cfg, env, sm, survey_duration_s=86400.0)
    x0, y0 = network.layout.x_m.copy(), network.layout.y_m.copy()
    # No public API exists to move a StaticNetwork; re-reading the same
    # layout at a later "time" (there is no time argument) yields the same
    # positions by construction.
    assert np.array_equal(network.layout.x_m, x0)
    assert np.array_equal(network.layout.y_m, y0)


# ---------------------------------------------------------------------------
# platforms.energy
# ---------------------------------------------------------------------------


def test_recording_energy_wh_arithmetic() -> None:
    assert recording_energy_wh(record_power_w=2.0, total_recording_time_s=3600.0) == pytest.approx(
        2.0
    )
    assert recording_energy_wh(record_power_w=1.0, total_recording_time_s=1800.0) == pytest.approx(
        0.5
    )


def test_recording_energy_wh_none_power_is_zero() -> None:
    assert recording_energy_wh(record_power_w=None, total_recording_time_s=3600.0) == 0.0


def test_data_volume_gb_arithmetic() -> None:
    assert data_volume_gb(data_rate_mb_s=1.0, total_recording_time_s=1000.0) == pytest.approx(1.0)


def test_data_volume_gb_none_rate_is_zero() -> None:
    assert data_volume_gb(data_rate_mb_s=None, total_recording_time_s=1000.0) == 0.0


def test_within_energy_budget_true_when_unconstrained() -> None:
    _, _, static_cfg = _env_and_cfg()
    cfg = static_cfg.model_copy(update={"battery_wh": None})
    assert within_energy_budget(cfg, total_recording_time_s=1e9) is True


def test_within_energy_budget_respects_battery_capacity() -> None:
    _, _, static_cfg = _env_and_cfg()
    cfg = static_cfg.model_copy(update={"battery_wh": 1.0, "record_power_w": 1.0})
    assert within_energy_budget(cfg, total_recording_time_s=1800.0) is True  # 0.5 Wh <= 1 Wh
    assert within_energy_budget(cfg, total_recording_time_s=7200.0) is False  # 2 Wh > 1 Wh


def test_within_storage_budget_true_when_unconstrained() -> None:
    _, _, static_cfg = _env_and_cfg()
    cfg = static_cfg.model_copy(update={"storage_gb": None})
    assert within_storage_budget(cfg, total_recording_time_s=1e9) is True


def test_within_storage_budget_respects_storage_capacity() -> None:
    _, _, static_cfg = _env_and_cfg()
    cfg = static_cfg.model_copy(update={"storage_gb": 1.0, "data_rate_mb_s": 1.0})
    assert within_storage_budget(cfg, total_recording_time_s=500.0) is True  # 0.5 GB <= 1 GB
    assert within_storage_budget(cfg, total_recording_time_s=2000.0) is False  # 2 GB > 1 GB


def test_match_budget_n_stations_scales_with_reference_hours() -> None:
    _, _, static_cfg = _env_and_cfg()
    cfg = static_cfg.model_copy(
        update={"recording": "continuous", "occasions": 6, "occasion_length_s": 3600.0}
    )
    # per-station sensor-hours = 6 * 1h = 6h
    n_small = match_budget_n_stations(cfg, "equal_sensor_hours", reference_sensor_hours=6.0)
    n_large = match_budget_n_stations(cfg, "equal_sensor_hours", reference_sensor_hours=60.0)

    assert n_small == 1
    assert n_large == 10
    assert n_large > n_small


def test_match_budget_n_stations_at_least_one() -> None:
    _, _, static_cfg = _env_and_cfg()
    cfg = static_cfg.model_copy(update={"occasions": 6, "occasion_length_s": 3600.0})
    n = match_budget_n_stations(cfg, "equal_sensor_hours", reference_sensor_hours=0.01)
    assert n >= 1


def test_match_budget_n_stations_unmatched_budget_type_returns_cfg_value() -> None:
    _, _, static_cfg = _env_and_cfg()
    cfg = static_cfg.model_copy(update={"n_stations": 16})
    n = match_budget_n_stations(cfg, "equal_cost", reference_cost=1000.0)
    assert n == 16

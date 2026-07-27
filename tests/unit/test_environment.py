"""Unit tests for the forest environment module (Milestone 2)."""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.config import load_config
from forest_acoustics.environment import (
    AmbientNoiseModel,
    Environment,
    Grid,
    build_environment,
    classify_habitat,
    correlated_terrain,
    flat_terrain,
    synthetic_canopy,
    synthetic_canopy_cover,
)
from forest_acoustics.simulation.seeds import SeedManager

SMOKE_CONFIG_PATH = "configs/experiments/smoke.yaml"


# --------------------------------------------------------------------------
# Grid
# --------------------------------------------------------------------------


def test_grid_shape_and_cell_area() -> None:
    grid = Grid(width_m=40.0, height_m=40.0, resolution_m=10.0)
    assert grid.nx == 4
    assert grid.ny == 4
    assert grid.shape == (4, 4)
    assert grid.cell_area_m2 == pytest.approx(100.0)


@pytest.mark.parametrize(("bad_kwargs"), [{"width_m": 0}, {"height_m": -1}, {"resolution_m": 0}])
def test_grid_rejects_nonpositive_dims(bad_kwargs: dict) -> None:
    kwargs = {"width_m": 40.0, "height_m": 40.0, "resolution_m": 10.0}
    kwargs.update(bad_kwargs)
    with pytest.raises(ValueError):
        Grid(**kwargs)


def test_world_to_index_index_to_world_round_trip_scalar() -> None:
    grid = Grid(width_m=40.0, height_m=40.0, resolution_m=10.0)
    for ix, iy in [(0, 0), (1, 2), (3, 3)]:
        x_m, y_m = grid.index_to_world(ix, iy)
        ix2, iy2 = grid.world_to_index(x_m, y_m)
        assert (ix2, iy2) == (ix, iy)


def test_world_to_index_round_trip_array() -> None:
    grid = Grid(width_m=40.0, height_m=40.0, resolution_m=10.0)
    ix = np.array([0, 1, 2, 3])
    iy = np.array([3, 2, 1, 0])
    x_m, y_m = grid.index_to_world(ix, iy)
    ix2, iy2 = grid.world_to_index(x_m, y_m)
    assert np.array_equal(ix2, ix)
    assert np.array_equal(iy2, iy)


def test_world_to_index_maps_any_point_in_cell_to_same_index() -> None:
    grid = Grid(width_m=40.0, height_m=40.0, resolution_m=10.0)
    # Every point strictly inside cell (ix=1, iy=2) -> x in [10, 20), y in [20, 30).
    for x_m, y_m in [(10.0, 20.0), (15.0, 25.0), (19.999, 29.999)]:
        assert grid.world_to_index(x_m, y_m) == (1, 2)


def test_world_to_index_clips_out_of_range() -> None:
    grid = Grid(width_m=40.0, height_m=40.0, resolution_m=10.0)
    assert grid.world_to_index(-100.0, -100.0) == (0, 0)
    assert grid.world_to_index(1e6, 1e6) == (3, 3)


def test_in_bounds_scalar_and_array() -> None:
    grid = Grid(width_m=40.0, height_m=40.0, resolution_m=10.0)
    assert bool(grid.in_bounds(0.0, 0.0))
    assert not bool(grid.in_bounds(-1.0, 0.0))
    assert not bool(grid.in_bounds(40.0, 0.0))  # exclusive far edge
    assert not bool(grid.in_bounds(0.0, 40.0))

    x = np.array([-1.0, 0.0, 39.9, 40.0])
    y = np.array([0.0, 0.0, 0.0, 0.0])
    result = grid.in_bounds(x, y)
    assert isinstance(result, np.ndarray)
    assert np.array_equal(result, np.array([False, True, True, False]))


# --------------------------------------------------------------------------
# terrain / canopy / habitat synthesis functions
# --------------------------------------------------------------------------


def test_flat_terrain_is_zero() -> None:
    grid = Grid(width_m=40.0, height_m=40.0, resolution_m=10.0)
    terrain = flat_terrain(grid)
    assert terrain.shape == grid.shape
    assert np.array_equal(terrain, np.zeros(grid.shape))


def test_correlated_terrain_is_smooth_and_scaled() -> None:
    grid = Grid(width_m=200.0, height_m=200.0, resolution_m=10.0)
    rng = np.random.default_rng(0)
    terrain = correlated_terrain(grid, rng, relief_m=5.0, correlation_m=50.0)
    assert terrain.shape == grid.shape
    assert np.isfinite(terrain).all()
    assert terrain.std() == pytest.approx(5.0, rel=0.5)


def test_synthetic_canopy_nonnegative_and_shape() -> None:
    grid = Grid(width_m=200.0, height_m=200.0, resolution_m=10.0)
    rng = np.random.default_rng(1)
    canopy = synthetic_canopy(grid, rng, mean_height_m=25.0, std_height_m=5.0, correlation_m=50.0)
    assert canopy.shape == grid.shape
    assert np.all(canopy >= 0.0)


def test_synthetic_canopy_zero_std_is_homogeneous() -> None:
    grid = Grid(width_m=40.0, height_m=40.0, resolution_m=10.0)
    rng = np.random.default_rng(2)
    canopy = synthetic_canopy(grid, rng, mean_height_m=25.0, std_height_m=0.0)
    assert np.array_equal(canopy, np.full(grid.shape, 25.0))


def test_synthetic_canopy_cover_in_unit_interval() -> None:
    grid = Grid(width_m=200.0, height_m=200.0, resolution_m=10.0)
    rng = np.random.default_rng(3)
    cover = synthetic_canopy_cover(grid, rng, correlation_m=50.0)
    assert cover.shape == grid.shape
    assert np.all(cover >= 0.0) and np.all(cover <= 1.0)


def test_classify_habitat_range_and_shape() -> None:
    grid = Grid(width_m=200.0, height_m=200.0, resolution_m=10.0)
    rng = np.random.default_rng(4)
    cover = synthetic_canopy_cover(grid, rng)
    classes = classify_habitat(cover, n_classes=3)
    assert classes.shape == cover.shape
    assert classes.dtype.kind in ("i", "u")
    assert set(np.unique(classes)).issubset({0, 1, 2})


def test_classify_habitat_single_class() -> None:
    cover = np.array([[0.1, 0.9], [0.5, 0.0]])
    classes = classify_habitat(cover, n_classes=1)
    assert np.array_equal(classes, np.zeros_like(cover, dtype=np.int64))


# --------------------------------------------------------------------------
# AmbientNoiseModel
# --------------------------------------------------------------------------


def test_ambient_noise_model_deterministic_without_rng() -> None:
    model = AmbientNoiseModel(base_db=35.0, diel_amplitude_db=3.0, stochastic_sd_db=2.0)
    a = model.level_db(2000.0, 0.0)
    b = model.level_db(2000.0, 0.0)
    assert a == b
    assert np.isfinite(a)


def test_ambient_noise_model_diel_variation_present() -> None:
    model = AmbientNoiseModel(base_db=35.0, diel_amplitude_db=5.0, stochastic_sd_db=0.0)
    noon = model.level_db(2000.0, t_s=0.0)
    quarter_day = model.level_db(2000.0, t_s=86400.0 / 4.0)
    assert noon == pytest.approx(35.0 + 5.0)
    assert quarter_day == pytest.approx(35.0, abs=1e-9)
    assert noon != pytest.approx(quarter_day)


def test_ambient_noise_model_no_diel_variation_when_amplitude_zero() -> None:
    model = AmbientNoiseModel(base_db=35.0, diel_amplitude_db=0.0, stochastic_sd_db=0.0)
    a = model.level_db(2000.0, t_s=0.0)
    b = model.level_db(2000.0, t_s=12345.0)
    assert a == pytest.approx(b)
    assert a == pytest.approx(35.0)


def test_ambient_noise_model_stochastic_with_rng_varies() -> None:
    model = AmbientNoiseModel(base_db=35.0, diel_amplitude_db=0.0, stochastic_sd_db=2.0)
    rng = np.random.default_rng(42)
    draws = np.array([model.level_db(2000.0, 0.0, rng=rng) for _ in range(50)])
    assert np.isfinite(draws).all()
    assert draws.std() > 0.0


def test_ambient_noise_model_vectorized_over_t() -> None:
    model = AmbientNoiseModel(base_db=35.0, diel_amplitude_db=4.0, stochastic_sd_db=0.0)
    t = np.array([0.0, 86400.0 / 2.0])
    levels = model.level_db(2000.0, t)
    assert levels.shape == (2,)
    assert levels[0] == pytest.approx(39.0)
    assert levels[1] == pytest.approx(31.0)


def test_ambient_noise_model_rejects_negative_amplitude() -> None:
    with pytest.raises(ValueError):
        AmbientNoiseModel(base_db=35.0, diel_amplitude_db=-1.0)


# --------------------------------------------------------------------------
# Environment / build_environment
# --------------------------------------------------------------------------


def _small_env() -> Environment:
    cfg = load_config(SMOKE_CONFIG_PATH)
    sm = SeedManager(cfg.simulation.master_seed)
    return build_environment(cfg, sm)


def test_build_environment_shapes_and_invariants() -> None:
    env = _small_env()
    shape = env.grid.shape
    assert env.ground_elevation_m.shape == shape
    assert env.canopy_height_m.shape == shape
    assert env.habitat_class.shape == shape
    assert env.canopy_cover.shape == shape

    assert np.all(env.canopy_height_m >= 0.0)
    assert np.all(env.canopy_cover >= 0.0) and np.all(env.canopy_cover <= 1.0)
    assert np.array_equal(env.ground_elevation_m, np.zeros(shape))


def test_build_environment_rejects_mismatched_field_shape() -> None:
    cfg = load_config(SMOKE_CONFIG_PATH)
    sm = SeedManager(cfg.simulation.master_seed)
    env = build_environment(cfg, sm)
    with pytest.raises(ValueError):
        Environment(
            grid=env.grid,
            ground_elevation_m=np.zeros((1, 1)),
            canopy_height_m=env.canopy_height_m,
            habitat_class=env.habitat_class,
            canopy_cover=env.canopy_cover,
            ambient_noise=env.ambient_noise,
        )


def test_build_environment_rejects_out_of_range_canopy_cover() -> None:
    cfg = load_config(SMOKE_CONFIG_PATH)
    sm = SeedManager(cfg.simulation.master_seed)
    env = build_environment(cfg, sm)
    bad_cover = env.canopy_cover.copy()
    bad_cover[0, 0] = 1.5
    with pytest.raises(ValueError):
        Environment(
            grid=env.grid,
            ground_elevation_m=env.ground_elevation_m,
            canopy_height_m=env.canopy_height_m,
            habitat_class=env.habitat_class,
            canopy_cover=bad_cover,
            ambient_noise=env.ambient_noise,
        )


def test_build_environment_deterministic_across_seed_managers() -> None:
    cfg = load_config(SMOKE_CONFIG_PATH)
    env_a = build_environment(cfg, SeedManager(cfg.simulation.master_seed))
    env_b = build_environment(cfg, SeedManager(cfg.simulation.master_seed))

    assert np.array_equal(env_a.ground_elevation_m, env_b.ground_elevation_m)
    assert np.array_equal(env_a.canopy_height_m, env_b.canopy_height_m)
    assert np.array_equal(env_a.canopy_cover, env_b.canopy_cover)
    assert np.array_equal(env_a.habitat_class, env_b.habitat_class)


def test_build_environment_uses_documented_ambient_defaults_when_absent() -> None:
    env = _small_env()
    # smoke.yaml (deep-merged over base.yaml) does not set acoustics.ambient_noise,
    # so the documented fallback defaults apply.
    assert env.ambient_noise.base_db == pytest.approx(35.0)
    assert env.ambient_noise.diel_amplitude_db == pytest.approx(0.0)
    assert env.ambient_noise.stochastic_sd_db == pytest.approx(0.0)


def test_environment_point_queries_scalar() -> None:
    env = _small_env()
    x_m, y_m = env.grid.index_to_world(1, 2)
    assert env.canopy_height_m_at(x_m, y_m) == pytest.approx(env.canopy_height_m[2, 1])
    assert env.canopy_cover_at(x_m, y_m) == pytest.approx(env.canopy_cover[2, 1])
    assert env.ground_elevation_m_at(x_m, y_m) == pytest.approx(env.ground_elevation_m[2, 1])
    assert env.habitat_class_at(x_m, y_m) == env.habitat_class[2, 1]


def test_environment_point_queries_vectorized() -> None:
    env = _small_env()
    ix = np.array([0, 1, 2, 3])
    iy = np.array([0, 1, 2, 3])
    x_m, y_m = env.grid.index_to_world(ix, iy)

    heights = env.canopy_height_m_at(x_m, y_m)
    assert heights.shape == (4,)
    assert np.allclose(heights, env.canopy_height_m[iy, ix])

    covers = env.canopy_cover_at(x_m, y_m)
    assert covers.shape == (4,)
    assert np.allclose(covers, env.canopy_cover[iy, ix])


def test_environment_ambient_noise_db_finite_and_deterministic_without_rng() -> None:
    env = _small_env()
    a = env.ambient_noise_db(2000.0, 5.0, 5.0, t_s=0.0)
    b = env.ambient_noise_db(2000.0, 5.0, 5.0, t_s=0.0)
    assert np.isfinite(a)
    assert a == pytest.approx(b)


def test_environment_ambient_noise_db_diel_variation_when_configured() -> None:
    cfg = load_config(SMOKE_CONFIG_PATH)
    sm = SeedManager(cfg.simulation.master_seed)
    env = build_environment(cfg, sm)
    env.ambient_noise = AmbientNoiseModel(base_db=35.0, diel_amplitude_db=4.0, stochastic_sd_db=0.0)

    level_t0 = env.ambient_noise_db(2000.0, 5.0, 5.0, t_s=0.0)
    level_t_half_day = env.ambient_noise_db(2000.0, 5.0, 5.0, t_s=86400.0 / 2.0)
    assert level_t0 != pytest.approx(level_t_half_day)


def test_environment_ambient_noise_db_vectorized_over_locations() -> None:
    env = _small_env()
    x_m = np.array([1.0, 11.0, 21.0])
    y_m = np.array([1.0, 11.0, 21.0])
    levels = env.ambient_noise_db(2000.0, x_m, y_m, t_s=0.0)
    assert levels.shape == (3,)
    assert np.isfinite(levels).all()


def test_environment_ambient_noise_db_returns_scalar_for_scalar_inputs() -> None:
    env = _small_env()
    level = env.ambient_noise_db(2000.0, 5.0, 5.0, t_s=0.0)
    assert np.ndim(level) == 0

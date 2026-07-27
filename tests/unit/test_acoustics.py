"""Unit tests for the Milestone-2 acoustic propagation, masking, and detection
models in `forest_acoustics.acoustics`.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.acoustics import (
    atmospheric_loss_db,
    combine_levels_db,
    detection_probability,
    distance_3d_m,
    observe_calls,
    received_level_db,
    sample_detection,
    snr_db,
    spreading_loss_db,
    vegetation_loss_db,
)
from forest_acoustics.config import AcousticsCfg, SensorCfg, load_config
from forest_acoustics.environment import Environment, build_environment
from forest_acoustics.simulation.records import CallSet, DetectionResult
from forest_acoustics.simulation.seeds import SeedManager

SMOKE_CONFIG_PATH = "configs/experiments/smoke.yaml"

SPECIES_IDS = ["test_species"]


def _small_env() -> Environment:
    cfg = load_config(SMOKE_CONFIG_PATH)
    sm = SeedManager(cfg.simulation.master_seed)
    return build_environment(cfg, sm)


def _acoustics_cfg(**overrides: float | str) -> AcousticsCfg:
    kwargs: dict = dict(
        propagation_model="band_attenuation",
        stochastic_sd_db=0.0,
        ambient_noise_model="diel_habitat",
        spreading_exponent_db=20.0,
        air_absorption_db_per_m=0.01,
        veg_attenuation_db_per_m=0.02,
        detection_beta0=-5.0,
        detection_beta1=0.5,
    )
    kwargs.update(overrides)
    return AcousticsCfg(**kwargs)


def _sensor_cfg(**overrides: float | int | str) -> SensorCfg:
    kwargs: dict = dict(
        id="test",
        self_noise_db=15.0,
        sensitivity_db=0.0,
        passband_low_hz=100.0,
        passband_high_hz=10000.0,
        mounting_height_m=1.5,
        array_size=1,
        array_gain_db=0.0,
    )
    kwargs.update(overrides)
    return SensorCfg(**kwargs)


def _make_calls(
    n: int,
    x_m: np.ndarray,
    y_m: np.ndarray,
    z_m: np.ndarray,
    level_db: np.ndarray,
    center_frequency_hz: np.ndarray,
) -> CallSet:
    return CallSet(
        species_index=np.zeros(n, dtype=np.int64),
        source_id=np.arange(n, dtype=np.int64),
        t_s=np.zeros(n),
        x_m=x_m,
        y_m=y_m,
        z_m=z_m,
        level_db=level_db,
        center_frequency_hz=center_frequency_hz,
        bandwidth_hz=np.full(n, 500.0),
        duration_s=np.full(n, 0.3),
        species_ids=SPECIES_IDS,
    )


# ---------------------------------------------------------------------------
# attenuation.py
# ---------------------------------------------------------------------------


def test_spreading_loss_db_monotonic_in_r() -> None:
    r = np.array([1.0, 10.0, 100.0, 1000.0])
    loss = spreading_loss_db(r, exponent_db=20.0)
    assert np.all(np.diff(loss) > 0.0)
    assert loss[0] == pytest.approx(0.0)


def test_spreading_loss_db_clamps_below_r0() -> None:
    loss = spreading_loss_db(np.array([0.0, 0.5, 1.0]), exponent_db=20.0, r0_m=1.0)
    assert np.array_equal(loss, np.zeros(3))


def test_atmospheric_loss_db_monotonic_and_linear() -> None:
    r = np.array([0.0, 100.0, 200.0, 300.0])
    loss = atmospheric_loss_db(r, coef_db_per_m=0.05)
    assert np.allclose(loss, 0.05 * r)
    assert np.all(np.diff(loss) > 0.0)


def test_atmospheric_loss_db_zero_coef_is_zero() -> None:
    loss = atmospheric_loss_db(np.array([10.0, 500.0]), coef_db_per_m=0.0)
    assert np.array_equal(loss, np.zeros(2))


def test_vegetation_loss_db_monotonic_in_r_and_cover() -> None:
    r = np.array([0.0, 100.0, 200.0])
    loss_low_cover = vegetation_loss_db(r, veg_coef_db_per_m=0.05, canopy_cover=0.2)
    loss_high_cover = vegetation_loss_db(r, veg_coef_db_per_m=0.05, canopy_cover=0.8)
    assert np.all(np.diff(loss_low_cover) >= 0.0)
    assert np.all(loss_high_cover >= loss_low_cover)


def test_vegetation_loss_db_zero_cover_is_zero() -> None:
    loss = vegetation_loss_db(np.array([10.0, 500.0]), veg_coef_db_per_m=0.1, canopy_cover=0.0)
    assert np.array_equal(loss, np.zeros(2))


# ---------------------------------------------------------------------------
# propagation.py
# ---------------------------------------------------------------------------


def test_distance_3d_m_basic() -> None:
    d = distance_3d_m(0.0, 0.0, 0.0, 3.0, 4.0, 0.0)
    assert d == pytest.approx(5.0)


def test_distance_3d_m_vectorized() -> None:
    d = distance_3d_m(
        np.array([0.0, 0.0]),
        np.array([0.0, 0.0]),
        np.array([0.0, 0.0]),
        np.array([3.0, 0.0]),
        np.array([4.0, 0.0]),
        np.array([0.0, 5.0]),
    )
    assert np.allclose(d, [5.0, 5.0])


def test_received_level_db_strictly_decreases_with_distance() -> None:
    r = np.array([1.0, 10.0, 50.0, 100.0, 500.0, 1000.0])
    level = received_level_db(
        90.0,
        r,
        spreading_exponent_db=20.0,
        air_coef_db_per_m=0.01,
        veg_coef_db_per_m=0.02,
        canopy_cover=0.5,
        gen=None,
        stochastic_sd_db=0.0,
    )
    assert np.all(np.diff(level) < 0.0)


def test_received_level_db_deterministic_without_gen() -> None:
    a = received_level_db(
        90.0,
        100.0,
        spreading_exponent_db=20.0,
        air_coef_db_per_m=0.0,
        veg_coef_db_per_m=0.0,
        canopy_cover=0.0,
    )
    b = received_level_db(
        90.0,
        100.0,
        spreading_exponent_db=20.0,
        air_coef_db_per_m=0.0,
        veg_coef_db_per_m=0.0,
        canopy_cover=0.0,
    )
    assert a == pytest.approx(b)
    # 20*log10(100/1) == 40 dB spreading loss.
    assert a == pytest.approx(50.0)


def test_received_level_db_stochastic_adds_variation() -> None:
    gen = np.random.default_rng(0)
    draws = np.array(
        [
            float(
                received_level_db(
                    90.0,
                    100.0,
                    spreading_exponent_db=20.0,
                    air_coef_db_per_m=0.0,
                    veg_coef_db_per_m=0.0,
                    canopy_cover=0.0,
                    gen=gen,
                    stochastic_sd_db=3.0,
                )
            )
            for _ in range(200)
        ]
    )
    assert draws.std() == pytest.approx(3.0, rel=0.3)


def test_received_level_db_zero_sd_ignores_gen() -> None:
    gen = np.random.default_rng(1)
    a = received_level_db(
        90.0,
        100.0,
        spreading_exponent_db=20.0,
        air_coef_db_per_m=0.0,
        veg_coef_db_per_m=0.0,
        canopy_cover=0.0,
        gen=gen,
        stochastic_sd_db=0.0,
    )
    assert a == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# masking.py
# ---------------------------------------------------------------------------


def test_combine_levels_db_equal_levels_power_sum() -> None:
    combined = combine_levels_db(70.0, 70.0)
    assert float(combined) == pytest.approx(70.0 + 10.0 * np.log10(2.0))


def test_combine_levels_db_neg_inf_is_no_op() -> None:
    combined = combine_levels_db(60.0, float("-inf"))
    assert float(combined) == pytest.approx(60.0)


def test_combine_levels_db_all_neg_inf_is_neg_inf() -> None:
    combined = combine_levels_db(float("-inf"), float("-inf"))
    assert float(combined) == float("-inf")


def test_combine_levels_db_three_levels() -> None:
    combined = combine_levels_db(50.0, 50.0, 50.0)
    expected = 10.0 * np.log10(3.0 * 10 ** (50.0 / 10.0))
    assert float(combined) == pytest.approx(expected)


def test_combine_levels_db_vectorized() -> None:
    a = np.array([50.0, 60.0, 70.0])
    b = np.array([50.0, 60.0, 70.0])
    combined = combine_levels_db(a, b)
    assert combined.shape == (3,)
    assert np.allclose(combined, a + 10.0 * np.log10(2.0))


def test_combine_levels_db_requires_at_least_one_argument() -> None:
    with pytest.raises(ValueError):
        combine_levels_db()


# ---------------------------------------------------------------------------
# detection.py
# ---------------------------------------------------------------------------


def test_snr_db_arithmetic() -> None:
    assert float(snr_db(60.0, 20.0)) == pytest.approx(40.0)
    assert float(snr_db(20.0, 60.0)) == pytest.approx(-40.0)


def test_detection_probability_increasing_in_snr() -> None:
    snr = np.array([-20.0, -10.0, 0.0, 10.0, 20.0])
    p = detection_probability(snr, beta0=-5.0, beta1=0.5)
    assert np.all(np.diff(p) > 0.0)


def test_detection_probability_in_open_unit_interval() -> None:
    snr = np.array([-60.0, 0.0, 60.0])
    p = detection_probability(snr, beta0=-5.0, beta1=0.5)
    assert np.all(p > 0.0)
    assert np.all(p < 1.0)
    assert np.isfinite(p).all()


def test_detection_probability_scalar_returns_scalar() -> None:
    p = detection_probability(0.0, beta0=-5.0, beta1=0.5)
    assert np.ndim(p) == 0


def test_sample_detection_reproducible() -> None:
    p = np.full(1000, 0.5)
    a = sample_detection(p, np.random.default_rng(42))
    b = sample_detection(p, np.random.default_rng(42))
    assert np.array_equal(a, b)
    rate = a.mean()
    assert rate == pytest.approx(0.5, abs=0.05)


def test_sample_detection_extremes() -> None:
    gen = np.random.default_rng(0)
    always = sample_detection(np.ones(50), gen)
    never = sample_detection(np.zeros(50), gen)
    assert np.all(always)
    assert not np.any(never)


# ---------------------------------------------------------------------------
# observe_calls
# ---------------------------------------------------------------------------


def test_observe_calls_returns_right_length_and_dtypes() -> None:
    env = _small_env()
    acoustics = _acoustics_cfg()
    sensor = _sensor_cfg()
    n = 4
    calls = _make_calls(
        n,
        x_m=np.array([5.0, 15.0, 25.0, 35.0]),
        y_m=np.array([5.0, 15.0, 25.0, 35.0]),
        z_m=np.array([1.0, 1.0, 1.0, 1.0]),
        level_db=np.full(n, 90.0),
        center_frequency_hz=np.full(n, 2000.0),
    )
    gen = np.random.default_rng(0)
    result = observe_calls(calls, 0.0, 0.0, 1.5, sensor, env, acoustics, gen)
    assert isinstance(result, DetectionResult)
    assert len(result) == n
    for field in (
        result.received_level_db,
        result.noise_db,
        result.snr_db,
        result.p_detect,
    ):
        assert field.shape == (n,)
        assert np.isfinite(field).all()
    assert result.detected.shape == (n,)
    assert result.detected.dtype == bool
    assert np.all(result.p_detect >= 0.0) and np.all(result.p_detect <= 1.0)


def test_observe_calls_empty_call_set() -> None:
    env = _small_env()
    acoustics = _acoustics_cfg()
    sensor = _sensor_cfg()
    calls = CallSet.empty(SPECIES_IDS)
    gen = np.random.default_rng(0)
    result = observe_calls(calls, 0.0, 0.0, 1.5, sensor, env, acoustics, gen)
    assert len(result) == 0


def test_observe_calls_out_of_passband_forces_zero_p_detect() -> None:
    env = _small_env()
    acoustics = _acoustics_cfg()
    sensor = _sensor_cfg(passband_low_hz=1000.0, passband_high_hz=5000.0)
    calls = _make_calls(
        2,
        x_m=np.array([5.0, 5.0]),
        y_m=np.array([5.0, 5.0]),
        z_m=np.array([1.0, 1.0]),
        level_db=np.array([90.0, 90.0]),
        # First call is out of passband (too low), second is in-band.
        center_frequency_hz=np.array([200.0, 2000.0]),
    )
    gen = np.random.default_rng(0)
    result = observe_calls(calls, 0.0, 0.0, 1.5, sensor, env, acoustics, gen)
    assert result.p_detect[0] == pytest.approx(0.0)
    assert not result.detected[0]


def test_observe_calls_closer_louder_more_likely_detected() -> None:
    env = _small_env()
    acoustics = _acoustics_cfg()
    sensor = _sensor_cfg()
    calls = _make_calls(
        2,
        x_m=np.array([1.0, 39.0]),
        y_m=np.array([0.0, 0.0]),
        z_m=np.array([1.5, 1.5]),
        level_db=np.array([100.0, 40.0]),
        center_frequency_hz=np.array([2000.0, 2000.0]),
    )
    gen = np.random.default_rng(0)
    result = observe_calls(calls, 0.0, 0.0, 1.5, sensor, env, acoustics, gen)
    assert result.received_level_db[0] > result.received_level_db[1]
    assert result.snr_db[0] > result.snr_db[1]
    assert result.p_detect[0] > result.p_detect[1]


def test_observe_calls_deterministic_for_fixed_seed() -> None:
    env = _small_env()
    acoustics = _acoustics_cfg(stochastic_sd_db=1.0)
    sensor = _sensor_cfg()
    calls = _make_calls(
        3,
        x_m=np.array([5.0, 15.0, 25.0]),
        y_m=np.array([5.0, 15.0, 25.0]),
        z_m=np.array([1.0, 1.0, 1.0]),
        level_db=np.full(3, 90.0),
        center_frequency_hz=np.full(3, 2000.0),
    )
    result_a = observe_calls(calls, 0.0, 0.0, 1.5, sensor, env, acoustics, np.random.default_rng(7))
    result_b = observe_calls(calls, 0.0, 0.0, 1.5, sensor, env, acoustics, np.random.default_rng(7))
    assert np.array_equal(result_a.received_level_db, result_b.received_level_db)
    assert np.array_equal(result_a.detected, result_b.detected)

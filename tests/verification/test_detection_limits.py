"""Verification tests: probabilistic-detection limiting-case invariants.

Targets CLAUDE.md's "Verification tests" requirement ("detection probability
increases with SNR") plus the "louder/closer calls are more detectable" and
"out-of-passband calls are never detected" invariants implemented by
`forest_acoustics.acoustics.detection`.

Import order note: this module imports `forest_acoustics.acoustics` (which
imports `forest_acoustics.simulation.records` at module scope) before
anything else touches `forest_acoustics.inference`, avoiding the
`forest_acoustics.inference` <-> `forest_acoustics.simulation.engine`
import-order fragility documented in `tests/verification/test_occupancy_recovery.py`
(not otherwise relevant to this file, which never imports `.inference`).
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.acoustics import detection_probability, observe_calls
from forest_acoustics.config import AcousticsCfg, SensorCfg, load_config
from forest_acoustics.environment import Environment, build_environment
from forest_acoustics.simulation.records import CallSet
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
        x_m=np.asarray(x_m, dtype=np.float64),
        y_m=np.asarray(y_m, dtype=np.float64),
        z_m=np.asarray(z_m, dtype=np.float64),
        level_db=np.asarray(level_db, dtype=np.float64),
        center_frequency_hz=np.asarray(center_frequency_hz, dtype=np.float64),
        bandwidth_hz=np.full(n, 500.0),
        duration_s=np.full(n, 0.3),
        species_ids=SPECIES_IDS,
    )


# ---------------------------------------------------------------------------
# detection_probability: strictly increasing in SNR, bounded to (0, 1), and
# limiting behavior as SNR -> +/- infinity.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("beta0,beta1", [(-5.0, 0.5), (0.0, 1.0), (-10.0, 2.0), (2.0, 0.1)])
def test_detection_probability_strictly_increasing_in_snr(beta0: float, beta1: float) -> None:
    # Use an SNR range chosen so the logit argument (beta0 + beta1 * snr) stays
    # well inside the range where a float64 sigmoid does NOT saturate to exactly
    # 0.0 or 1.0 (|arg| <~ 34), so strict monotonicity and open-interval bounds
    # are numerically observable. The saturation limits themselves are checked
    # separately below.
    snr = np.linspace(-12.0, 12.0, 41)
    p = detection_probability(snr, beta0=beta0, beta1=beta1)
    assert np.all(np.diff(p) > 0.0)
    assert np.all((p > 0.0) & (p < 1.0))


def test_detection_probability_approaches_zero_as_snr_to_minus_infinity() -> None:
    p = float(detection_probability(-1.0e6, beta0=-5.0, beta1=0.5))
    assert p == pytest.approx(0.0, abs=1e-12)
    # Bounded below by 0 (float64 saturates to exactly 0.0 at this extreme).
    assert p >= 0.0


def test_detection_probability_approaches_one_as_snr_to_plus_infinity() -> None:
    p = float(detection_probability(1.0e6, beta0=-5.0, beta1=0.5))
    assert p == pytest.approx(1.0, abs=1e-12)
    # Bounded above by 1 (float64 saturates to exactly 1.0 at this extreme).
    assert p <= 1.0


# ---------------------------------------------------------------------------
# observe_calls: closer + louder calls are more detectable; out-of-passband
# calls are never detected.
# ---------------------------------------------------------------------------


def test_closer_louder_call_has_higher_detection_probability_and_rate() -> None:
    env = _small_env()
    acoustics = _acoustics_cfg()
    sensor = _sensor_cfg()
    n = 200

    near_loud = _make_calls(
        n,
        x_m=np.full(n, 2.0),
        y_m=np.zeros(n),
        z_m=np.full(n, 1.5),
        level_db=np.full(n, 100.0),
        center_frequency_hz=np.full(n, 2000.0),
    )
    far_quiet = _make_calls(
        n,
        x_m=np.full(n, 38.0),
        y_m=np.zeros(n),
        z_m=np.full(n, 1.5),
        level_db=np.full(n, 45.0),
        center_frequency_hz=np.full(n, 2000.0),
    )

    result_near = observe_calls(
        near_loud, 0.0, 0.0, 1.5, sensor, env, acoustics, np.random.default_rng(1)
    )
    result_far = observe_calls(
        far_quiet, 0.0, 0.0, 1.5, sensor, env, acoustics, np.random.default_rng(1)
    )

    # Deterministic per-call comparison (received level, SNR, and detection
    # probability all follow the same "closer+louder is better" ordering).
    assert np.all(result_near.received_level_db > result_far.received_level_db)
    assert np.all(result_near.snr_db > result_far.snr_db)
    assert np.all(result_near.p_detect > result_far.p_detect)
    # Empirical (sampled) detection rate over many repeated identical calls,
    # exercising the stochastic `sample_detection` draw as well as `p_detect`.
    assert result_near.detected.mean() > result_far.detected.mean()


def test_out_of_passband_call_is_never_detected() -> None:
    env = _small_env()
    acoustics = _acoustics_cfg()
    sensor = _sensor_cfg(passband_low_hz=1000.0, passband_high_hz=5000.0)
    n = 100

    calls = _make_calls(
        n,
        x_m=np.full(n, 2.0),
        y_m=np.zeros(n),
        z_m=np.full(n, 1.5),
        level_db=np.full(n, 120.0),  # extremely loud: would otherwise surely detect
        center_frequency_hz=np.full(n, 500.0),  # below passband_low_hz
    )
    result = observe_calls(calls, 0.0, 0.0, 1.5, sensor, env, acoustics, np.random.default_rng(2))
    assert np.all(result.p_detect == 0.0)
    assert not np.any(result.detected)

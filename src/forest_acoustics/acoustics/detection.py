"""SNR, probabilistic detection, and the top-level `observe_calls` entry point.

`observe_calls` is the single function the Milestone-2 static-station
pipeline (and, later, the discrete-event engine) calls to turn a
:class:`~forest_acoustics.simulation.records.CallSet` plus one recording
station/sensor into a
:class:`~forest_acoustics.simulation.records.DetectionResult`. It wires
together :mod:`.propagation` (received level),
:mod:`forest_acoustics.sensors.microphone` (passband gating, noise
combination, array gain), and the logistic detection-probability model
below.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from forest_acoustics.simulation.records import CallSet, DetectionResult, ReceiverIntervals

from .propagation import distance_3d_m, received_level_db

if TYPE_CHECKING:
    from forest_acoustics.config.models import AcousticsCfg, SensorCfg
    from forest_acoustics.environment import Environment

__all__ = [
    "detection_probability",
    "observe_calls",
    "observe_pairs",
    "sample_detection",
    "snr_db",
]


def snr_db(received_level_db: ArrayLike, noise_level_db: ArrayLike) -> NDArray[np.float64]:
    """Signal-to-noise ratio, in dB: ``received_level_db - noise_level_db``."""
    received = np.asarray(received_level_db, dtype=np.float64)
    noise = np.asarray(noise_level_db, dtype=np.float64)
    return received - noise


def _stable_sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Numerically stable logistic sigmoid, avoiding overflow in `exp`."""
    positive = z >= 0.0
    out = np.empty_like(z)
    z_pos = z[positive]
    out[positive] = 1.0 / (1.0 + np.exp(-z_pos))
    z_neg = z[~positive]
    exp_z_neg = np.exp(z_neg)
    out[~positive] = exp_z_neg / (1.0 + exp_z_neg)
    return out


def detection_probability(snr_db: ArrayLike, beta0: float, beta1: float) -> NDArray[np.float64]:
    """Probability of acoustic detection given SNR, via a logistic model.

    ``sigmoid(beta0 + beta1 * snr_db)``. Values lie strictly in ``(0, 1)``.
    Monotonically increasing in ``snr_db`` when ``beta1 > 0`` (the
    Milestone-2 verification target for "detection probability increases
    with SNR").
    """
    snr = np.atleast_1d(np.asarray(snr_db, dtype=np.float64))
    z = beta0 + beta1 * snr
    p = _stable_sigmoid(z)
    result = np.asarray(p, dtype=np.float64)
    if np.ndim(snr_db) == 0:
        return result.reshape(())
    return result.reshape(np.shape(snr_db))


def sample_detection(p_detect: ArrayLike, gen: np.random.Generator) -> NDArray[np.bool_]:
    """Bernoulli-realize detection outcomes from per-call probabilities.

    ``draws ~ Uniform(0, 1)``, ``detected = draws < p_detect``, elementwise.
    Reproducible for a fixed `gen` state.
    """
    p = np.asarray(p_detect, dtype=np.float64)
    draws = gen.random(p.shape)
    return np.asarray(draws < p, dtype=bool)


def _path_canopy_cover(
    env: Environment,
    acoustics: AcousticsCfg,
    call_x: np.ndarray,
    call_y: np.ndarray,
    rx_x: np.ndarray,
    rx_y: np.ndarray,
    r_m: np.ndarray,
) -> np.ndarray:
    """Reduce vegetation along each path to the single cover the loss term uses.

    Dispatches on ``acoustics.vegetation_path_model``. The two formulations
    agree exactly on a homogeneous landscape and diverge as cover becomes
    spatially structured -- which is what makes swapping them a genuine
    structural robustness check rather than a coefficient perturbation.
    """
    from forest_acoustics.acoustics.attenuation import (
        path_mean_canopy_cover,
        path_sample_count,
    )

    if acoustics.vegetation_path_model == "path_integrated_vegetation":
        n_samples = path_sample_count(
            float(np.max(r_m)) if r_m.size else 0.0,
            acoustics.path_sample_spacing_m,
            acoustics.path_max_samples,
        )
        return path_mean_canopy_cover(
            env.canopy_cover_at, call_x, call_y, rx_x, rx_y, n_samples=n_samples
        )

    return np.asarray(
        env.canopy_cover_at((call_x + rx_x) / 2.0, (call_y + rx_y) / 2.0), dtype=np.float64
    )


def observe_pairs(
    calls: CallSet,
    call_index: np.ndarray,
    intervals: ReceiverIntervals,
    interval_index: np.ndarray,
    env: Environment,
    acoustics: AcousticsCfg,
    *,
    propagation_normal: np.ndarray,
    detection_uniform: np.ndarray,
) -> DetectionResult:
    """Observe a batch of (call, receiver-interval) pairs.

    The multi-receiver counterpart to :func:`observe_calls`, and the reason the
    corrected model can let one call be heard by several receivers at once. The
    physics is identical -- spreading, atmospheric and vegetation loss, ambient
    plus self plus platform noise, array and payload gain, logistic detection --
    but every quantity is gathered per pair instead of being fixed for a whole
    single-receiver batch.

    Randomness is *supplied*, not drawn: ``propagation_normal`` and
    ``detection_uniform`` come from
    :class:`~forest_acoustics.simulation.pair_rng.PairRandom` and are pure
    functions of the pair identity. That is what makes this function invariant
    to batch composition, iteration order and chunking, and therefore what lets
    the optimized matcher be checked against the reference matcher by exact
    equality (corrective plan Gate 2).

    Differences from :func:`observe_calls`, both deliberate:

    - **Ambient noise is evaluated at the call's own emission time**, not once
      per recording window. Ambient level is diel-varying, so this is the more
      faithful quantity; the legacy single-``t_s`` form was an artifact of
      evaluating a whole window at once.
    - **Vegetation attenuation is sampled at the pair's own path midpoint**,
      which now genuinely varies within one receiver's batch.

    Args:
        calls: the full call set.
        call_index: index into ``calls`` for each pair, shape ``(P,)``.
        intervals: the receiver intervals.
        interval_index: index into ``intervals`` for each pair, shape ``(P,)``.
        env: the scenario environment.
        acoustics: propagation and detection parameters.
        propagation_normal: standard-normal deviate per pair, shape ``(P,)``.
        detection_uniform: uniform ``[0, 1)`` deviate per pair, shape ``(P,)``.

    Returns:
        A :class:`~forest_acoustics.simulation.records.DetectionResult` aligned
        1:1 with the pair arrays.
    """
    from forest_acoustics.acoustics.masking import combine_levels_db
    from forest_acoustics.sensors.microphone import array_gain_db

    call_index = np.asarray(call_index, dtype=np.int64)
    interval_index = np.asarray(interval_index, dtype=np.int64)
    n_pairs = call_index.size

    if n_pairs == 0:
        empty_f = np.empty(0, dtype=np.float64)
        return DetectionResult(
            received_level_db=empty_f,
            noise_db=empty_f.copy(),
            snr_db=empty_f.copy(),
            p_detect=empty_f.copy(),
            detected=np.empty(0, dtype=bool),
        )

    # Per-interval sensor scalars, computed once over the (small) sensor list
    # and then gathered, rather than per pair.
    sensor_self_noise = np.array([s.self_noise_db for s in intervals.sensors], dtype=np.float64)
    sensor_low_hz = np.array([s.passband_low_hz for s in intervals.sensors], dtype=np.float64)
    sensor_high_hz = np.array([s.passband_high_hz for s in intervals.sensors], dtype=np.float64)
    sensor_array_gain = np.array(
        [array_gain_db(s) for s in intervals.sensors], dtype=np.float64
    )

    sensor_slot = intervals.sensor_index[interval_index]
    rx_x = intervals.x_m[interval_index]
    rx_y = intervals.y_m[interval_index]
    rx_z = intervals.z_m[interval_index]

    call_x = calls.x_m[call_index]
    call_y = calls.y_m[call_index]
    call_z = calls.z_m[call_index]
    call_t = calls.t_s[call_index]
    call_freq = calls.center_frequency_hz[call_index]

    r_m = distance_3d_m(call_x, call_y, call_z, rx_x, rx_y, rx_z)
    canopy_cover = _path_canopy_cover(env, acoustics, call_x, call_y, rx_x, rx_y, r_m)

    received = received_level_db(
        calls.level_db[call_index],
        r_m,
        spreading_exponent_db=acoustics.spreading_exponent_db,
        air_coef_db_per_m=acoustics.air_absorption_db_per_m,
        veg_coef_db_per_m=acoustics.veg_attenuation_db_per_m,
        canopy_cover=canopy_cover,
        gen=None,
        stochastic_sd_db=0.0,
    )
    if acoustics.stochastic_sd_db > 0.0:
        received = received + acoustics.stochastic_sd_db * np.asarray(
            propagation_normal, dtype=np.float64
        )

    ambient = env.ambient_noise_db(call_freq, rx_x, rx_y, call_t)
    noise = combine_levels_db(
        combine_levels_db(ambient, sensor_self_noise[sensor_slot]),
        intervals.platform_noise_db[interval_index],
    )

    gain_db = sensor_array_gain[sensor_slot] + intervals.sensor_gain_db[interval_index]
    snr = snr_db(received + gain_db, noise)

    p_detect = detection_probability(snr, acoustics.detection_beta0, acoustics.detection_beta1)
    passband_ok = (call_freq >= sensor_low_hz[sensor_slot]) & (
        call_freq <= sensor_high_hz[sensor_slot]
    )
    p_detect = np.where(passband_ok, p_detect, 0.0)

    detected = np.asarray(np.asarray(detection_uniform, dtype=np.float64) < p_detect, dtype=bool)

    return DetectionResult(
        received_level_db=np.asarray(received, dtype=np.float64),
        noise_db=np.asarray(noise, dtype=np.float64),
        snr_db=np.asarray(snr, dtype=np.float64),
        p_detect=np.asarray(p_detect, dtype=np.float64),
        detected=detected,
    )


def observe_calls(
    calls: CallSet,
    station_x_m: float,
    station_y_m: float,
    station_z_m: float,
    sensor: SensorCfg,
    env: Environment,
    acoustics: AcousticsCfg,
    gen: np.random.Generator,
    t_s: float = 0.0,
    platform_noise_db: float = float("-inf"),
    sensor_gain_db: float = 0.0,
) -> DetectionResult:
    """Observe every call in `calls` from one recording station.

    For each call: computes the 3-D source-to-station distance; samples
    vegetation/canopy cover at the path midpoint (an explicit MVP
    simplification, see
    :func:`forest_acoustics.acoustics.attenuation.vegetation_loss_db`);
    computes the received level (spreading + atmospheric + vegetation loss,
    plus stochastic propagation variation drawn from `gen`); computes the
    ambient noise at the station (deterministic mean -- see "Assumptions"
    below); power-combines it with the sensor's self-noise and the optional
    mode-dependent ``platform_noise_db`` (e.g. UAV hover/transit self-noise;
    ``-inf`` by default, i.e. silent, as for a deployed static station);
    computes SNR
    (with array gain applied to the received signal, per
    :func:`forest_acoustics.sensors.microphone.array_gain_db`); computes a
    logistic detection probability; forces ``p_detect = 0`` for calls whose
    center frequency falls outside the sensor's passband; and finally
    samples a Bernoulli detection outcome from `gen`.

    Vectorized over all calls in `calls`; returns a
    :class:`~forest_acoustics.simulation.records.DetectionResult` aligned
    1:1 with `calls`.

    Assumptions
    -----------
    - **Ambient-noise stochasticity**: this function queries
      ``env.ambient_noise_db(..., rng=None)``, i.e. the deterministic
      (mean-only, diel-varying) ambient level, not a per-call stochastic
      draw. Propagation-level stochastic variability is still applied (via
      `gen`, see `acoustics.stochastic_sd_db`). This keeps the two
      stochastic contributions clearly separated: the caller of
      `observe_calls` (or a future engine occasion loop) that wants
      stochastic ambient noise as well can call
      `env.ambient_noise_db(..., rng=gen)` directly and pass the result to
      a lower-level sensor pipeline instead.
    - **Path-midpoint canopy cover**: see
      :func:`forest_acoustics.acoustics.attenuation.vegetation_loss_db`.

    Note: the `forest_acoustics.sensors.microphone` helpers are imported
    here, inside the function body, rather than at module level. `sensors`
    and `acoustics` have a legitimate two-way relationship at the
    module-graph level (`acoustics.detection` needs sensor semantics;
    `sensors.microphone` needs `acoustics.masking`'s decibel-power-combine
    utility), so importing eagerly at module scope on either side risks a
    partial-initialization `ImportError` depending on which package a
    caller happens to import first. Deferring this one import avoids that
    without introducing a new module or duplicating `combine_levels_db`.
    """
    from forest_acoustics.acoustics.masking import combine_levels_db
    from forest_acoustics.sensors.microphone import (
        array_gain_db,
        effective_noise_db,
        in_passband,
    )

    n = len(calls)
    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        return DetectionResult(
            received_level_db=empty_f,
            noise_db=empty_f.copy(),
            snr_db=empty_f.copy(),
            p_detect=empty_f.copy(),
            detected=np.empty(0, dtype=bool),
        )

    r_m = distance_3d_m(calls.x_m, calls.y_m, calls.z_m, station_x_m, station_y_m, station_z_m)

    mid_x_m = (calls.x_m + station_x_m) / 2.0
    mid_y_m = (calls.y_m + station_y_m) / 2.0
    canopy_cover = env.canopy_cover_at(mid_x_m, mid_y_m)

    received = received_level_db(
        calls.level_db,
        r_m,
        spreading_exponent_db=acoustics.spreading_exponent_db,
        air_coef_db_per_m=acoustics.air_absorption_db_per_m,
        veg_coef_db_per_m=acoustics.veg_attenuation_db_per_m,
        canopy_cover=canopy_cover,
        gen=gen,
        stochastic_sd_db=acoustics.stochastic_sd_db,
    )

    station_x_arr = np.full(n, station_x_m, dtype=np.float64)
    station_y_arr = np.full(n, station_y_m, dtype=np.float64)
    t_s_arr = np.full(n, t_s, dtype=np.float64)
    ambient = env.ambient_noise_db(calls.center_frequency_hz, station_x_arr, station_y_arr, t_s_arr)
    # Power-combine ambient + sensor self-noise, then add platform self-noise
    # (mode-dependent, e.g. UAV rotor/hover noise). ``platform_noise_db`` defaults
    # to -inf (silent), which ``combine_levels_db`` treats as zero power -- so the
    # static-station path and all Milestone-2 behavior are unchanged.
    noise = combine_levels_db(effective_noise_db(sensor, ambient), platform_noise_db)

    # Array gain (only when the sensor is a multi-mic array) plus an optional
    # continuous ``sensor_gain_db`` SNR bonus (e.g. a UGV's heavier/better
    # payload, math-model §12.4 eq 97). Both default to 0 dB, leaving the
    # static and UAV paths unchanged.
    gain_db = array_gain_db(sensor) + sensor_gain_db
    snr = snr_db(received + gain_db, noise)

    p_detect = detection_probability(snr, acoustics.detection_beta0, acoustics.detection_beta1)

    passband_ok = in_passband(calls.center_frequency_hz, sensor)
    p_detect = np.where(passband_ok, p_detect, 0.0)

    detected = sample_detection(p_detect, gen)

    return DetectionResult(
        received_level_db=np.asarray(received, dtype=np.float64),
        noise_db=np.asarray(noise, dtype=np.float64),
        snr_db=np.asarray(snr, dtype=np.float64),
        p_detect=np.asarray(p_detect, dtype=np.float64),
        detected=detected,
    )

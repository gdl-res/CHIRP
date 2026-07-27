"""Microphone/sensor response: passband gating, noise combination, array gain.

Consumes :class:`forest_acoustics.config.models.SensorCfg`. All acoustic-level
combination goes through
:func:`forest_acoustics.acoustics.masking.combine_levels_db` (power-sum, per
the CLAUDE.md rule against adding decibels arithmetically).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from forest_acoustics.acoustics.masking import combine_levels_db
from forest_acoustics.config.models import SensorCfg

__all__ = ["array_gain_db", "effective_noise_db", "in_passband"]


def in_passband(center_frequency_hz: ArrayLike, sensor: SensorCfg) -> NDArray[np.bool_]:
    """Whether ``center_frequency_hz`` falls within ``sensor``'s passband.

    Inclusive of both edges: ``passband_low_hz <= f <= passband_high_hz``.
    """
    freq = np.asarray(center_frequency_hz, dtype=np.float64)
    return (freq >= sensor.passband_low_hz) & (freq <= sensor.passband_high_hz)


def effective_noise_db(sensor: SensorCfg, ambient_db: ArrayLike) -> NDArray[np.float64]:
    """Total noise level at the sensor: ambient noise power-combined with self-noise.

    ``combine_levels_db(ambient_db, sensor.self_noise_db)``. Always
    ``>= max(ambient_db, sensor.self_noise_db)`` element-wise, since summing
    non-negative powers cannot decrease the total.
    """
    return combine_levels_db(ambient_db, sensor.self_noise_db)


def array_gain_db(sensor: SensorCfg) -> float:
    """Idealized microphone-array gain, in dB.

    Returns ``sensor.array_gain_db`` when ``sensor.array_size > 1``, else
    ``0.0``. This disables array gain by construction whenever
    ``array_size == 1`` (a single microphone), which is what
    "equal-sensor"/ablation experiments should use to remove array
    advantage as a confound (CLAUDE.md: "Array behavior must be disabled
    explicitly for equal-sensor ablation experiments").
    """
    if sensor.array_size > 1:
        return sensor.array_gain_db
    return 0.0

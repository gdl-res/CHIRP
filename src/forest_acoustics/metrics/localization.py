"""Source-localization error metric (first-order).

A detection does not just say *whether* a species is present -- it also
constrains *where* the caller is. A single omnidirectional microphone can only
place the source "somewhere near this recorder", so its localization error is
the true source-to-recorder horizontal distance. A multi-microphone array
triangulates the bearing, shrinking that error roughly in proportion to the
element count (a documented first-order proxy for array aperture/SNR gain, not a
full beamforming model). This is a capability a mobile platform can carry (a UGV
mast array) but which is impractical to deploy at every static site -- so it is
one of the regimes where mobile platforms are genuinely superior, on a task
(localization) distinct from occupancy/richness.
"""

from __future__ import annotations

import numpy as np

__all__ = ["localization_error_sum_count"]


def localization_error_sum_count(
    call_x_m: np.ndarray,
    call_y_m: np.ndarray,
    detected: np.ndarray,
    sensor_x_m: float,
    sensor_y_m: float,
    array_size: int,
) -> tuple[float, int]:
    """Sum and count of per-detected-call localization errors (metres).

    For every detected call, the error is the true source-to-recorder
    horizontal distance divided by ``max(1, array_size)`` (the array
    triangulation factor). Returns ``(sum_error_m, count)`` so a caller can
    accumulate across many (occasion/waypoint, site) observations and form a
    mean; an empty/no-detection input contributes ``(0.0, 0)``.
    """
    detected = np.asarray(detected, dtype=bool)
    if detected.size == 0 or not np.any(detected):
        return 0.0, 0
    dx = np.asarray(call_x_m, dtype=float)[detected] - sensor_x_m
    dy = np.asarray(call_y_m, dtype=float)[detected] - sensor_y_m
    dist_m = np.hypot(dx, dy)
    factor = float(max(1, int(array_size)))
    err = dist_m / factor
    return float(err.sum()), int(err.size)

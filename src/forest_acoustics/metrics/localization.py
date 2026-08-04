"""Localization *capability proxy* -- deliberately not a measured accuracy.

What this is
------------
For every detected call the quantity computed is

.. math::

    e_{\\mathrm{proxy}} = \\frac{d_{\\mathrm{source,receiver}}}{M},

where :math:`M` is the microphone count. A single omnidirectional microphone can
only place a source "somewhere near this recorder", so its proxy is the true
source-to-receiver horizontal distance; an array is credited with shrinking that
in proportion to its element count.

What this is not
----------------
The array advantage is **built into the definition** rather than derived from
any physics: there is no geometry, no aperture, no synchronized timing, no
SNR-dependent TDOA uncertainty, and no triangulation covariance. Dividing by
:math:`M` is an assumption, not a result. A study that ranked platforms on this
number would be reporting its own premise back to itself, which is why
corrective plan section 12.2 excludes it from headline platform-selection claims
and best-platform counts. It is retained only as an explicitly-labelled proxy
for "this payload can do a job the other cannot", pending the physical model
sketched in section 12.3.

The name says so: ``localization_capability_proxy_m``, never
``localization_error_m``.
"""

from __future__ import annotations

import warnings

import numpy as np

__all__ = [
    "localization_capability_proxy_sum_count",
    "localization_error_sum_count",
]


def localization_capability_proxy_sum_count(
    call_x_m: np.ndarray,
    call_y_m: np.ndarray,
    detected: np.ndarray,
    sensor_x_m: float,
    sensor_y_m: float,
    array_size: int,
) -> tuple[float, int]:
    """Sum and count of the per-detected-call capability proxy (metres).

    Returns ``(sum_proxy_m, count)`` so a caller can accumulate across many
    (occasion/waypoint, site) observations and form a mean; an empty or
    no-detection input contributes ``(0.0, 0)``.

    See the module docstring for why this is a proxy and not an error.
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


def localization_error_sum_count(
    call_x_m: np.ndarray,
    call_y_m: np.ndarray,
    detected: np.ndarray,
    sensor_x_m: float,
    sensor_y_m: float,
    array_size: int,
) -> tuple[float, int]:
    """Deprecated alias for :func:`localization_capability_proxy_sum_count`.

    Retained so the frozen legacy pipelines keep their exact column name; the
    misleading "error" wording is corrected only in the v2 schema, because
    renaming a legacy column would silently change the meaning of the recorded
    ``results/program`` tables.
    """
    warnings.warn(
        "localization_error_sum_count is deprecated: the quantity is a capability "
        "proxy, not a measured error. Use localization_capability_proxy_sum_count.",
        DeprecationWarning,
        stacklevel=2,
    )
    return localization_capability_proxy_sum_count(
        call_x_m, call_y_m, detected, sensor_x_m, sensor_y_m, array_size
    )

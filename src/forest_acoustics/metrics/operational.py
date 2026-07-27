"""Operational (survey-effort and coverage) metrics.

All functions are pure and take their inputs as explicit scalar/array
arguments rather than a platform or engine object, so they can be reused
across the static, UAV, and UGV platform models.
"""

from __future__ import annotations

import numpy as np


def temporal_coverage(total_recording_time_s: float, survey_duration_s: float) -> float:
    """Fraction of the survey's calendar duration spent actively recording (eq. 136).

    Clipped to ``[0, 1]``. Returns ``0.0`` if ``survey_duration_s <= 0``.
    """
    if survey_duration_s <= 0:
        return 0.0
    return float(np.clip(total_recording_time_s / survey_duration_s, 0.0, 1.0))


def area_coverage(n_sites: int, detection_radius_m: float, area_m2: float) -> float:
    """Fraction of the survey area within ``detection_radius_m`` of a site.

    MVP approximation: treats each site's detection footprint as an
    independent, non-overlapping disc of area ``pi * r**2`` (i.e. this is a
    footprint-area proxy, not a true geometric union of possibly-overlapping
    discs). ``min(1.0, n_sites * pi * r**2 / area_m2)``.

    Returns ``0.0`` if ``area_m2 <= 0``.
    """
    if area_m2 <= 0:
        return 0.0
    footprint = n_sites * np.pi * detection_radius_m**2
    return float(min(1.0, footprint / area_m2))


def sensor_hours(n_sites: int, total_recording_time_s: float) -> float:
    """Total sensor-hours: number of sites times per-site recording duration.

    Parameters
    ----------
    n_sites:
        Number of recording sites/sensors.
    total_recording_time_s:
        Recording duration per site, in seconds (assumed equal across
        sites).
    """
    return float(n_sites) * total_recording_time_s / 3600.0


def sampling_evenness(visit_counts: np.ndarray) -> float:
    """Normalized Shannon evenness of per-site visit/sample counts (eq. 138).

    ``H / log(J)`` where ``H = -sum(p_i * log(p_i))`` and ``p_i`` is the
    normalized visit-count distribution over ``J`` sites. Equals ``1.0``
    when all sites have equal counts (e.g. a static network with identical
    per-site recording effort).

    Returns ``1.0`` for ``J <= 1`` (evenness is not meaningfully defined
    with fewer than two sites) and ``0.0`` if all counts are zero.
    """
    counts = np.asarray(visit_counts, dtype=float)
    j_sites = counts.shape[0]
    if j_sites <= 1:
        return 1.0
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts / total
    nonzero = p > 0
    shannon_h = float(-np.sum(p[nonzero] * np.log(p[nonzero])))
    return shannon_h / np.log(j_sites)


def detections_per_recorded_hour(n_detections: float, sensor_hours_value: float) -> float:
    """Detection rate per sensor-hour of recording.

    Returns ``0.0`` if ``sensor_hours_value <= 0``.
    """
    if sensor_hours_value <= 0:
        return 0.0
    return float(n_detections) / sensor_hours_value


def compute_operational_metrics(
    total_recording_time_s: float,
    survey_duration_s: float,
    n_sites: int,
    detection_radius_m: float,
    area_m2: float,
    visit_counts: np.ndarray,
    n_detections: float,
) -> dict[str, float]:
    """Convenience aggregator computing all operational metrics at once.

    Parameters
    ----------
    total_recording_time_s:
        Recording duration per site, in seconds.
    survey_duration_s:
        Total calendar duration of the survey, in seconds.
    n_sites:
        Number of recording sites/sensors.
    detection_radius_m:
        Nominal per-site detection radius, in meters.
    area_m2:
        Total survey area, in square meters.
    visit_counts:
        Per-site visit/sample counts, shape ``(J,)``.
    n_detections:
        Total number of detections recorded.

    Returns
    -------
    dict[str, float]
    """
    s_hours = sensor_hours(n_sites, total_recording_time_s)
    return {
        "temporal_coverage": temporal_coverage(total_recording_time_s, survey_duration_s),
        "area_coverage": area_coverage(n_sites, detection_radius_m, area_m2),
        "sensor_hours": s_hours,
        "sampling_evenness": sampling_evenness(visit_counts),
        "detections_per_recorded_hour": detections_per_recorded_hour(n_detections, s_hours),
    }


__all__ = [
    "area_coverage",
    "compute_operational_metrics",
    "detections_per_recorded_hour",
    "sampling_evenness",
    "sensor_hours",
    "temporal_coverage",
]

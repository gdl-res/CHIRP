"""Energy and data-storage accounting for the static-station platform.

Combines linearly in the units each quantity is naturally expressed in
(watts x seconds -> watt-hours; megabytes -> gigabytes) rather than in
decibels, so ordinary arithmetic (not power-summation) is correct here; see
:mod:`forest_acoustics.sensors.platform_noise` for the decibel-domain
power-combination rules that apply to *acoustic* levels instead.

``match_budget_n_stations`` is a deliberately narrow Milestone-2 helper: it
supports deriving a budget-matched station count from a reference
sensor-hours (or wall-clock-time) budget. Richer cost-based budget matching
(equal acquisition cost, equal operating cost, equal labor -- see
``CLAUDE.md``'s "Budget matching" section) is out of scope here and belongs
to the Milestone-5+ experiment layer, which has access to per-platform cost
configuration this module does not.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .payload import flight_power_w
from .static import build_schedule

if TYPE_CHECKING:
    from forest_acoustics.config.models import StaticStationCfg, UAVCfg, UGVCfg

__all__ = [
    "data_volume_gb",
    "match_budget_n_stations",
    "recording_energy_wh",
    "recording_mode_power_w",
    "transit_energy_wh",
    "ugv_drive_power_w",
    "within_energy_budget",
    "within_storage_budget",
]

#: Decimal (not binary) MB-per-GB convention, matching typical storage-device
#: marketing and `StaticStationCfg.storage_gb`/`data_rate_mb_s` naming. A
#: documented MVP assumption; switch to 1024 uniformly if the project adopts
#: binary (GiB) storage units instead.
_MB_PER_GB = 1000.0

#: Seconds per hour, used to convert recording time to watt-hours.
_S_PER_HOUR = 3600.0


def recording_energy_wh(record_power_w: float | None, total_recording_time_s: float) -> float:
    """Energy consumed while recording, in watt-hours.

    Returns ``0.0`` if ``record_power_w`` is ``None`` (no power draw
    configured for this station, e.g. an idealized zero-power baseline).
    """
    if record_power_w is None:
        return 0.0
    return record_power_w * total_recording_time_s / _S_PER_HOUR


def data_volume_gb(data_rate_mb_s: float | None, total_recording_time_s: float) -> float:
    """Data volume produced while recording, in gigabytes.

    Returns ``0.0`` if ``data_rate_mb_s`` is ``None`` (no data-rate
    configured). Uses the decimal MB->GB convention (see ``_MB_PER_GB``).
    """
    if data_rate_mb_s is None:
        return 0.0
    return data_rate_mb_s * total_recording_time_s / _MB_PER_GB


def within_energy_budget(cfg: StaticStationCfg, total_recording_time_s: float) -> bool:
    """Whether recording for ``total_recording_time_s`` fits within ``cfg.battery_wh``.

    ``True`` (unconstrained) if ``cfg.battery_wh`` is ``None``.
    """
    if cfg.battery_wh is None:
        return True
    energy_wh = recording_energy_wh(cfg.record_power_w, total_recording_time_s)
    return energy_wh <= cfg.battery_wh


def within_storage_budget(cfg: StaticStationCfg, total_recording_time_s: float) -> bool:
    """Whether recording for ``total_recording_time_s`` fits within ``cfg.storage_gb``.

    ``True`` (unconstrained) if ``cfg.storage_gb`` is ``None``.
    """
    if cfg.storage_gb is None:
        return True
    volume_gb = data_volume_gb(cfg.data_rate_mb_s, total_recording_time_s)
    return volume_gb <= cfg.storage_gb


def transit_energy_wh(power_w: float, time_s: float) -> float:
    """Energy consumed over ``time_s`` seconds at a constant ``power_w`` draw.

    Ordinary linear arithmetic (watts x seconds -> watt-hours), matching this
    module's existing ``recording_energy_wh`` convention -- not a
    decibel-domain power combination (see the module docstring).
    """
    return power_w * time_s / _S_PER_HOUR


def recording_mode_power_w(cfg: UAVCfg, mode: str) -> float:
    """Electrical power draw, in watts, for one UAV operating mode.

    ``mode`` must be one of ``"hover"``, ``"landed"``, ``"transit"``, or
    ``"idle"``. ``"transit"`` returns
    :func:`~forest_acoustics.platforms.payload.flight_power_w` (the
    payload-dependent in-flight power model, math-model doc §11.3); the
    other three read the corresponding fixed ``UAVCfg`` field directly.
    """
    if mode == "hover":
        return cfg.power_hover_w
    if mode == "landed":
        return cfg.power_landed_w
    if mode == "transit":
        return flight_power_w(cfg)
    if mode == "idle":
        return cfg.power_idle_w
    raise ValueError(f"Unknown UAV mode: {mode!r}; expected hover/landed/transit/idle")


def ugv_drive_power_w(cfg: UGVCfg, speed_ms: float) -> float:
    """UGV driving electrical power draw, in watts (math-model doc §12.3, eq. 96/99).

    ``P_drive(m, v) = power_drive_base_w
                      + power_drive_payload_w_per_kg * payload_mass_kg
                      + power_drive_speed_w_per_m2s2 * speed_ms**2``

    ``speed_ms`` is taken as an explicit argument (rather than always reading
    ``cfg.max_speed_ms``) so callers can evaluate driving power at the
    payload-reduced effective speed
    (:func:`~forest_acoustics.platforms.payload.ugv_effective_speed_ms`) that
    a mission actually uses, or at any other speed for ablation/sensitivity
    analysis. ``power_drive_base_w`` is validated ``> 0`` and the payload/
    speed coefficients and ``payload_mass_kg`` are validated ``>= 0`` by
    :class:`~forest_acoustics.config.models.UGVCfg`, so the result is always
    ``> 0`` for any real ``speed_ms``.
    """
    return (
        cfg.power_drive_base_w
        + cfg.power_drive_payload_w_per_kg * cfg.payload_mass_kg
        + cfg.power_drive_speed_w_per_m2s2 * speed_ms**2
    )


def match_budget_n_stations(
    cfg: StaticStationCfg,
    budget_type: str,
    reference_sensor_hours: float | None = None,
    reference_cost: float | None = None,  # noqa: ARG001 -- reserved for richer cost matching, see module docstring
) -> int:
    """Number of stations under a matched resource budget (MVP helper).

    For ``budget_type in {"equal_sensor_hours", "equal_time"}`` with a
    ``reference_sensor_hours`` budget supplied, returns
    ``floor(reference_sensor_hours / per_station_sensor_hours)``, where
    ``per_station_sensor_hours`` is derived from ``cfg``'s own recording
    schedule (:func:`~forest_acoustics.platforms.static.build_schedule`) --
    i.e. how many sensor-hours *one* station of this configuration
    contributes over its occasions.

    For any other ``budget_type`` (or when ``reference_sensor_hours`` is not
    supplied), returns ``cfg.n_stations`` unchanged: richer cost-based
    matching (equal acquisition/operating cost, equal labor, ...) requires
    per-platform cost configuration that lives in the experiment layer, not
    here (see module docstring).

    Always returns at least 1.
    """
    if budget_type in {"equal_sensor_hours", "equal_time"} and reference_sensor_hours is not None:
        # `build_schedule` only needs *a* survey duration to space occasions;
        # `total_recording_time_s()` (used below) does not depend on it, so
        # any positive duration works here.
        schedule = build_schedule(
            cfg, survey_duration_s=max(cfg.occasion_length_s, 1.0) * cfg.occasions
        )
        per_station_hours = schedule.total_recording_time_s() / _S_PER_HOUR
        if per_station_hours <= 0.0:
            return max(1, cfg.n_stations)
        n = int(np.floor(reference_sensor_hours / per_station_hours))
        return max(1, n)

    return max(1, cfg.n_stations)

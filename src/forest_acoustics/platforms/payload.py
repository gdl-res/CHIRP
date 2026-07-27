"""UAV payload-dependent in-flight power and endurance (math-model doc §11.3).

Implements the quadratic payload-power model documented on
:class:`forest_acoustics.config.models.UAVCfg` (eq. 85) and the resulting
maximum-endurance relation (eq. 86). Kept separate from :mod:`.energy` so
that the payload -> power -> endurance relationship (a UAV-specific physical
model) is testable independently of the mode-dependent power/energy
bookkeeping that :mod:`.energy` provides for all platforms.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from forest_acoustics.config.models import UAVCfg

__all__ = ["flight_power_w", "max_endurance_s"]

#: Seconds per hour, used to convert a watt-hour battery capacity divided by
#: a watt power draw (which yields hours) into seconds.
_S_PER_HOUR = 3600.0


def flight_power_w(cfg: UAVCfg) -> float:
    """In-flight electrical power draw, in watts (math-model doc §11.3, eq. 85).

    ``P_flight = power_flight_base_w
                 + power_flight_payload_w_per_kg * payload_mass_kg
                 + power_flight_payload_w_per_kg2 * payload_mass_kg**2``

    All three coefficients and ``payload_mass_kg`` are validated
    non-negative (and ``power_flight_base_w`` strictly positive) by
    :class:`~forest_acoustics.config.models.UAVCfg`, so the result is always
    > 0.
    """
    mass_kg = cfg.payload_mass_kg
    return (
        cfg.power_flight_base_w
        + cfg.power_flight_payload_w_per_kg * mass_kg
        + cfg.power_flight_payload_w_per_kg2 * mass_kg**2
    )


def max_endurance_s(cfg: UAVCfg) -> float:
    """Maximum continuous flight duration on a full battery, in seconds (eq. 86).

    ``battery_wh / flight_power_w(cfg)`` is a duration in hours; multiplying
    by 3600 converts it to seconds (the project's internal time unit). No
    reserve is subtracted here -- this is the *physical* endurance limit, not
    the mission-planning budget (:func:`.uav.plan_mission` is the one that
    respects ``reserve_fraction``).
    """
    return cfg.battery_wh / flight_power_w(cfg) * _S_PER_HOUR

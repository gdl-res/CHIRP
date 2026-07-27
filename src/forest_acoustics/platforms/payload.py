"""UAV/UGV payload-dependent power, endurance, speed, and sensor-quality models.

Implements the quadratic UAV payload-power model documented on
:class:`forest_acoustics.config.models.UAVCfg` (eq. 85) and the resulting
maximum-endurance relation (eq. 86), plus the UGV payload -> speed (eq. 98)
and payload -> sensor-quality (eq. 97) tradeoffs documented on
:class:`forest_acoustics.config.models.UGVCfg` (math-model doc §12.4). Kept
separate from :mod:`.energy` so that these payload -> physical-parameter
relationships are testable independently of the mode-dependent power/energy
bookkeeping that :mod:`.energy` provides for all platforms.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from forest_acoustics.config.models import UAVCfg, UGVCfg

__all__ = [
    "flight_power_w",
    "max_endurance_s",
    "ugv_effective_speed_ms",
    "ugv_sensor_quality_db",
]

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


def ugv_effective_speed_ms(cfg: UGVCfg) -> float:
    """Payload-reduced UGV transit speed, in m/s (math-model doc §12.4, eq. 98).

    ``v_max(m) = max_speed_ms * exp(-speed_payload_decay_per_kg * payload_mass_kg)``

    An exponential decay of the unladen top speed ``max_speed_ms`` with
    carried payload mass: heavier payload always strictly lowers the
    effective speed (for ``speed_payload_decay_per_kg > 0`` and
    ``payload_mass_kg > 0``), and reduces to ``max_speed_ms`` unchanged when
    either factor is zero. ``max_speed_ms`` is validated ``> 0`` and
    ``speed_payload_decay_per_kg``/``payload_mass_kg`` are validated ``>= 0``
    by :class:`~forest_acoustics.config.models.UGVCfg`, so the result is
    always ``> 0``.
    """
    return cfg.max_speed_ms * math.exp(-cfg.speed_payload_decay_per_kg * cfg.payload_mass_kg)


def ugv_sensor_quality_db(cfg: UGVCfg) -> float:
    """Payload-dependent UGV sensor-quality bonus, in dB (math-model doc §12.4, eq. 97).

    ``Q_sensor(m) = sensor_quality_gain_per_kg * payload_mass_kg``

    Interpreted as an SNR bonus, in dB, contributed by a heavier/better
    payload (e.g. a larger microphone array or higher-grade electronics) --
    the payload -> sensing tradeoff that a survey/acoustics layer adds to a
    received level or SNR computation, distinct from the fixed per-sensor
    ``SensorCfg.self_noise_db``/``array_gain_db``. This is eq. 97 with the
    baseline term ``Q0`` fixed at ``0`` (no separate `UGVCfg` field for it):
    a zero payload mass, or a zero ``sensor_quality_gain_per_kg`` (the
    equal-sensor ablation), both yield exactly ``0.0`` dB of bonus. Both
    factors are validated ``>= 0`` by
    :class:`~forest_acoustics.config.models.UGVCfg`, so the result is always
    ``>= 0``.
    """
    return cfg.sensor_quality_gain_per_kg * cfg.payload_mass_kg

"""UAV platform: waypoint kinematics, energy-feasible mission planning, self-noise.

Implements the Milestone-3 UAV model (``CLAUDE.md`` "UAV" and math-model doc
§11): three-dimensional waypoint motion, payload-dependent flight power
(:mod:`.payload`), endurance-limited mission planning with a hard
return-to-base energy reserve, hover vs. landed recording, canopy-dependent
landing feasibility, and mode-dependent self-noise.

This module *consumes* a pre-ordered
:class:`~forest_acoustics.simulation.records.Route` -- waypoint selection
(routing/coverage policy) is the survey layer's responsibility, not this
module's; see ``CLAUDE.md``'s prohibition on importing ``routing`` or
``disturbance`` from here.

CRITICAL acceptance invariant (Milestone 3): the UAV must always return to
base before it would need to dip into its configured energy reserve
(``reserve_fraction * battery_wh``). :func:`plan_mission` enforces this by
checking, before committing to visit each candidate waypoint, that enough
energy remains to complete that visit *and* fly straight back to base
without violating the reserve; if not, it stops and returns from wherever it
currently is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from forest_acoustics.simulation.records import MissionLog, Waypoint

from .energy import recording_mode_power_w, transit_energy_wh
from .payload import flight_power_w

if TYPE_CHECKING:
    from forest_acoustics.config.models import SensorCfg, UAVCfg
    from forest_acoustics.environment import Environment
    from forest_acoustics.simulation.records import Route

__all__ = [
    "UAVMission",
    "is_landing_feasible",
    "plan_mission",
    "recording_position",
    "self_noise_db",
    "transit_time_s",
]

#: Floating-point slack applied to the reserve-feasibility check, in
#: watt-hours, so that a mission whose energy usage lands exactly on the
#: reserve boundary is not spuriously rejected by roundoff. Scaled by
#: ``battery_wh`` at call sites (see :func:`plan_mission`).
_RESERVE_EPS_FRACTION = 1e-9

_VALID_SELF_NOISE_MODES = ("transit", "hover", "landed")


def is_landing_feasible(env: Environment, x_m: float, y_m: float, cfg: UAVCfg) -> bool:
    """Whether the UAV may land/perch at ``(x_m, y_m)``.

    Feasible iff local canopy cover does not exceed
    ``cfg.landing_canopy_cover_max``. Only meaningful for
    ``cfg.recording_mode == "landed"``; hover recording never needs to land.
    """
    cover = env.canopy_cover_at(x_m, y_m)
    return bool(cover <= cfg.landing_canopy_cover_max)


def recording_position(
    env: Environment, x_m: float, y_m: float, cfg: UAVCfg, mode: str
) -> tuple[float, float, float]:
    """The absolute ``(x, y, z)`` recording position for a waypoint.

    ``z_m`` is height above the coordinate system's vertical datum (not
    height-above-ground), matching the convention documented on
    :class:`~forest_acoustics.simulation.records.Waypoint`:

    - ``mode == "hover"``: local ground elevation + ``cfg.recording_altitude_m``.
    - ``mode == "landed"``: local ground elevation + ``cfg.sensor.mounting_height_m``.
    """
    ground_m = float(env.ground_elevation_m_at(x_m, y_m))
    if mode == "hover":
        z_m = ground_m + cfg.recording_altitude_m
    elif mode == "landed":
        z_m = ground_m + cfg.sensor.mounting_height_m
    else:
        raise ValueError(f"mode must be 'hover' or 'landed', got {mode!r}")
    return (float(x_m), float(y_m), z_m)


def self_noise_db(cfg: UAVCfg, mode: str) -> float:
    """Platform self-noise level, in dB, for one UAV operating mode.

    ``mode`` must be one of ``"transit"``, ``"hover"``, or ``"landed"``.
    """
    if mode == "transit":
        return cfg.self_noise_transit_db
    if mode == "hover":
        return cfg.self_noise_hover_db
    if mode == "landed":
        return cfg.self_noise_landed_db
    raise ValueError(f"mode must be one of {_VALID_SELF_NOISE_MODES}, got {mode!r}")


def transit_time_s(dist_m: float, cfg: UAVCfg) -> float:
    """Horizontal transit time, in seconds, to cover ``dist_m`` at cruise speed."""
    return dist_m / cfg.cruise_speed_ms


def _euclid(x0: float, y0: float, x1: float, y1: float) -> float:
    return math.hypot(x1 - x0, y1 - y0)


@dataclass
class UAVMission:
    """The planned/executed outcome of one UAV mission.

    Attributes
    ----------
    visited:
        Waypoints actually reached and recorded at, in visitation order.
        Each carries its resolved recording position (see
        :func:`recording_position`) and mode.
    log:
        Summary :class:`~forest_acoustics.simulation.records.MissionLog` for
        the mission.
    sensor:
        The UAV's :class:`~forest_acoustics.config.models.SensorCfg`
        (satisfies the shared
        :class:`~forest_acoustics.platforms.base.Platform` protocol).
    arrival_times_s:
        Mission-clock time, in seconds from mission start (``t=0``), at which
        the UAV *begins recording* at each corresponding ``visited`` waypoint --
        i.e. after transit, and after landing for a ``"landed"`` waypoint. Same
        length and order as ``visited``, mirroring
        :attr:`~forest_acoustics.platforms.ugv.UGVMission.arrival_times_s`.

        Recorded here rather than reconstructed by replaying this function's
        timing model downstream, which is what
        ``uav_survey._reconstruct_arrival_times_s`` does on the legacy path.
        Defaulted to an empty list so nothing that constructs a ``UAVMission``
        positionally is affected.
    platform_type:
        Always ``"uav"``.
    """

    visited: list[Waypoint]
    log: MissionLog
    sensor: SensorCfg
    arrival_times_s: list[float] = field(default_factory=list)
    platform_type: str = "uav"


def plan_mission(cfg: UAVCfg, env: Environment, route: Route) -> UAVMission:
    """Plan and execute one energy-feasible UAV mission over ``route``.

    Starting at base with a full battery, waypoints from ``route`` are
    attempted in order. For each candidate waypoint the transit, (for
    ``"landed"`` mode) landing/takeoff, and dwell-recording energy/time costs
    are computed; the waypoint is visited only if, after paying those costs,
    enough energy remains to also fly straight back to base without dipping
    below the configured reserve (``reserve_fraction * battery_wh``). The
    first waypoint that fails this check is not visited; the mission then
    flies straight back to base from its current position and terminates.
    The mission always performs one real return-to-base leg at the end
    (whether that end is "ran out of route" or "ran out of feasible
    energy"), so ``returned_to_base`` is always ``True`` and
    ``reserve_violated`` is always ``False`` by construction -- computed
    from the final energy balance as a runtime sanity check rather than
    hardcoded.

    Each waypoint's own ``route.mode[i]`` governs its recording mode (hover
    vs. landed), not a single mission-wide ``cfg.recording_mode`` -- the
    ``Route``/``Waypoint`` contract already carries per-waypoint mode, so
    this is the more general reading of the contract. In a ``"landed"``
    waypoint whose local canopy cover exceeds
    ``cfg.landing_canopy_cover_max`` (see :func:`is_landing_feasible`), the
    waypoint is skipped entirely (no transit is attempted toward it, no
    energy/time spent, and it does not count toward ``waypoints_visited``);
    route processing continues with the next waypoint.

    Assumptions (documented, not hidden):

    - Takeoff/landing maneuvers (``cfg.takeoff_time_s`` /
      ``cfg.landing_time_s``) are powered at the in-flight
      :func:`~forest_acoustics.platforms.payload.flight_power_w` rate (the
      rotors are still doing full flight-level work during ascent/descent),
      distinct from the ``cfg.power_landed_w`` draw while actually
      stationary on the ground/perch.
    - No separate launch-from-base takeoff cost is modeled: the first
      transit leg is costed at the flight-power transit rate only. This
      keeps the base leg symmetric with every other transit leg and is a
      documented MVP simplification.
    - Horizontal (2-D) transit distance is used throughout (altitude change
      is not separately time/energy-costed), matching the "graph-based,
      vectorized before unnecessary physics" MVP design principle.
    """
    base_x_m = cfg.base_x_m if cfg.base_x_m is not None else route.base_x_m
    base_y_m = cfg.base_y_m if cfg.base_y_m is not None else route.base_y_m

    flight_power = flight_power_w(cfg)
    reserve_wh = cfg.reserve_fraction * cfg.battery_wh
    eps_wh = _RESERVE_EPS_FRACTION * cfg.battery_wh

    pos_x, pos_y = base_x_m, base_y_m
    energy_wh = 0.0
    flight_time_s = 0.0
    distance_m = 0.0
    visited: list[Waypoint] = []
    # Recording-start time per visited waypoint, on the mission clock. Advanced
    # in lockstep with the energy/flight-time accounting below so the two can
    # never drift apart.
    arrival_times_s: list[float] = []
    clock_s = 0.0

    for i in range(len(route)):
        wp_x = float(route.x_m[i])
        wp_y = float(route.y_m[i])
        mode = str(route.mode[i])

        if mode == "landed" and not is_landing_feasible(env, wp_x, wp_y, cfg):
            # Documented: skipped, not visited -- no energy/time spent, no
            # attempt to fly there. Route processing continues.
            continue

        transit_dist = _euclid(pos_x, pos_y, wp_x, wp_y)
        transit_t = transit_time_s(transit_dist, cfg)
        transit_e = transit_energy_wh(flight_power, transit_t)

        if mode == "landed":
            landing_e = transit_energy_wh(flight_power, cfg.landing_time_s)
            takeoff_e = transit_energy_wh(flight_power, cfg.takeoff_time_s)
            dwell_e = transit_energy_wh(recording_mode_power_w(cfg, "landed"), cfg.dwell_s)
            step_energy_wh = transit_e + landing_e + dwell_e + takeoff_e
            step_flight_time_s = transit_t + cfg.landing_time_s + cfg.takeoff_time_s
        else:  # "hover"
            dwell_e = transit_energy_wh(recording_mode_power_w(cfg, "hover"), cfg.dwell_s)
            step_energy_wh = transit_e + dwell_e
            step_flight_time_s = transit_t

        return_dist = _euclid(wp_x, wp_y, base_x_m, base_y_m)
        return_e = transit_energy_wh(flight_power, transit_time_s(return_dist, cfg))

        projected_wh = energy_wh + step_energy_wh + return_e
        if projected_wh > cfg.battery_wh - reserve_wh + eps_wh:
            # Cannot visit this waypoint and still safely return: stop the
            # route here (do not visit); the final return leg below flies
            # back from the current (last-committed) position.
            break

        energy_wh += step_energy_wh
        flight_time_s += step_flight_time_s
        distance_m += transit_dist
        pos_x, pos_y = wp_x, wp_y

        # Recording begins after transit, and after landing when landed.
        clock_s += transit_t
        if mode == "landed":
            clock_s += cfg.landing_time_s
        arrival_times_s.append(clock_s)
        # Then the dwell itself, plus takeoff for a landed waypoint, before the
        # next leg starts.
        clock_s += cfg.dwell_s
        if mode == "landed":
            clock_s += cfg.takeoff_time_s

        rec_x, rec_y, rec_z = recording_position(env, wp_x, wp_y, cfg, mode)
        visited.append(
            Waypoint(site_id=int(route.site_id[i]), x_m=rec_x, y_m=rec_y, z_m=rec_z, mode=mode)
        )

    # Always execute the real return-to-base leg from wherever the mission
    # ended up (0 distance if that is already the base).
    final_return_dist = _euclid(pos_x, pos_y, base_x_m, base_y_m)
    final_return_t = transit_time_s(final_return_dist, cfg)
    final_return_e = transit_energy_wh(flight_power, final_return_t)
    energy_wh += final_return_e
    flight_time_s += final_return_t
    distance_m += final_return_dist

    recording_time_s = cfg.dwell_s * len(visited)
    remaining_wh = cfg.battery_wh - energy_wh
    reserve_violated = remaining_wh < reserve_wh - eps_wh

    log = MissionLog(
        distance_m=distance_m,
        flight_time_s=flight_time_s,
        recording_time_s=recording_time_s,
        energy_wh=energy_wh,
        energy_reserve_wh=remaining_wh,
        returned_to_base=True,
        reserve_violated=reserve_violated,
        waypoints_planned=len(route),
        waypoints_visited=len(visited),
        n_return_events=1,
    )

    return UAVMission(
        visited=visited, log=log, sensor=cfg.sensor, arrival_times_s=arrival_times_s
    )

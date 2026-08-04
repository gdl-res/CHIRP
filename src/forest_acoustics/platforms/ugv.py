"""UGV platform: graph-constrained mission planning, payload tradeoffs, self-noise.

Implements the Milestone-4 UGV model (``CLAUDE.md`` "UGV" and math-model doc
§12-13): traversability-graph-routed waypoint motion, payload-dependent
driving power and payload-reduced speed (:mod:`.payload`), energy-feasible
mission planning with a hard return-to-base energy reserve, per-waypoint
settling + recording stages, inaccessible-target reporting, and
mode-dependent self-noise.

This module *consumes* an already-built
:class:`~forest_acoustics.environment.TraversabilityGraph` and a candidate
:class:`~forest_acoustics.simulation.records.StationLayout` -- graph
construction (environment/traversability concern) and waypoint-selection
policy tuning are not this module's responsibility; see ``CLAUDE.md``'s
prohibition on importing ``routing`` or ``disturbance`` from here. Route
*ordering* over the graph (a greedy nearest-neighbor tour) is implemented
here because it is inseparable from the energy-feasibility walk that follows
it.

CRITICAL acceptance invariant (Milestone 4): the UGV must always return to
base before it would need to dip into its configured energy reserve
(``reserve_fraction * battery_wh``). :func:`plan_mission` enforces this by
checking, before committing to visit each candidate waypoint (in
nearest-neighbor-tour order), that enough energy remains to complete that
visit *and* drive straight back to base along the traversability graph
without violating the reserve; if not, it stops and returns from wherever it
currently is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from forest_acoustics.simulation.records import UGVMissionLog, Waypoint

from .energy import transit_energy_wh, ugv_drive_power_w
from .payload import ugv_effective_speed_ms, ugv_sensor_quality_db

if TYPE_CHECKING:
    from forest_acoustics.config.models import SensorCfg, UGVCfg
    from forest_acoustics.environment import Environment, TraversabilityGraph
    from forest_acoustics.routing.base import RoutePolicy
    from forest_acoustics.simulation.records import StationLayout

__all__ = [
    "UGVBaseUnplaceableError",
    "UGVMission",
    "plan_mission",
    "recording_position",
    "self_noise_db",
]


class UGVBaseUnplaceableError(ValueError):
    """The UGV base has no passable traversability-graph node within snap range.

    Raised by :func:`plan_mission` when the mission cannot even start (the base
    lands on impassable terrain with no passable node nearby). A ``ValueError``
    subclass for backward compatibility, but a distinct type so callers can
    treat "UGV could not deploy in this terrain" as a graceful, informative
    outcome (e.g. a zero-site survey) rather than an unexpected crash -- this
    genuinely happens in low-traversability large landscapes and is a real
    result of the platform comparison, not an error to discard.
    """

#: Floating-point slack applied to the reserve-feasibility check, in
#: watt-hours, so that a mission whose energy usage lands exactly on the
#: reserve boundary is not spuriously rejected by roundoff. Scaled by
#: ``battery_wh`` at call sites (see :func:`plan_mission`), matching
#: :mod:`.uav`'s identical convention.
_RESERVE_EPS_FRACTION = 1e-9

_VALID_SELF_NOISE_MODES = ("transit", "settling", "recording")


def self_noise_db(cfg: UGVCfg, mode: str) -> float:
    """Platform self-noise level, in dB, for one UGV operating mode.

    ``mode`` must be one of ``"transit"`` (driving), ``"settling"``
    (mechanical/vibration settle-down after arrival), or ``"recording"``
    (stationary, motors off -- expected to be the quietest mode).
    """
    if mode == "transit":
        return cfg.self_noise_transit_db
    if mode == "settling":
        return cfg.self_noise_settling_db
    if mode == "recording":
        return cfg.self_noise_recording_db
    raise ValueError(f"mode must be one of {_VALID_SELF_NOISE_MODES}, got {mode!r}")


def recording_position(
    env: Environment, x_m: float, y_m: float, cfg: UGVCfg
) -> tuple[float, float, float]:
    """The absolute ``(x, y, z)`` mast-mounted recording position at ``(x_m, y_m)``.

    ``z_m`` is height above the coordinate system's vertical datum (not
    height-above-ground), matching the convention documented on
    :class:`~forest_acoustics.simulation.records.Waypoint`: local ground
    elevation plus ``cfg.mast_height_m``.
    """
    ground_m = float(env.ground_elevation_m_at(x_m, y_m))
    return (float(x_m), float(y_m), ground_m + cfg.mast_height_m)


@dataclass
class UGVMission:
    """The planned/executed outcome of one graph-constrained UGV mission.

    Attributes
    ----------
    visited:
        Waypoints actually reached, settled, and recorded at, in
        visitation order. Each carries its resolved mast-mounted recording
        position (see :func:`recording_position`) and ``mode="landed"``.
        :class:`~forest_acoustics.simulation.records.Waypoint` is a shared
        record whose ``mode`` is constrained to ``{"hover", "landed"}``
        (a UAV-shaped contract); ``"landed"`` is used here as the closest
        available semantic match for a stationary ground recording (the
        UGV, unlike a hovering UAV, is always in contact with the ground
        while recording). This is a documented MVP mapping, not a UAV/UGV
        mode confusion -- see :func:`self_noise_db` for the UGV's own
        ``{"transit", "settling", "recording"}`` mode vocabulary, which is
        unaffected by this constraint.
    arrival_times_s:
        Mission-clock time, in seconds from mission start (``t=0``), at
        which the UGV *reaches* each corresponding ``visited`` site --
        i.e. when transit to that site completes, before settling begins.
        Same length and order as ``visited``.
    log:
        Summary :class:`~forest_acoustics.simulation.records.UGVMissionLog`
        for the mission.
    sensor:
        The UGV's :class:`~forest_acoustics.config.models.SensorCfg`
        (satisfies the shared
        :class:`~forest_acoustics.platforms.base.Platform` protocol).
    sensor_quality_db:
        Payload-dependent sensor-quality bonus actually used for this
        mission (see :func:`~forest_acoustics.platforms.payload.ugv_sensor_quality_db`).
    platform_type:
        Always ``"ugv"``.
    """

    visited: list[Waypoint]
    arrival_times_s: list[float]
    log: UGVMissionLog
    sensor: SensorCfg
    sensor_quality_db: float
    platform_type: str = "ugv"


def _greedy_order(
    graph: TraversabilityGraph, start_node: int, candidates: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Greedy nearest-neighbor tour over ``(site_id, node)`` candidates from ``start_node``.

    At each step, moves to whichever remaining candidate has the smallest
    graph-routed :meth:`~forest_acoustics.environment.TraversabilityGraph.shortest_path_cost`
    from the current node (a composite routing cost, not raw Euclidean
    distance -- CLAUDE.md requires graph-constrained, not straight-line,
    UGV routing). Ties are broken by the candidate's position in the input
    list, so the result is deterministic given a deterministic input order
    (rather than depending on dict/set iteration order).
    """
    remaining = list(candidates)
    order: list[tuple[int, int]] = []
    current = start_node
    while remaining:
        costs = [graph.shortest_path_cost(current, node) for _site_id, node in remaining]
        best_idx = min(range(len(remaining)), key=lambda i: (costs[i], i))
        site_id, node = remaining.pop(best_idx)
        order.append((site_id, node))
        current = node
    return order


def _policy_order(
    policy: RoutePolicy,
    graph: TraversabilityGraph,
    base_node: int,
    candidates: list[tuple[int, int]],
    layout: StationLayout,
    gen: np.random.Generator | None,
) -> list[tuple[int, int]]:
    """Order reachable candidates with a configured :class:`RoutePolicy`.

    The policy sees *graph* costs, not straight-line distance
    (:class:`~forest_acoustics.routing.base.RouteCosts`): for a ground vehicle
    the two can disagree about which candidate is nearest whenever an obstacle
    sits between them, and it is the graph cost the UGV actually pays.

    Unreachable candidates are excluded before the policy runs, so a policy can
    never order a site the vehicle cannot drive to.
    """
    from forest_acoustics.routing.base import RouteCosts

    n = len(candidates)
    if n == 0:
        return []

    nodes = [node for _site_id, node in candidates]
    base_to_site = np.array(
        [graph.shortest_path_cost(base_node, node) for node in nodes], dtype=float
    )
    site_to_site = np.array(
        [[graph.shortest_path_cost(a, b) for b in nodes] for a in nodes], dtype=float
    )

    # Candidate world coordinates, for policies that consult position directly
    # (the habitat-stratified one) rather than pairwise cost.
    site_id_to_row = {int(layout.site_id[i]): i for i in range(layout.n_sites)}
    rows = [site_id_to_row[site_id] for site_id, _node in candidates]
    x_m = np.asarray(layout.x_m, dtype=float)[rows]
    y_m = np.asarray(layout.y_m, dtype=float)[rows]
    base_x_m, base_y_m = graph.node_xy(base_node)

    if gen is None:
        gen = np.random.default_rng(0)
    order_idx = policy.order(
        x_m,
        y_m,
        float(base_x_m),
        float(base_y_m),
        gen,
        RouteCosts(base_to_site=base_to_site, site_to_site=site_to_site),
    )
    return [candidates[int(i)] for i in order_idx]


def plan_mission(
    cfg: UGVCfg,
    env: Environment,
    graph: TraversabilityGraph,
    layout: StationLayout,
    *,
    policy: RoutePolicy | None = None,
    gen: np.random.Generator | None = None,
) -> UGVMission:
    """Plan and execute one energy-feasible, graph-constrained UGV mission.

    Starting at a base position snapped to the traversability graph, every
    candidate site in ``layout`` is first classified as reachable or
    inaccessible (no passable graph node nearby, or no graph path from
    base); inaccessible sites are reported (``waypoints_inaccessible``,
    ``inaccessible_site_ids``) and never attempted. The reachable sites are
    then ordered over *graph* cost -- not Euclidean order, since graph cost is
    what the UGV actually pays to travel between them.

    With ``policy=None`` (the default, and what the frozen legacy pipeline
    passes) the ordering is the built-in greedy nearest-neighbour tour
    (:func:`_greedy_order`), leaving legacy behavior byte-identical. Passing a
    :class:`~forest_acoustics.routing.base.RoutePolicy` makes the configured
    ``UGVCfg.route_policy`` operational: previously it was carried into
    provenance but never consulted (corrective plan section 4.8).

    Walking that order at the payload-reduced effective speed
    (:func:`~forest_acoustics.platforms.payload.ugv_effective_speed_ms`),
    each candidate site is visited only if, after paying its transit +
    settling + recording energy cost, enough energy remains to also drive
    straight back to base along the graph without dipping below the
    configured reserve (``reserve_fraction * battery_wh``). The first site
    that fails this check is not visited; the mission then drives straight
    back to base (along the graph) from wherever it currently is and
    terminates. The mission always performs one real return-to-base leg at
    the end, so ``returned_to_base`` is always ``True`` and
    ``reserve_violated`` is always ``False`` by construction -- computed
    from the final energy balance as a runtime sanity check rather than
    hardcoded.

    Assumptions (documented, not hidden):

    - The base position is ``(cfg.base_x_m, cfg.base_y_m)`` if both are
      set, otherwise the environment grid's geometric center. The base must
      snap to a passable graph node (:meth:`TraversabilityGraph.world_to_node`);
      if it does not, a :class:`ValueError` is raised (an unplaceable base
      is a configuration error, not a per-site "inaccessible" outcome).
    - A candidate site is inaccessible if it has no nearby passable graph
      node, *or* if it has one but the graph reports no path from the base
      node (:meth:`TraversabilityGraph.is_reachable`) -- e.g. a disconnected
      component.
    - Each visited waypoint's recording position uses the *graph node's*
      cell-center world coordinates (via :meth:`TraversabilityGraph.node_xy`),
      not the candidate's raw continuous ``(x_m, y_m)``: the UGV can only
      physically occupy a passable graph node, so that is where it actually
      settles and records (with :func:`recording_position` adding
      ``cfg.mast_height_m`` above local ground there).
    - Transit legs use :meth:`TraversabilityGraph.path_length_m` (the
      physical, graph-routed distance) divided by the effective speed for
      travel time; the composite routing cost
      (:meth:`~.TraversabilityGraph.shortest_path_cost`) is used only to
      *order* the nearest-neighbor tour, not to compute time or energy.
    - Driving power (:func:`~forest_acoustics.platforms.energy.ugv_drive_power_w`)
      is evaluated once, at the mission's single effective speed, and reused
      for every transit leg (including the return-to-base legs): the UGV
      does not vary its speed mid-mission in this MVP model.
    """
    base_x_m = cfg.base_x_m if cfg.base_x_m is not None else env.grid.width_m / 2.0
    base_y_m = cfg.base_y_m if cfg.base_y_m is not None else env.grid.height_m / 2.0
    base_node = graph.world_to_node(base_x_m, base_y_m)
    if base_node is None:
        raise UGVBaseUnplaceableError(
            f"UGV base at ({base_x_m}, {base_y_m}) has no passable graph node "
            "within the snap radius; the base must be placeable on the "
            "traversability graph"
        )

    candidates: list[tuple[int, int]] = []
    inaccessible_site_ids: list[int] = []
    for i in range(layout.n_sites):
        site_id = int(layout.site_id[i])
        node = graph.world_to_node(float(layout.x_m[i]), float(layout.y_m[i]))
        if node is None or not graph.is_reachable(base_node, node):
            inaccessible_site_ids.append(site_id)
            continue
        candidates.append((site_id, node))

    order = (
        _greedy_order(graph, base_node, candidates)
        if policy is None
        else _policy_order(policy, graph, base_node, candidates, layout, gen)
    )

    v = ugv_effective_speed_ms(cfg)
    drive_power_w = ugv_drive_power_w(cfg, v)
    reserve_wh = cfg.reserve_fraction * cfg.battery_wh
    eps_wh = _RESERVE_EPS_FRACTION * cfg.battery_wh

    current_node = base_node
    energy_wh = 0.0
    travel_time_s = 0.0
    distance_m = 0.0
    mission_clock_s = 0.0
    visited: list[Waypoint] = []
    arrival_times_s: list[float] = []

    for site_id, node in order:
        leg_dist_m = graph.path_length_m(current_node, node)
        leg_time_s = leg_dist_m / v
        leg_energy_wh = transit_energy_wh(drive_power_w, leg_time_s)

        settle_energy_wh = transit_energy_wh(cfg.power_settle_w, cfg.settling_time_s)
        record_energy_wh = transit_energy_wh(cfg.power_record_w, cfg.dwell_s)
        step_energy_wh = leg_energy_wh + settle_energy_wh + record_energy_wh

        return_dist_m = graph.path_length_m(node, base_node)
        return_time_s = return_dist_m / v
        return_energy_wh = transit_energy_wh(drive_power_w, return_time_s)

        projected_wh = energy_wh + step_energy_wh + return_energy_wh
        if projected_wh > cfg.battery_wh - reserve_wh + eps_wh:
            # Cannot visit this site and still safely return: stop the tour
            # here (do not visit); the final return leg below drives back
            # from the current (last-committed) position.
            break

        energy_wh += step_energy_wh
        travel_time_s += leg_time_s
        distance_m += leg_dist_m
        mission_clock_s += leg_time_s
        arrival_times_s.append(mission_clock_s)
        mission_clock_s += cfg.settling_time_s + cfg.dwell_s
        current_node = node

        rec_x_m, rec_y_m = graph.node_xy(node)
        wp_x, wp_y, wp_z = recording_position(env, rec_x_m, rec_y_m, cfg)
        visited.append(Waypoint(site_id=site_id, x_m=wp_x, y_m=wp_y, z_m=wp_z, mode="landed"))

    # Always execute the real return-to-base leg from wherever the mission
    # ended up (0 distance/time if that is already the base).
    final_return_dist_m = graph.path_length_m(current_node, base_node)
    final_return_time_s = final_return_dist_m / v
    final_return_energy_wh = transit_energy_wh(drive_power_w, final_return_time_s)
    energy_wh += final_return_energy_wh
    travel_time_s += final_return_time_s
    distance_m += final_return_dist_m

    settling_time_total_s = cfg.settling_time_s * len(visited)
    recording_time_total_s = cfg.dwell_s * len(visited)
    remaining_wh = cfg.battery_wh - energy_wh
    reserve_violated = remaining_wh < reserve_wh - eps_wh

    log = UGVMissionLog(
        distance_m=distance_m,
        travel_time_s=travel_time_s,
        settling_time_s=settling_time_total_s,
        recording_time_s=recording_time_total_s,
        energy_wh=energy_wh,
        energy_reserve_wh=remaining_wh,
        returned_to_base=True,
        reserve_violated=reserve_violated,
        waypoints_planned=layout.n_sites,
        waypoints_visited=len(visited),
        waypoints_inaccessible=len(inaccessible_site_ids),
        inaccessible_site_ids=inaccessible_site_ids,
        effective_speed_ms=v,
        sensor_quality=ugv_sensor_quality_db(cfg),
    )

    return UGVMission(
        visited=visited,
        arrival_times_s=arrival_times_s,
        log=log,
        sensor=cfg.sensor,
        sensor_quality_db=ugv_sensor_quality_db(cfg),
    )

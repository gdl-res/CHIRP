"""Milestone-3 UAV-survey orchestration: environment -> ecology -> route ->
UAV mission -> acoustics (with behavioral disturbance), coupled into a
:class:`DetectionHistory` plus occasion-level observation rows.

This module is the UAV integration seam, structurally parallel to
:mod:`forest_acoustics.simulation.survey` (the Milestone-2 static-survey
seam): every science module it calls (:mod:`forest_acoustics.environment`,
:mod:`forest_acoustics.ecology`, :mod:`forest_acoustics.routing`,
:mod:`forest_acoustics.platforms`, :mod:`forest_acoustics.disturbance`,
:mod:`forest_acoustics.acoustics`) is implemented elsewhere and treated here
as a fixed interface. :func:`run_uav_survey` does not implement any new
science; it only threads seeded random-number streams and data records
between those modules for one Monte Carlo replication.

Candidate-waypoint grid (assumption)
-------------------------------------
The UAV survey needs a set of *candidate* recording sites before a route
policy can order them and the UAV's endurance can truncate that order. Unlike
the static-station pipeline, no ``StaticStationCfg``-driven placement helper
is available here, so this module builds its own deterministic candidate
layout: a near-square lattice of ``cfg_uav.n_waypoints`` interior points
spanning the environment's extent (the same cell-centered lattice
construction used by
:func:`forest_acoustics.platforms.static._grid_positions`, reimplemented
locally as :func:`_candidate_waypoint_grid` since that helper is private to
the static-platform module and this module must not import platform-private
internals). Every candidate site's habitat covariate is
``env.canopy_cover_at(x, y)``, matching the covariate convention used
everywhere else in the pipeline (occupancy model, static-station siting).

Timeline / arrival-time reconstruction (assumption)
-----------------------------------------------------
:func:`~forest_acoustics.platforms.plan_mission` returns only the *visited*
waypoints and mission-level totals (:class:`~forest_acoustics.simulation.records.MissionLog`);
it does not expose a per-waypoint arrival time. This module reconstructs one
by replaying the same per-leg timing model ``plan_mission`` uses internally:
starting from the resolved base position (``cfg_uav.base_x_m``/``base_y_m``
if set, else the route's base -- the same precedence ``plan_mission`` uses),
walk the visited waypoints in order, accumulating
``transit_time_s(distance, cfg_uav)`` for each leg plus ``cfg_uav.landing_time_s``
before a ``"landed"``-mode waypoint's dwell begins (mirroring
``plan_mission``'s ``step_flight_time_s`` accounting). The accumulated time
*at the moment dwell recording begins* is that waypoint's ``arrival_time_s``,
matching :func:`forest_acoustics.disturbance.apply_suppression`'s own
"time the platform arrives/begins influencing the site" semantics. After the
dwell window, ``cfg_uav.dwell_s`` (and, for ``"landed"`` mode,
``cfg_uav.takeoff_time_s``) is added before moving on to the next leg. This
reconstruction is a pure function of ``(cfg_uav, mission.visited, base)`` and
does not consume any random stream.

Disturbance-stream choice (assumption)
----------------------------------------
:data:`~forest_acoustics.simulation.seeds.STREAM_NAMES` has no dedicated
"disturbance" stream. Of the eight named streams, this survey pipeline
already uses ``"landscape"`` (environment), ``"occurrence"`` (occupancy +
source placement), ``"calls"`` (call generation), ``"routing"`` (waypoint
ordering), ``"sensor"`` (acoustic detection draws), and ``"classifier"``
(the Milestone-8 classifier stage, when enabled). That leaves ``"movement"``
and ``"propagation"`` otherwise unused by this pipeline. This module uses
``"propagation"`` for
:func:`~forest_acoustics.disturbance.apply_suppression`'s thinning draws:
``"movement"`` is reserved for a future animal-movement model, whereas
``"propagation"``
is otherwise idle here (the *acoustic* propagation stochasticity is drawn
from the ``"sensor"`` stream inside :func:`~forest_acoustics.acoustics.observe_calls`,
per the static-survey module's own documented convention) -- so reusing it
for disturbance thinning does not collide with any other consumer of this
pipeline. The ``g_dist`` generator is obtained once and threaded, in
visitation order, through every :func:`~forest_acoustics.disturbance.apply_suppression`
call, mirroring the "one generator instance, fixed iteration order" pattern
used by the static-survey module's ``"sensor"`` stream.

Independent masking / behavioral-suppression toggles (Milestone 6)
--------------------------------------------------------------------
CLAUDE.md's Milestone-6 acceptance criterion requires that "disturbance and
masking can be toggled independently." Behavioral suppression (the latent
calling-process thinning applied by
:func:`~forest_acoustics.disturbance.apply_suppression`) is already
independently gated inside that function on
``cfg.disturbance.enabled and cfg.disturbance.behavioral_suppression``
(identity, no-op, when either is false). Acoustic masking -- the platform's
own self-noise raising the effective detection floor inside
:func:`~forest_acoustics.acoustics.observe_calls` -- is gated here: when
``cfg.disturbance.masking`` is true, the UAV's mode-dependent self-noise
(:func:`~forest_acoustics.platforms.self_noise_db`) is passed to
``observe_calls`` as before; when false, ``platform_noise_db=float("-inf")``
is passed instead, i.e. the platform contributes no masking noise at all
(an acoustically silent platform, for the purpose of the detector's noise
floor). The two mechanisms are applied at different pipeline stages
(pre-detection call thinning vs. the sensor's noise floor) and now have
independent config knobs, so all four combinations of
(``masking`` x ``behavioral_suppression``) are distinct, reachable survey
conditions.

Approach disturbance (Milestone 6)
-------------------------------------
CLAUDE.md ("Approach disturbance"): "the disturbance event should begin
when the mobile platform enters a configurable radius, not only when it
reaches the recording waypoint." Previously ``apply_suppression`` was
always called with ``arrival_time_s`` set to the moment the UAV *reaches*
the waypoint (dwell start). This module now computes a disturbance-onset
time ``t_enter_s = max(0, t_arrival - approach_radius_m / cruise_speed_ms)``,
where ``approach_radius_m = cfg.disturbance.approach_radius_m`` if set, else
``cfg.disturbance.radius_m`` (matching the field's documented fallback), and
``cruise_speed_ms = cfg_uav.cruise_speed_ms`` (the same speed
:func:`~forest_acoustics.platforms.transit_time_s` uses for the whole
transit leg -- a locally constant-speed straight-line-time approximation of
"when did the platform first cross the approach radius on its way in",
consistent with this module's constant-cruise-speed transit model
elsewhere). ``t_enter_s`` is passed as ``arrival_time_s`` to
``apply_suppression`` in place of ``t_arrival``, so the disturbance-recovery
clock (measured from this onset) starts earlier -- less recovery has
elapsed by the time recording begins, a stronger and more realistic
suppression effect than treating arrival as the sole disturbance trigger.
This offset is applied only when
``cfg.disturbance.enabled and cfg.disturbance.behavioral_suppression``;
otherwise ``t_enter_s == t_arrival`` and behavior is unchanged (there is no
approach effect to model when behavioral suppression itself is off).

Site-based observation mapping and K=1 occupancy (assumption)
-----------------------------------------------------------------
As in the static-survey module, a call is only ever "offered" to the one
candidate site its source is nominally associated with
(``source.site_id``), not to every waypoint within acoustic range. A call is
further only offered to that site's single recording window,
``[arrival_time_s, arrival_time_s + cfg_uav.dwell_s)`` -- the one time the
mission's route actually visits that site. Consequently the resulting
:class:`~forest_acoustics.simulation.records.DetectionHistory` always has
exactly ``K = 1`` sampling occasion (one itinerant "pass" per visited site),
which is a materially weaker basis for single-season occupancy estimation
than the static network's typically-many-occasion history: the constant-``p``
MacKenzie MLE is at its most poorly identified with only one occasion per
site (a single 1965 Nelder-Mead fit still runs and returns a value, but its
sampling variance is high). This is a deliberate, documented MVP scope
choice -- unlike the static survey, one candidate site is visited by the UAV
at most once per mission in this Milestone-3 baseline -- not a hidden
limitation. ``DetectionHistory.occasion_time_s`` is fixed at ``[0.0]``: with
one occasion per replication and a distinct real arrival time per site,
there is no single wall-clock value that would be more meaningful than this
explicit placeholder.

Unvisited candidate sites
--------------------------
Occupancy, source placement, and call generation are realized over *every*
candidate waypoint (the full ``cfg_uav.n_waypoints`` grid), matching CLAUDE.md's
requirement that latent ecological truth not depend on where a platform
happens to look. Only the *visited* subset (``mission.visited``, truncated by
:func:`~forest_acoustics.platforms.plan_mission`'s energy-feasibility check)
is ever actually observed; :class:`UAVSurveyResult` accordingly reports
``layout``/``z_true``/``psi_true``/``detection_history`` restricted to visited
sites only, while ``n_calls`` still counts every call generated across the
full candidate population (mirroring
:attr:`~forest_acoustics.simulation.survey.SurveyResult.n_calls`'s "before any
detection filtering" convention).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from forest_acoustics.acoustics import observe_calls
from forest_acoustics.config import SpeciesConfig, UAVCfg
from forest_acoustics.disturbance import apply_suppression, effective_recording_time_s
from forest_acoustics.ecology import (
    assign_occupancy,
    generate_calls,
    occupancy_probability,
    place_sources,
)
from forest_acoustics.ecology.movement import drift_calls, nearest_site_ids
from forest_acoustics.environment import build_environment
from forest_acoustics.metrics.localization import (
    localization_capability_proxy_sum_count,
)
from forest_acoustics.platforms import (
    plan_mission,
    prepare_platform_cfg,
    self_noise_db,
    transit_time_s,
)
from forest_acoustics.platforms.uav import UAVMission
from forest_acoustics.routing import make_policy
from forest_acoustics.sensors.classifier import apply_classifier
from forest_acoustics.simulation.records import (
    DetectionHistory,
    MissionLog,
    Route,
    SourcePopulation,
    StationLayout,
    Waypoint,
)
from forest_acoustics.simulation.sortie import n_sorties_in_window

if TYPE_CHECKING:
    from forest_acoustics.config import RunConfig
    from forest_acoustics.environment import Environment
    from forest_acoustics.simulation.seeds import SeedManager

__all__ = ["UAVSurveyResult", "build_uav_observation_rows", "run_uav_survey"]


def _site_id_lookup_by_source(sources: SourcePopulation) -> np.ndarray:
    """Build an array mapping ``source_id -> site_id`` via fancy indexing.

    Identical in spirit to
    :func:`forest_acoustics.simulation.survey._site_id_lookup_by_source`;
    reimplemented locally since that helper is private to the static-survey
    module.
    """
    if len(sources) == 0:
        return np.empty(0, dtype=np.int64)
    size = int(sources.source_id.max()) + 1
    lookup = np.full(size, -1, dtype=np.int64)
    lookup[sources.source_id] = sources.site_id
    return lookup


def _candidate_waypoint_grid(n: int, width_m: float, height_m: float) -> np.ndarray:
    """A near-square lattice of ``n`` interior points spanning the extent.

    Same cell-center-style construction as
    :func:`forest_acoustics.platforms.static._grid_positions` (kept every
    point strictly interior, avoiding the boundary edges); reimplemented here
    -- see module docstring -- since candidate-waypoint siting has no
    dedicated config-driven placement helper of its own.
    """
    aspect = width_m / height_m
    ncols = max(1, int(round(np.sqrt(n * aspect))))
    nrows = int(np.ceil(n / ncols))
    ncols = int(np.ceil(n / nrows))

    xs = (np.arange(ncols) + 0.5) / ncols * width_m
    ys = (np.arange(nrows) + 0.5) / nrows * height_m
    xx, yy = np.meshgrid(xs, ys)
    points = np.stack([xx.ravel(), yy.ravel()], axis=1)
    return points[:n]


def _build_candidate_layout(cfg_uav: UAVCfg, env: Environment) -> StationLayout:
    """Build the candidate-waypoint :class:`StationLayout` (see module docstring).

    ``z_m`` is the nominal recording altitude for ``cfg_uav.recording_mode``
    (ground elevation plus ``recording_altitude_m`` for ``"hover"``, or
    ``sensor.mounting_height_m`` for ``"landed"``), matching
    :func:`forest_acoustics.platforms.recording_position`'s convention for a
    uniform-mode candidate grid. This ``z_m`` is only used for API
    completeness of the candidate layout itself: the authoritative recording
    position for each *visited* waypoint is recomputed by
    :func:`~forest_acoustics.platforms.plan_mission` (via
    ``recording_position``), not read from here.
    """
    width_m = env.grid.width_m
    height_m = env.grid.height_m
    xy = _candidate_waypoint_grid(cfg_uav.n_waypoints, width_m, height_m)
    x_m = xy[:, 0]
    y_m = xy[:, 1]

    ground_m = env.ground_elevation_m_at(x_m, y_m)
    if cfg_uav.recording_mode == "hover":
        z_m = ground_m + cfg_uav.recording_altitude_m
    else:  # "landed"
        z_m = ground_m + cfg_uav.sensor.mounting_height_m

    habitat_covariate = env.canopy_cover_at(x_m, y_m)

    return StationLayout(
        site_id=np.arange(len(x_m), dtype=np.int64),
        x_m=x_m,
        y_m=y_m,
        z_m=np.asarray(z_m, dtype=np.float64),
        habitat_covariate=np.asarray(habitat_covariate, dtype=np.float64),
    )


def _resolve_base_xy(cfg_uav: UAVCfg, env: Environment) -> tuple[float, float]:
    """The mission launch/base position: config override, else domain center."""
    base_x_m = cfg_uav.base_x_m if cfg_uav.base_x_m is not None else env.grid.width_m / 2.0
    base_y_m = cfg_uav.base_y_m if cfg_uav.base_y_m is not None else env.grid.height_m / 2.0
    return float(base_x_m), float(base_y_m)


def _build_route(
    cfg_uav: UAVCfg,
    layout: StationLayout,
    base_x_m: float,
    base_y_m: float,
    gen: np.random.Generator,
) -> Route:
    """Order the candidate layout into a :class:`Route` via ``cfg_uav.route_policy``."""
    policy = make_policy(cfg_uav.route_policy)
    order = policy.order(layout.x_m, layout.y_m, base_x_m, base_y_m, gen)
    return Route(
        site_id=layout.site_id[order],
        x_m=layout.x_m[order],
        y_m=layout.y_m[order],
        z_m=layout.z_m[order],
        mode=np.full(len(order), cfg_uav.recording_mode, dtype=object),
        base_x_m=base_x_m,
        base_y_m=base_y_m,
    )


def _euclid(x0: float, y0: float, x1: float, y1: float) -> float:
    return math.hypot(x1 - x0, y1 - y0)


def _subroute(route: Route, indices: list[int]) -> Route:
    """A new :class:`Route` restricted to ``indices`` (same base, same order)."""
    idx = np.asarray(indices, dtype=np.int64)
    return Route(
        site_id=route.site_id[idx],
        x_m=route.x_m[idx],
        y_m=route.y_m[idx],
        z_m=route.z_m[idx],
        mode=route.mode[idx],
        base_x_m=route.base_x_m,
        base_y_m=route.base_y_m,
    )


def _reconstruct_arrival_times_s(
    cfg_uav: UAVCfg,
    visited: list[Waypoint],
    base_x_m: float,
    base_y_m: float,
    launch_time_s: float,
) -> list[float]:
    """Per-visited-waypoint recording-start time for a sortie launched at
    ``launch_time_s`` (see module docstring).

    A survey now flies a *sequence* of sorties across the calendar window (see
    :mod:`forest_acoustics.simulation.sortie`); each sortie visits the same
    ordered ``visited`` waypoints but is launched at its own offset, so this is
    called once per sortie with that sortie's launch time. The whole mission
    samples the diel calling slice beginning at ``launch_time_s``; recording
    windows, disturbance arrival times, and the diel calling profile all align
    to it.
    """
    arrival_times: list[float] = []
    pos_x, pos_y = base_x_m, base_y_m
    t_s = launch_time_s
    for wp in visited:
        dist_m = _euclid(pos_x, pos_y, wp.x_m, wp.y_m)
        t_s += transit_time_s(dist_m, cfg_uav)
        if wp.mode == "landed":
            t_s += cfg_uav.landing_time_s
        arrival_times.append(t_s)

        t_s += cfg_uav.dwell_s
        if wp.mode == "landed":
            t_s += cfg_uav.takeoff_time_s
        pos_x, pos_y = wp.x_m, wp.y_m
    return arrival_times


@dataclass
class UAVSurveyResult:
    """The complete output of one UAV-survey Monte Carlo replication.

    Attributes:
        detection_history: the aggregated species x site x occasion
            (``K = 1``, see module docstring) detection array plus its
            covariates, restricted to *visited* sites only.
        layout: the visited-site placements (a :class:`StationLayout`
            subset of the full candidate grid, in visitation order).
        route: the full ordered candidate route fed to
            :func:`~forest_acoustics.platforms.plan_mission` (before
            endurance truncation).
        mission: the executed mission's summary log.
        species_ids: ordered guild identifiers, length ``S``.
        z_true: true latent occupancy state at visited sites, shape
            ``(S, J_visited)`` bool.
        psi_true: per-guild, per-visited-site occupancy probability, shape
            ``(S, J_visited)`` float in ``[0, 1]``.
        n_calls: total number of call events generated across the *full*
            candidate population in this replication (before any detection
            or visitation filtering).
        n_detections: total number of individual call-level acoustic
            detections summed across every visited waypoint.
        operational: operational-metric scalars for this replication (see
            :func:`run_uav_survey` for the exact keys).
    """

    detection_history: DetectionHistory
    layout: StationLayout
    route: Route
    mission: MissionLog
    species_ids: list[str]
    z_true: np.ndarray
    psi_true: np.ndarray
    n_calls: int
    n_detections: int
    operational: dict[str, float]


def run_uav_survey(
    cfg: RunConfig,
    sm: SeedManager,
    *,
    env: Environment | None = None,
) -> UAVSurveyResult:
    """Run the UAV-survey pipeline for one Monte Carlo replication.

    Args:
        cfg: a fully resolved :class:`~forest_acoustics.config.RunConfig`
            with ``cfg.community.species_config`` and
            ``cfg.platforms.uav.config`` both set to valid YAML paths.
        sm: the *per-replication* :class:`~forest_acoustics.simulation.seeds.SeedManager`
            child (i.e. ``SeedManager(master_seed).replication(r)``) --
            passing the root manager would collapse every replication onto
            the same streams (see
            :mod:`forest_acoustics.simulation.survey`'s determinism
            contract, which this pipeline mirrors).
        env: an already-built :class:`~forest_acoustics.environment.Environment`
            to reuse instead of building a fresh one from ``sm``'s
            ``"landscape"`` stream.

    RNG stream usage, in order: ``"landscape"`` (environment, if ``env`` is
    not supplied), ``"occurrence"`` (occupancy then source placement, one
    generator instance reused for both), ``"calls"`` (call generation),
    ``"routing"`` (waypoint-order policy), ``"propagation"`` (disturbance
    thinning, one generator instance threaded across every visited
    waypoint in visitation order), ``"sensor"`` (acoustic detection, one
    generator instance threaded across every visited waypoint in the same
    order). See the module docstring for why ``"propagation"`` was chosen
    for disturbance.

    Returns:
        A :class:`UAVSurveyResult` bundling the detection history, the
        realized visited-site layout/route/mission, true occupancy state at
        visited sites, and operational metrics for this replication.
    """
    if env is None:
        env = build_environment(cfg, sm)

    if cfg.community.species_config is None:
        raise ValueError("run_uav_survey requires cfg.community.species_config to be set")
    if cfg.platforms.uav.config is None:
        raise ValueError("run_uav_survey requires cfg.platforms.uav.config to be set")

    species = SpeciesConfig.from_yaml(cfg.community.species_config)
    cfg_uav = UAVCfg.from_yaml(cfg.platforms.uav.config)
    cfg_uav = prepare_platform_cfg("uav", cfg_uav, cfg)

    layout = _build_candidate_layout(cfg_uav, env)
    base_x_m, base_y_m = _resolve_base_xy(cfg_uav, env)

    # Single "occurrence" generator instance, threaded sequentially through
    # both consumers -- see forest_acoustics.simulation.survey's module
    # docstring for why this matters.
    g_occ = sm.generator("occurrence")
    z_true_full = assign_occupancy(species, layout.habitat_covariate, g_occ)
    psi_true_full = np.stack(
        [occupancy_probability(guild, layout.habitat_covariate) for guild in species.guilds]
    )
    sources = place_sources(species, layout, z_true_full, env, g_occ)

    g_calls = sm.generator("calls")
    calls = generate_calls(
        species,
        sources,
        0.0,
        cfg.simulation.duration_s,
        g_calls,
        temporal_regime=cfg.community.temporal_regime,
    )

    call_site_id = (
        _site_id_lookup_by_source(sources)[calls.source_id]
        if len(calls) > 0
        else np.empty(0, dtype=np.int64)
    )

    # Animal movement (community.movement_speed_m_per_day): sources drift and
    # each call is re-attributed to the nearest candidate waypoint by its
    # drifted position, so the platform encounters sources across the landscape
    # as they move (see forest_acoustics.ecology.movement). No-op when speed==0.
    if cfg.community.movement_speed_m_per_day > 0.0 and len(calls) > 0:
        calls = drift_calls(
            calls, len(sources), cfg.community.movement_speed_m_per_day,
            sm.generator("movement"), env.grid.width_m, env.grid.height_m,
        )
        call_site_id = nearest_site_ids(
            calls.x_m, calls.y_m, layout.x_m, layout.y_m, layout.site_id
        )

    g_route = sm.generator("routing")
    route = _build_route(cfg_uav, layout, base_x_m, base_y_m, g_route)

    n_guilds = len(species.guilds)

    # Coverage-pass relocation across the calendar window (see
    # forest_acoustics.simulation.sortie). A single endurance-limited mission
    # covers only a contiguous chunk of the candidate pool; to survey the whole
    # region the platform relocates -- flying successive battery-sorties, each
    # re-planned over the sites not yet reached this pass, until the reachable
    # pool is covered once (one "coverage pass" = `sorties_per_pass` sorties).
    # It then repeats passes to fill `cfg.simulation.duration_s`, so every
    # reachable site is sampled once per pass and the detection history has
    # K = n_passes occasions. This makes spatial coverage scale with survey
    # area: a small region is covered in few sorties, leaving budget for many
    # passes (depth, large K); a large region needs many sorties per pass,
    # leaving budget for few passes (breadth, K -> 1) -- the genuine
    # breadth-vs-depth trade-off mobile platforms face against a static network.
    chunks: list[UAVMission] = []  # one mission per battery-sortie of a coverage pass
    remaining_idx = list(range(len(route)))
    while remaining_idx and len(chunks) < cfg_uav.max_sorties:
        chunk_mission = plan_mission(cfg_uav, env, _subroute(route, remaining_idx))
        if len(chunk_mission.visited) == 0:
            break  # every remaining candidate is out of endurance range from base
        chunks.append(chunk_mission)
        covered = {int(wp.site_id) for wp in chunk_mission.visited}
        remaining_idx = [i for i in remaining_idx if int(route.site_id[i]) not in covered]

    # Reachable sites in coverage order, and their global-index / chunk mapping.
    reachable_site_ids: list[int] = [int(wp.site_id) for m in chunks for wp in m.visited]
    site_to_global = {sid: g for g, sid in enumerate(reachable_site_ids)}
    n_visited = len(reachable_site_ids)

    sorties_per_pass = len(chunks)
    # Wall-clock span of one full coverage pass: every chunk's active flight +
    # recording plus its servicing turnaround.
    pass_active_s = sum(m.log.flight_time_s + m.log.recording_time_s for m in chunks)
    pass_span_s = pass_active_s + sorties_per_pass * cfg_uav.turnaround_time_s
    if sorties_per_pass == 0:
        n_passes = 1
    else:
        n_passes = n_sorties_in_window(
            pass_span_s,
            0.0,
            cfg.simulation.duration_s,
            launch_offset_s=cfg_uav.launch_time_s,
            max_sorties=max(1, cfg_uav.max_sorties // sorties_per_pass),
        )

    y = np.zeros((n_guilds, n_visited, n_passes), dtype=np.int64)
    n_detections = 0
    loc_error_sum_m = 0.0
    loc_count = 0

    g_dist = sm.generator("propagation")
    g_det = sm.generator("sensor")
    g_classifier = sm.generator("classifier")

    # Milestone-6 independent disturbance/masking toggles -- see module
    # docstring ("Independent masking / behavioral-suppression toggles" and
    # "Approach disturbance").
    behavioral_suppression_active = (
        cfg.disturbance.enabled and cfg.disturbance.behavioral_suppression
    )
    approach_radius_m = (
        cfg.disturbance.approach_radius_m
        if cfg.disturbance.approach_radius_m is not None
        else cfg.disturbance.radius_m
    )

    n_calls_before_suppression = 0
    n_calls_after_suppression = 0

    # Pass-major, chunk-major, waypoint-minor iteration with a running mission
    # clock: successive sorties march forward in wall-clock time (sampling
    # successive diel slices), and the disturbance/detection/classifier
    # generators are threaded through this fixed order, so results remain fully
    # deterministic for a given seed.
    pass_start_times_s: list[float] = []
    t_clock_s = cfg_uav.launch_time_s
    for _p in range(n_passes):
        pass_start_times_s.append(t_clock_s)
        for chunk_mission in chunks:
            visited = chunk_mission.visited
            arrival_times_s = _reconstruct_arrival_times_s(
                cfg_uav, visited, base_x_m, base_y_m, t_clock_s
            )
            for wp, t_arrival in zip(visited, arrival_times_s, strict=True):
                g_idx = site_to_global[int(wp.site_id)]
                if len(calls) == 0:
                    continue
                site_mask = call_site_id == wp.site_id
                time_mask = (calls.t_s >= t_arrival) & (calls.t_s < t_arrival + cfg_uav.dwell_s)
                mask = site_mask & time_mask
                if not np.any(mask):
                    continue

                subset = calls.select(mask)

                if behavioral_suppression_active:
                    t_enter_s = max(0.0, t_arrival - approach_radius_m / cfg_uav.cruise_speed_ms)
                else:
                    t_enter_s = t_arrival
                disturbed = apply_suppression(
                    subset, wp.x_m, wp.y_m, wp.z_m, t_enter_s, cfg.disturbance, g_dist
                )
                n_calls_before_suppression += len(subset)
                n_calls_after_suppression += len(disturbed)
                if len(disturbed) == 0:
                    continue

                platform_noise_db = (
                    self_noise_db(cfg_uav, wp.mode) if cfg.disturbance.masking else float("-inf")
                )
                det_result = observe_calls(
                    disturbed,
                    wp.x_m,
                    wp.y_m,
                    wp.z_m,
                    cfg_uav.sensor,
                    env,
                    cfg.acoustics,
                    g_det,
                    t_s=t_arrival,
                    platform_noise_db=platform_noise_db,
                )
                n_detections += int(np.count_nonzero(det_result.detected))
                s_loc, c_loc = localization_capability_proxy_sum_count(
                    disturbed.x_m, disturbed.y_m, det_result.detected,
                    wp.x_m, wp.y_m, cfg_uav.sensor.array_size,
                )
                loc_error_sum_m += s_loc
                loc_count += c_loc
                if np.any(det_result.detected):
                    # Milestone-8 config-gated classifier stage: applied per
                    # visited site, in the same fixed order as detection, using
                    # one "classifier" generator instance threaded across the
                    # whole replication.
                    classified = apply_classifier(
                        disturbed.species_index,
                        det_result.detected,
                        cfg.acoustics.classifier,
                        n_species=n_guilds,
                        gen=g_classifier,
                    )
                    classified_species = classified[classified >= 0]
                    if classified_species.size > 0:
                        y[np.unique(classified_species), g_idx, _p] = 1
            # Advance the mission clock past this chunk's active span + turnaround.
            t_clock_s += (
                chunk_mission.log.flight_time_s
                + chunk_mission.log.recording_time_s
                + cfg_uav.turnaround_time_s
            )

    reachable_wps = [wp for m in chunks for wp in m.visited]
    visited_site_ids = np.array(reachable_site_ids, dtype=np.int64)
    visited_x_m = np.array([wp.x_m for wp in reachable_wps], dtype=np.float64)
    visited_y_m = np.array([wp.y_m for wp in reachable_wps], dtype=np.float64)
    visited_z_m = np.array([wp.z_m for wp in reachable_wps], dtype=np.float64)
    # Waypoint (x, y) is preserved unchanged by `recording_position` (only z
    # differs from the candidate grid), so indexing the full candidate
    # layout's habitat covariate by `site_id` is valid.
    visited_habitat_covariate = layout.habitat_covariate[visited_site_ids]

    visited_layout = StationLayout(
        site_id=visited_site_ids,
        x_m=visited_x_m,
        y_m=visited_y_m,
        z_m=visited_z_m,
        habitat_covariate=visited_habitat_covariate,
    )

    z_true_visited = z_true_full[:, visited_site_ids]
    psi_true_visited = psi_true_full[:, visited_site_ids]

    species_ids = [guild.id for guild in species.guilds]
    detection_history = DetectionHistory(
        y=y,
        species_ids=species_ids,
        site_id=visited_site_ids,
        occasion_time_s=np.asarray(pass_start_times_s, dtype=np.float64),
        z_true=z_true_visited,
        site_habitat_covariate=visited_habitat_covariate,
        guild_vertical_mean_m=np.array([guild.vertical.mean_m for guild in species.guilds]),
    )

    # Aggregate one-pass mission log (sum over the pass's battery-sorties); the
    # per-pass effort tallies below are scaled by `n_passes`.
    if chunks:
        pass_mission_log = MissionLog(
            distance_m=sum(m.log.distance_m for m in chunks),
            flight_time_s=sum(m.log.flight_time_s for m in chunks),
            recording_time_s=sum(m.log.recording_time_s for m in chunks),
            energy_wh=sum(m.log.energy_wh for m in chunks),
            energy_reserve_wh=min(m.log.energy_reserve_wh for m in chunks),
            returned_to_base=all(m.log.returned_to_base for m in chunks),
            reserve_violated=any(m.log.reserve_violated for m in chunks),
            waypoints_planned=len(route),
            waypoints_visited=n_visited,
            n_return_events=sorties_per_pass,
        )
    else:
        pass_mission_log = MissionLog(
            distance_m=0.0,
            flight_time_s=0.0,
            recording_time_s=0.0,
            energy_wh=0.0,
            energy_reserve_wh=0.0,
            returned_to_base=True,
            reserve_violated=False,
            waypoints_planned=len(route),
            waypoints_visited=0,
            n_return_events=0,
        )

    # Milestone-6 disturbance diagnostics (see module docstring). The UAV has
    # no mechanical settling stage (unlike the UGV's mast-settling delay), so
    # `settling_time_s=0.0` here. Per-pass recording/effort quantities are
    # scaled by `n_passes`: each reachable site is sampled once per pass, so
    # total recording, sensor-hours, energy, distance, and flight time
    # accumulate across the `n_passes` coverage passes (the pass mission log
    # reports one pass's tallies).
    suppression_amplitude = (
        cfg.disturbance.suppression_amplitude if behavioral_suppression_active else 0.0
    )
    nominal_recording_time_s = cfg_uav.dwell_s * n_visited * n_passes
    effective_recording_time_s_total = n_passes * n_visited * effective_recording_time_s(
        recording_time_s=cfg_uav.dwell_s,
        settling_time_s=0.0,
        amplitude=suppression_amplitude,
        recovery_time_s=cfg.disturbance.recovery_time_s,
    )
    effective_recording_fraction = (
        effective_recording_time_s_total / nominal_recording_time_s
        if nominal_recording_time_s > 0.0
        else 1.0
    )
    suppressed_call_fraction = (
        (n_calls_before_suppression - n_calls_after_suppression) / n_calls_before_suppression
        if n_calls_before_suppression > 0
        else 0.0
    )

    operational = {
        "distance_m": pass_mission_log.distance_m * n_passes,
        "flight_time_s": pass_mission_log.flight_time_s * n_passes,
        "recording_time_s": pass_mission_log.recording_time_s * n_passes,
        "energy_wh": pass_mission_log.energy_wh * n_passes,
        "sensor_hours": n_passes * n_visited * cfg_uav.dwell_s / 3600.0,
        "waypoints_visited": float(n_visited),
        "waypoints_planned": float(len(route)),
        "n_sites": float(n_visited),
        "n_passes": float(n_passes),
        "sorties_per_pass": float(sorties_per_pass),
        "n_sorties": float(sorties_per_pass * n_passes),
        "n_occasions": float(n_passes),
        "localization_error_m": (loc_error_sum_m / loc_count if loc_count > 0 else float("nan")),
        "n_calls": float(len(calls)),
        "n_detections": float(n_detections),
        "returned_to_base": float(pass_mission_log.returned_to_base),
        "area_m2": float(env.grid.width_m * env.grid.height_m),
        "nominal_recording_time_s": float(nominal_recording_time_s),
        "effective_recording_time_s": float(effective_recording_time_s_total),
        "effective_recording_fraction": float(effective_recording_fraction),
        "suppressed_call_fraction": float(suppressed_call_fraction),
        "masking_enabled": 1.0 if cfg.disturbance.masking else 0.0,
        "behavioral_suppression_enabled": 1.0 if behavioral_suppression_active else 0.0,
    }

    return UAVSurveyResult(
        detection_history=detection_history,
        layout=visited_layout,
        route=route,
        mission=pass_mission_log,
        species_ids=species_ids,
        z_true=z_true_visited,
        psi_true=psi_true_visited,
        n_calls=len(calls),
        n_detections=n_detections,
        operational=operational,
    )


def build_uav_observation_rows(result: UAVSurveyResult) -> list[dict]:
    """Flatten a :class:`UAVSurveyResult` into occasion-level observation rows.

    One row per ``(species, visited site)`` pair (``K = 1``, see module
    docstring), matching
    :func:`forest_acoustics.simulation.survey.build_observation_rows`'s
    schema exactly (same keys) so both platforms' rows can share
    ``observations.parquet``'s column layout.

    Returns:
        A list of dicts with keys ``species_id``, ``site_id``,
        ``occasion_index``, ``occasion_time_s``, ``detected`` (0/1),
        ``z_true`` (0/1), ``habitat_covariate``.
    """
    dh = result.detection_history
    rows: list[dict] = []
    for s, species_id in enumerate(dh.species_ids):
        for j in range(dh.n_sites):
            site_id = int(dh.site_id[j])
            habitat_covariate = float(dh.site_habitat_covariate[j])
            z_true_value = int(dh.z_true[s, j])
            for k in range(dh.n_occasions):
                rows.append(
                    {
                        "species_id": species_id,
                        "site_id": site_id,
                        "occasion_index": k,
                        "occasion_time_s": float(dh.occasion_time_s[k]),
                        "detected": int(dh.y[s, j, k]),
                        "z_true": z_true_value,
                        "habitat_covariate": habitat_covariate,
                    }
                )
    return rows

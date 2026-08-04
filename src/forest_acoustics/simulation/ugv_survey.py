"""Milestone-4 UGV-survey orchestration: environment -> traversability graph ->
ecology -> UGV mission -> acoustics (with behavioral disturbance), coupled
into a :class:`DetectionHistory` plus occasion-level observation rows.

This module is the UGV integration seam, structurally parallel to
:mod:`forest_acoustics.simulation.uav_survey` (the Milestone-3 UAV-survey
seam, itself parallel to :mod:`forest_acoustics.simulation.survey`, the
Milestone-2 static-survey seam): every science module it calls
(:mod:`forest_acoustics.environment`, :mod:`forest_acoustics.ecology`,
:mod:`forest_acoustics.platforms`, :mod:`forest_acoustics.disturbance`,
:mod:`forest_acoustics.acoustics`) is implemented elsewhere and treated here
as a fixed interface. :func:`run_ugv_survey` does not implement any new
science; it only threads seeded random-number streams and data records
between those modules for one Monte Carlo replication.

Candidate-waypoint grid (assumption)
-------------------------------------
Exactly as :mod:`forest_acoustics.simulation.uav_survey`'s own
``_candidate_waypoint_grid``: a near-square lattice of ``cfg_ugv.n_waypoints``
interior points spanning the environment's extent, reimplemented locally
(rather than imported from ``uav_survey``, which is a sibling integration
module, not a shared platform-agnostic helper) since candidate-waypoint
siting has no dedicated config-driven placement helper of its own. Every
candidate site's habitat covariate is ``env.canopy_cover_at(x, y)``, matching
the covariate convention used everywhere else in the pipeline.

No routing/policy stream is consumed here (unlike the UAV path)
-----------------------------------------------------------------
The UAV survey builds an explicit :class:`~forest_acoustics.simulation.records.Route`
via a :mod:`forest_acoustics.routing` policy (consuming the ``"routing"``
RNG stream) before handing it to :func:`~forest_acoustics.platforms.plan_mission`.
:func:`~forest_acoustics.platforms.plan_ugv_mission` (aliased from
:func:`forest_acoustics.platforms.ugv.plan_mission`) instead takes the raw
*unordered* candidate :class:`~forest_acoustics.simulation.records.StationLayout`
directly and performs its own deterministic (non-random) greedy
nearest-neighbor tour over *graph* cost internally -- there is no ``gen``
parameter on that function at all. Consequently this pipeline never draws
from the ``"routing"`` stream: ``cfg_ugv.route_policy`` is carried through to
the replication-row provenance column (``policy``) for scenario-matrix
bookkeeping, but it is not yet consumed by :func:`plan_ugv_mission` itself
-- a documented current limitation of the Milestone-4 platform layer
(out of this module's scope; see ``src/forest_acoustics/platforms/ugv.py``),
not something silently patched around here.

Settling / disturbance-recovery timeline (assumption)
--------------------------------------------------------
Each visited waypoint has three sequential stages after transit completes:
arrival (at ``mission.arrival_times_s[i]``, mission-clock seconds from
``t=0``), settling (``cfg_ugv.settling_time_s``, mechanical/vibration
settle-down -- also self-noise mode ``"settling"``), then recording
(``cfg_ugv.dwell_s``, self-noise mode ``"recording"``). The *recording
window* actually offered to calls is
``[t_arrival + settling_time_s, t_arrival + settling_time_s + dwell_s)``.
Behavioral disturbance (:func:`~forest_acoustics.disturbance.apply_suppression`)
is evaluated at ``arrival_time_s=t_arrival`` (the moment the UGV *reaches*
the site), not at the recording-window start: this is deliberate, not an
off-by-one. The disturbance model's exponential recovery
(CLAUDE.md "recovery approaches baseline at long elapsed time") means the
gap between arrival and the start of the recording window --
``cfg_ugv.settling_time_s`` -- is exactly the head start the UGV's mechanical
settling stage gives the local animals to begin recovering *before* any call
is ever offered to the sensor, which is the disturbance-side half of "does
long dwell compensate for approach disturbance" (CLAUDE.md Priority 2). Using
the recording-window start instead would silently discard that settling-time
recovery credit.

Disturbance-stream choice (assumption)
----------------------------------------
Identical rationale to :mod:`forest_acoustics.simulation.uav_survey`: of the
eight named streams (:data:`~forest_acoustics.simulation.seeds.STREAM_NAMES`),
this pipeline uses ``"landscape"`` (environment *and* traversability-graph
obstacles -- see below), ``"occurrence"`` (occupancy + source placement),
``"calls"`` (call generation), ``"sensor"`` (acoustic detection draws), and
``"classifier"`` (the Milestone-8 classifier stage, when enabled).
``"movement"`` is reserved for a future animal-movement model;
``"propagation"`` is
otherwise idle in this pipeline (the acoustic propagation stochasticity
itself is drawn from the ``"sensor"`` stream inside
:func:`~forest_acoustics.acoustics.observe_calls`, per the static/UAV
survey modules' own documented convention), so it is reused here for
:func:`~forest_acoustics.disturbance.apply_suppression`'s thinning draws.
The ``g_dist`` generator is obtained once and threaded, in visitation order,
through every ``apply_suppression`` call.

Traversability-graph obstacle stream (assumption)
----------------------------------------------------
:func:`~forest_acoustics.environment.build_traversability_graph` accepts a
generator used to realize synthetic obstacle placement
(``cfg.environment.traversability_params.obstacle_density``). Obstacles are
part of the environment's ground truth (the same physical landscape the
``"landscape"`` stream already builds terrain/canopy/habitat for), not a
platform- or mission-specific random effect, so this module reuses
``sm.generator("landscape")`` for graph construction rather than drawing from
another stream. This is a second, independent :class:`numpy.random.Generator`
instance from the same ``"landscape"`` :class:`numpy.random.SeedSequence` (see
:class:`~forest_acoustics.simulation.seeds.SeedManager`'s "idempotent
derivation" contract) -- it does not share draw state with whatever
generator :func:`~forest_acoustics.environment.build_environment` used
internally, but it is deterministically reproducible given the same
``master_seed``/replication.

Independent masking / behavioral-suppression toggles (Milestone 6)
--------------------------------------------------------------------
Identical rationale to :mod:`forest_acoustics.simulation.uav_survey`'s own
"Independent masking / behavioral-suppression toggles" section (CLAUDE.md
Milestone 6: "disturbance and masking can be toggled independently").
Behavioral suppression is already independently gated inside
:func:`~forest_acoustics.disturbance.apply_suppression` on
``cfg.disturbance.enabled and cfg.disturbance.behavioral_suppression``.
Acoustic masking is gated here: when ``cfg.disturbance.masking`` is true,
the UGV's ``"recording"``-mode self-noise
(:func:`~forest_acoustics.platforms.ugv_self_noise_db`) is passed to
``observe_calls`` as before; when false, ``platform_noise_db=float("-inf")``
is passed instead (an acoustically silent platform for detection purposes).

Approach disturbance (Milestone 6)
-------------------------------------
Identical model to :mod:`forest_acoustics.simulation.uav_survey`'s own
"Approach disturbance" section. The disturbance-onset time is
``t_enter_s = max(0, t_arrival - approach_radius_m / effective_speed_ms)``,
where ``approach_radius_m = cfg.disturbance.approach_radius_m`` if set, else
``cfg.disturbance.radius_m``, and ``effective_speed_ms =
mission.log.effective_speed_ms`` -- the same payload-adjusted travel speed
the UGV mission planner itself used for the whole route (see
:func:`forest_acoustics.platforms.ugv.plan_mission`), rather than the
nominal/unloaded speed. ``t_enter_s`` replaces ``t_arrival`` as the
``arrival_time_s`` passed to ``apply_suppression``, so the settling-time
recovery credit (see "Settling / disturbance-recovery timeline" above) is
computed from an earlier, more conservative onset: the UGV's mechanical
settling stage now has less net recovery time to work with once approach
exposure is accounted for. Applied only when
``cfg.disturbance.enabled and cfg.disturbance.behavioral_suppression``;
otherwise ``t_enter_s == t_arrival`` and behavior is unchanged.

Site-based observation mapping and K=1 occupancy (assumption)
-----------------------------------------------------------------
As in the static- and UAV-survey modules, a call is only ever "offered" to
the one candidate site its source is nominally associated with
(``source.site_id``), not to every waypoint within acoustic range, and only
within that site's single recording window (the one time the mission
actually visits it). The resulting :class:`~forest_acoustics.simulation.records.DetectionHistory`
therefore always has exactly ``K = 1`` sampling occasion, for the same
reasons documented in :mod:`forest_acoustics.simulation.uav_survey`'s module
docstring (weakly-identified single-season occupancy fit -- a deliberate MVP
scope choice, not a hidden limitation). ``DetectionHistory.occasion_time_s``
is fixed at ``[0.0]`` for the same reason given there.

Unvisited candidate sites
--------------------------
Occupancy, source placement, and call generation are realized over *every*
candidate waypoint (the full ``cfg_ugv.n_waypoints`` grid), matching
CLAUDE.md's requirement that latent ecological truth not depend on where a
platform happens to look. Only the *visited* subset (``mission.visited``,
truncated by energy-feasibility and excluding any
``inaccessible_site_ids``) is ever actually observed;
:class:`UGVSurveyResult` accordingly reports
``layout``/``z_true``/``psi_true``/``detection_history`` restricted to
visited sites only, while ``n_calls`` still counts every call generated
across the full candidate population.

Visited-site habitat covariate and position (assumption)
--------------------------------------------------------
A visited waypoint's reported ``(x_m, y_m, z_m)`` is the UGV's actual
mast-mounted recording position, which -- unlike the UAV path -- is *not*
identical to the candidate's raw continuous coordinates: it is snapped to
the nearest passable traversability-graph node's cell center (see
:func:`forest_acoustics.platforms.ugv.plan_mission`'s docstring). Its
*habitat covariate*, however, is still read from the full candidate layout
indexed by ``site_id`` (``layout.habitat_covariate[site_id]``): every latent
ecological quantity (occupancy, source placement, call generation) was
itself generated relative to the *candidate* site's covariate, so indexing
by the stable ``site_id`` -- not the physically snapped position -- is what
keeps the reported covariate consistent with the generating truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from forest_acoustics.acoustics import observe_calls
from forest_acoustics.config import SpeciesConfig, TraversabilityCfg, UGVCfg
from forest_acoustics.disturbance import apply_suppression, effective_recording_time_s
from forest_acoustics.ecology import (
    assign_occupancy,
    generate_calls,
    occupancy_probability,
    place_sources,
)
from forest_acoustics.ecology.movement import drift_calls, nearest_site_ids
from forest_acoustics.environment import build_environment, build_traversability_graph
from forest_acoustics.metrics.localization import (
    localization_capability_proxy_sum_count,
)
from forest_acoustics.platforms import (
    UGVBaseUnplaceableError,
    plan_ugv_mission,
    prepare_platform_cfg,
    ugv_self_noise_db,
)
from forest_acoustics.platforms.ugv import UGVMission
from forest_acoustics.sensors.classifier import apply_classifier
from forest_acoustics.simulation.records import (
    DetectionHistory,
    SourcePopulation,
    StationLayout,
    UGVMissionLog,
)
from forest_acoustics.simulation.sortie import n_sorties_in_window

if TYPE_CHECKING:
    from forest_acoustics.config import RunConfig
    from forest_acoustics.environment import Environment
    from forest_acoustics.simulation.seeds import SeedManager

__all__ = ["UGVSurveyResult", "build_ugv_observation_rows", "run_ugv_survey"]


def _site_id_lookup_by_source(sources: SourcePopulation) -> np.ndarray:
    """Build an array mapping ``source_id -> site_id`` via fancy indexing.

    Identical in spirit to
    :func:`forest_acoustics.simulation.survey._site_id_lookup_by_source` and
    :func:`forest_acoustics.simulation.uav_survey._site_id_lookup_by_source`;
    reimplemented locally since those helpers are private to their own
    modules.
    """
    if len(sources) == 0:
        return np.empty(0, dtype=np.int64)
    size = int(sources.source_id.max()) + 1
    lookup = np.full(size, -1, dtype=np.int64)
    lookup[sources.source_id] = sources.site_id
    return lookup


def _candidate_waypoint_grid(n: int, width_m: float, height_m: float) -> np.ndarray:
    """A near-square lattice of ``n`` interior points spanning the extent.

    Same construction as
    :func:`forest_acoustics.simulation.uav_survey._candidate_waypoint_grid`
    (see module docstring for why it is reimplemented locally rather than
    imported).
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


def _build_candidate_layout(cfg_ugv: UGVCfg, env: Environment) -> StationLayout:
    """Build the candidate-waypoint :class:`StationLayout` (see module docstring).

    ``z_m`` here is only a nominal placeholder (local ground elevation plus
    ``cfg_ugv.mast_height_m``): the authoritative recording position for each
    *visited* waypoint is recomputed by
    :func:`~forest_acoustics.platforms.plan_ugv_mission` from the
    graph-snapped node position, not read from here.
    """
    width_m = env.grid.width_m
    height_m = env.grid.height_m
    xy = _candidate_waypoint_grid(cfg_ugv.n_waypoints, width_m, height_m)
    x_m = xy[:, 0]
    y_m = xy[:, 1]

    ground_m = env.ground_elevation_m_at(x_m, y_m)
    z_m = np.asarray(ground_m, dtype=np.float64) + cfg_ugv.mast_height_m

    habitat_covariate = env.canopy_cover_at(x_m, y_m)

    return StationLayout(
        site_id=np.arange(len(x_m), dtype=np.int64),
        x_m=x_m,
        y_m=y_m,
        z_m=z_m,
        habitat_covariate=np.asarray(habitat_covariate, dtype=np.float64),
    )


def _sublayout(layout: StationLayout, indices: list[int]) -> StationLayout:
    """A new :class:`StationLayout` restricted to ``indices`` (same fields)."""
    idx = np.asarray(indices, dtype=np.int64)
    return StationLayout(
        site_id=layout.site_id[idx],
        x_m=layout.x_m[idx],
        y_m=layout.y_m[idx],
        z_m=layout.z_m[idx],
        habitat_covariate=layout.habitat_covariate[idx],
    )


@dataclass
class UGVSurveyResult:
    """The complete output of one UGV-survey Monte Carlo replication.

    Attributes:
        detection_history: the aggregated species x site x occasion
            (``K = 1``, see module docstring) detection array plus its
            covariates, restricted to *visited* sites only.
        layout: the visited-site placements (a :class:`StationLayout`
            subset of the full candidate grid, in visitation order; ``x_m``/
            ``y_m``/``z_m`` are the graph-snapped mast-mounted recording
            positions actually used, see module docstring).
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
            :func:`run_ugv_survey` for the exact keys).
    """

    detection_history: DetectionHistory
    layout: StationLayout
    mission: UGVMissionLog
    species_ids: list[str]
    z_true: np.ndarray
    psi_true: np.ndarray
    n_calls: int
    n_detections: int
    operational: dict[str, float]


def run_ugv_survey(
    cfg: RunConfig,
    sm: SeedManager,
    *,
    env: Environment | None = None,
) -> UGVSurveyResult:
    """Run the UGV-survey pipeline for one Monte Carlo replication.

    Args:
        cfg: a fully resolved :class:`~forest_acoustics.config.RunConfig`
            with ``cfg.community.species_config`` and
            ``cfg.platforms.ugv.config`` both set to valid YAML paths.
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
    not supplied, then again for traversability-graph obstacles -- see
    module docstring), ``"occurrence"`` (occupancy then source placement,
    one generator instance reused for both), ``"calls"`` (call generation),
    ``"propagation"`` (disturbance thinning, one generator instance threaded
    across every visited waypoint in visitation order), ``"sensor"``
    (acoustic detection, one generator instance threaded across every
    visited waypoint in the same order). No ``"routing"`` draw is made (see
    module docstring).

    Returns:
        A :class:`UGVSurveyResult` bundling the detection history, the
        realized visited-site layout/mission, true occupancy state at
        visited sites, and operational metrics for this replication.
    """
    if env is None:
        env = build_environment(cfg, sm)

    if cfg.community.species_config is None:
        raise ValueError("run_ugv_survey requires cfg.community.species_config to be set")
    if cfg.platforms.ugv.config is None:
        raise ValueError("run_ugv_survey requires cfg.platforms.ugv.config to be set")

    species = SpeciesConfig.from_yaml(cfg.community.species_config)
    cfg_ugv = UGVCfg.from_yaml(cfg.platforms.ugv.config)
    cfg_ugv = prepare_platform_cfg("ugv", cfg_ugv, cfg)

    trav_cfg = cfg.environment.traversability_params
    if trav_cfg is None:
        trav_cfg = TraversabilityCfg()
    graph = build_traversability_graph(env, trav_cfg, sm.generator("landscape"))

    layout = _build_candidate_layout(cfg_ugv, env)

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
    # calls are re-attributed to the nearest candidate site by drifted position
    # (see forest_acoustics.ecology.movement). No-op when speed==0.
    if cfg.community.movement_speed_m_per_day > 0.0 and len(calls) > 0:
        calls = drift_calls(
            calls, len(sources), cfg.community.movement_speed_m_per_day,
            sm.generator("movement"), env.grid.width_m, env.grid.height_m,
        )
        call_site_id = nearest_site_ids(
            calls.x_m, calls.y_m, layout.x_m, layout.y_m, layout.site_id
        )

    n_guilds = len(species.guilds)

    # Coverage-pass relocation across the calendar window (see
    # forest_acoustics.simulation.sortie and the parallel UAV-survey module). A
    # single endurance-limited tour reaches only part of the candidate pool; the
    # UGV relocates -- re-planning a graph tour over the sites not yet reached
    # this pass, battery-tour after battery-tour -- until the reachable pool is
    # covered once (one "coverage pass" = `sorties_per_pass` tours), then repeats
    # passes to fill `cfg.simulation.duration_s`. Every reachable site is sampled
    # once per pass, so the detection history has K = n_passes occasions and
    # spatial coverage scales with survey area (breadth in large regions, depth
    # in small ones). The UGV baseline launches at t = 0 (no diel launch offset).
    chunks: list[UGVMission] = []  # one mission per battery-tour of a coverage pass
    remaining_idx = list(range(len(layout)))
    while remaining_idx and len(chunks) < cfg_ugv.max_sorties:
        try:
            chunk_mission = plan_ugv_mission(cfg_ugv, env, graph, _sublayout(layout, remaining_idx))
        except UGVBaseUnplaceableError:
            # The UGV base lands on impassable terrain with no passable graph
            # node in range -- the platform cannot deploy at all in this
            # (typically low-traversability, large) landscape. This is a real,
            # informative outcome of the platform comparison, not an error:
            # fall through with no chunks so the survey returns a valid
            # zero-site result (0 sites reached, everything inaccessible)
            # rather than crashing the cell.
            break
        if len(chunk_mission.visited) == 0:
            break  # every remaining candidate is unreachable / out of endurance range
        chunks.append(chunk_mission)
        covered = {int(wp.site_id) for wp in chunk_mission.visited}
        remaining_idx = [i for i in remaining_idx if int(layout.site_id[i]) not in covered]

    reachable_site_ids: list[int] = [int(wp.site_id) for m in chunks for wp in m.visited]
    site_to_global = {sid: g for g, sid in enumerate(reachable_site_ids)}
    n_visited = len(reachable_site_ids)
    n_inaccessible = len(remaining_idx)

    sorties_per_pass = len(chunks)
    pass_active_s = sum(
        m.log.travel_time_s + m.log.settling_time_s + m.log.recording_time_s for m in chunks
    )
    pass_span_s = pass_active_s + sorties_per_pass * cfg_ugv.turnaround_time_s
    if sorties_per_pass == 0:
        n_passes = 1
    else:
        n_passes = n_sorties_in_window(
            pass_span_s,
            0.0,
            cfg.simulation.duration_s,
            launch_offset_s=0.0,
            max_sorties=max(1, cfg_ugv.max_sorties // sorties_per_pass),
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
    platform_noise_recording_db = (
        ugv_self_noise_db(cfg_ugv, "recording") if cfg.disturbance.masking else float("-inf")
    )

    n_calls_before_suppression = 0
    n_calls_after_suppression = 0

    # Pass-major, tour-major, waypoint-minor iteration with a running mission
    # clock; generators threaded through this fixed order for determinism.
    pass_start_times_s: list[float] = []
    t_clock_s = 0.0
    for _p in range(n_passes):
        pass_start_times_s.append(t_clock_s)
        for chunk_mission in chunks:
            effective_speed_ms = chunk_mission.log.effective_speed_ms
            for wp, t_arrival_rel in zip(
                chunk_mission.visited, chunk_mission.arrival_times_s, strict=True
            ):
                g_idx = site_to_global[int(wp.site_id)]
                if len(calls) == 0:
                    continue
                t_arrival = t_arrival_rel + t_clock_s
                window_start_s = t_arrival + cfg_ugv.settling_time_s
                window_end_s = window_start_s + cfg_ugv.dwell_s

                site_mask = call_site_id == wp.site_id
                time_mask = (calls.t_s >= window_start_s) & (calls.t_s < window_end_s)
                mask = site_mask & time_mask
                if not np.any(mask):
                    continue

                subset = calls.select(mask)

                if behavioral_suppression_active and effective_speed_ms > 0.0:
                    t_enter_s = max(0.0, t_arrival - approach_radius_m / effective_speed_ms)
                else:
                    t_enter_s = t_arrival
                disturbed = apply_suppression(
                    subset, wp.x_m, wp.y_m, wp.z_m, t_enter_s, cfg.disturbance, g_dist
                )
                n_calls_before_suppression += len(subset)
                n_calls_after_suppression += len(disturbed)
                if len(disturbed) == 0:
                    continue

                det_result = observe_calls(
                    disturbed,
                    wp.x_m,
                    wp.y_m,
                    wp.z_m,
                    chunk_mission.sensor,
                    env,
                    cfg.acoustics,
                    g_det,
                    t_s=window_start_s,
                    platform_noise_db=platform_noise_recording_db,
                    sensor_gain_db=chunk_mission.sensor_quality_db,
                )
                n_detections += int(np.count_nonzero(det_result.detected))
                s_loc, c_loc = localization_capability_proxy_sum_count(
                    disturbed.x_m, disturbed.y_m, det_result.detected,
                    wp.x_m, wp.y_m, chunk_mission.sensor.array_size,
                )
                loc_error_sum_m += s_loc
                loc_count += c_loc
                if np.any(det_result.detected):
                    # Milestone-8 config-gated classifier stage.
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
            t_clock_s += (
                chunk_mission.log.travel_time_s
                + chunk_mission.log.settling_time_s
                + chunk_mission.log.recording_time_s
                + cfg_ugv.turnaround_time_s
            )

    reachable_wps = [wp for m in chunks for wp in m.visited]
    visited_site_ids = np.array(reachable_site_ids, dtype=np.int64)
    visited_x_m = np.array([wp.x_m for wp in reachable_wps], dtype=np.float64)
    visited_y_m = np.array([wp.y_m for wp in reachable_wps], dtype=np.float64)
    visited_z_m = np.array([wp.z_m for wp in reachable_wps], dtype=np.float64)
    # See module docstring: the visited-site habitat covariate is read from
    # the full candidate layout by `site_id`, since ecological truth was
    # generated relative to the candidate (not graph-snapped) site.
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

    # Aggregate one-pass mission log (sum over the pass's battery-tours). The
    # effective speed / sensor quality are payload-determined and identical
    # across tours, so take the first tour's values (0 if nothing was reached).
    if chunks:
        pass_mission_log = UGVMissionLog(
            distance_m=sum(m.log.distance_m for m in chunks),
            travel_time_s=sum(m.log.travel_time_s for m in chunks),
            settling_time_s=sum(m.log.settling_time_s for m in chunks),
            recording_time_s=sum(m.log.recording_time_s for m in chunks),
            energy_wh=sum(m.log.energy_wh for m in chunks),
            energy_reserve_wh=min(m.log.energy_reserve_wh for m in chunks),
            returned_to_base=all(m.log.returned_to_base for m in chunks),
            reserve_violated=any(m.log.reserve_violated for m in chunks),
            waypoints_planned=len(layout),
            waypoints_visited=n_visited,
            waypoints_inaccessible=n_inaccessible,
            inaccessible_site_ids=[int(layout.site_id[i]) for i in remaining_idx],
            effective_speed_ms=chunks[0].log.effective_speed_ms,
            sensor_quality=chunks[0].log.sensor_quality,
        )
    else:
        pass_mission_log = UGVMissionLog(
            distance_m=0.0,
            travel_time_s=0.0,
            settling_time_s=0.0,
            recording_time_s=0.0,
            energy_wh=0.0,
            energy_reserve_wh=0.0,
            returned_to_base=True,
            reserve_violated=False,
            waypoints_planned=len(layout),
            waypoints_visited=0,
            waypoints_inaccessible=n_inaccessible,
            inaccessible_site_ids=[int(layout.site_id[i]) for i in remaining_idx],
            effective_speed_ms=0.0,
            sensor_quality=0.0,
        )

    # Milestone-6 disturbance diagnostics (see module docstring). Unlike the
    # UAV, the UGV has a per-site mechanical settling stage
    # (`cfg_ugv.settling_time_s`), which is passed through to
    # `effective_recording_time_s` as recovery head start. Per-pass recording/
    # effort quantities are scaled by `n_passes`: every reachable site is sampled
    # once per pass (the pass mission log reports one pass's tallies).
    suppression_amplitude = (
        cfg.disturbance.suppression_amplitude if behavioral_suppression_active else 0.0
    )
    nominal_recording_time_s = cfg_ugv.dwell_s * n_visited * n_passes
    effective_recording_time_s_total = n_passes * n_visited * effective_recording_time_s(
        recording_time_s=cfg_ugv.dwell_s,
        settling_time_s=cfg_ugv.settling_time_s,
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
        "travel_time_s": pass_mission_log.travel_time_s * n_passes,
        "settling_time_s": pass_mission_log.settling_time_s * n_passes,
        "recording_time_s": pass_mission_log.recording_time_s * n_passes,
        "energy_wh": pass_mission_log.energy_wh * n_passes,
        "sensor_hours": n_passes * n_visited * cfg_ugv.dwell_s / 3600.0,
        "waypoints_visited": float(n_visited),
        "waypoints_planned": float(len(layout)),
        "waypoints_inaccessible": float(n_inaccessible),
        "effective_speed_ms": pass_mission_log.effective_speed_ms,
        "sensor_quality": pass_mission_log.sensor_quality,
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

    return UGVSurveyResult(
        detection_history=detection_history,
        layout=visited_layout,
        mission=pass_mission_log,
        species_ids=species_ids,
        z_true=z_true_visited,
        psi_true=psi_true_visited,
        n_calls=len(calls),
        n_detections=n_detections,
        operational=operational,
    )


def build_ugv_observation_rows(result: UGVSurveyResult) -> list[dict]:
    """Flatten a :class:`UGVSurveyResult` into occasion-level observation rows.

    One row per ``(species, visited site)`` pair (``K = 1``, see module
    docstring), matching
    :func:`forest_acoustics.simulation.survey.build_observation_rows` and
    :func:`forest_acoustics.simulation.uav_survey.build_uav_observation_rows`'s
    schema exactly (same keys) so every platform's rows can share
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

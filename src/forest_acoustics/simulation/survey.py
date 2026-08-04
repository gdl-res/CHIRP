"""Milestone-2 static-survey orchestration: environment -> ecology -> static
stations -> acoustics, coupled into a :class:`DetectionHistory` plus
occasion-level observation rows.

This module is the integration seam for Milestone 2 ("static reference
pipeline", see ``CLAUDE.md``): every science module it calls
(:mod:`forest_acoustics.environment`, :mod:`forest_acoustics.ecology`,
:mod:`forest_acoustics.platforms`, :mod:`forest_acoustics.acoustics`) is
implemented elsewhere and treated here as a fixed interface. :func:`run_static_survey`
does not implement any new science; it only threads seeded random-number
streams and data records between those modules for one Monte Carlo
replication.

Determinism contract
---------------------
``run_static_survey`` must be called with the *per-replication* child
:class:`~forest_acoustics.simulation.seeds.SeedManager` (i.e. the object
returned by ``SeedManager(master_seed).replication(r)``), not the root
manager. Each named stream is obtained from that child exactly once via
``sm.generator(name)`` and the *same* :class:`numpy.random.Generator`
instance is threaded through every consumer of that stream, in a fixed
order:

- ``"landscape"``: consumed once, inside :func:`~forest_acoustics.environment.build_environment`
  (only if ``env`` is not supplied by the caller).
- ``"routing"``: consumed once, inside :meth:`~forest_acoustics.platforms.StaticNetwork.build`
  (station placement; see that module for why the "routing" stream is
  reused for static siting).
- ``"occurrence"``: obtained once and passed, in order, to
  :func:`~forest_acoustics.ecology.assign_occupancy` and then
  :func:`~forest_acoustics.ecology.place_sources`. Calling
  ``sm.generator("occurrence")`` a second time would return a *second*
  generator that replays the identical underlying draw sequence (see
  :meth:`~forest_acoustics.simulation.seeds.SeedManager.generator`'s
  docstring), which would silently correlate the occupancy and
  source-placement draws -- so exactly one generator instance is created
  and reused for both calls.
- ``"calls"``: obtained once and passed to
  :func:`~forest_acoustics.ecology.generate_calls`.
- ``"sensor"``: obtained once and threaded through every
  :func:`~forest_acoustics.acoustics.observe_calls` invocation, in a fixed
  (occasion, site) iteration order (occasion-major, site-minor -- see
  :func:`_build_detection_array`), so that two calls with identical config
  and seed draw the identical sequence of propagation/detection outcomes.
- ``"classifier"``: obtained once and threaded through every
  :func:`~forest_acoustics.sensors.classifier.apply_classifier` invocation,
  in the same fixed (occasion, site) order as ``"sensor"``. When
  ``cfg.acoustics.classifier`` is ``None`` or ``mode == "perfect"`` (the
  default), :func:`~forest_acoustics.sensors.classifier.apply_classifier`
  never draws from this generator, so the "classifier" stream being
  present or absent from a given replication has no effect on any other
  stream's draws and every pre-Milestone-8 scenario reproduces
  byte-identical output.

Site-based observation mapping (assumption)
--------------------------------------------
:func:`~forest_acoustics.ecology.place_sources` assigns each source a
``site_id`` equal to the station whose home range it was placed around; a
call is attributed to a recording occasion at station ``j`` iff its
source's ``site_id`` equals station ``j``'s ``site_id`` (looked up via each
station's world position for the actual acoustic observation) and its
emission time falls in that occasion's ``[start, start + occasion_length_s)``
window. This means every call is only ever "offered" to the one station it
is nominally associated with, not to every station within acoustic range --
an explicit MVP simplification consistent with
:data:`forest_acoustics.ecology.source.HOME_RANGE_RADIUS_M` being small
relative to typical inter-station spacing. A cross-station "any station
within range can hear any call" model is a natural later extension but is
out of scope for this integration task.

Vertical datum under flat terrain (assumption)
------------------------------------------------
Milestone 2's :func:`~forest_acoustics.environment.build_environment` always
uses flat terrain (:func:`forest_acoustics.environment.flat_terrain`), so
``ground_elevation_m`` is uniformly ``0.0`` everywhere. Consequently station
``z_m`` (``ground_elevation_m_at + mounting_height_m``) and source ``z_m``
(height above local ground) are both already expressed on the same absolute
vertical datum, and :func:`~forest_acoustics.acoustics.observe_calls` (via
:func:`~forest_acoustics.acoustics.distance_3d_m`) can combine them directly
without a separate elevation correction. This composes correctly once a
non-flat terrain option is exercised, since both quantities are always
ground-relative by construction; it is only the *current* Milestone-2
terrain choice that makes the numeric datum trivially shared.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from forest_acoustics.acoustics import observe_calls
from forest_acoustics.config import SpeciesConfig, StaticStationCfg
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
    StaticNetwork,
    data_volume_gb,
    prepare_platform_cfg,
    recording_energy_wh,
)
from forest_acoustics.sensors.classifier import apply_classifier
from forest_acoustics.simulation.records import (
    CallSet,
    DetectionHistory,
    SourcePopulation,
    StationLayout,
)

if TYPE_CHECKING:
    from forest_acoustics.config import RunConfig
    from forest_acoustics.config.models import SensorCfg
    from forest_acoustics.environment import Environment
    from forest_acoustics.platforms.base import RecordingSchedule
    from forest_acoustics.simulation.seeds import SeedManager

__all__ = ["SurveyResult", "build_observation_rows", "run_static_survey"]


@dataclass
class SurveyResult:
    """The complete output of one static-survey Monte Carlo replication.

    Attributes:
        detection_history: the aggregated species x site x occasion
            detection array plus its covariates (see
            :class:`~forest_acoustics.simulation.records.DetectionHistory`).
        layout: the static-station site placements used for this replication.
        schedule: the recording schedule (occasion timing/duty cycle) used
            for this replication.
        species_ids: ordered guild identifiers, length ``S`` (same order as
            ``detection_history.species_ids``).
        z_true: true latent occupancy state, shape ``(S, J)`` bool.
        psi_true: per-guild, per-site occupancy *probability* (as opposed to
            the realized ``z_true``), shape ``(S, J)`` float in ``[0, 1]``.
        n_calls: total number of call events generated in this replication
            (before any detection filtering).
        n_detections: total number of individual call-level acoustic
            detections summed across every station/occasion (i.e. the sum of
            ``DetectionResult.detected`` over every
            :func:`~forest_acoustics.acoustics.observe_calls` invocation --
            *not* the aggregated species x site x occasion count, which can
            be at most 1 per cell).
        operational: operational-metric scalars for this replication (see
            :func:`run_static_survey` for the exact keys).
    """

    detection_history: DetectionHistory
    layout: StationLayout
    schedule: RecordingSchedule
    species_ids: list[str]
    z_true: np.ndarray
    psi_true: np.ndarray
    n_calls: int
    n_detections: int
    operational: dict[str, float]


def _site_id_lookup_by_source(sources: SourcePopulation) -> np.ndarray:
    """Build an array mapping ``source_id -> site_id`` via fancy indexing.

    Does not assume ``source_id`` values are a contiguous ``0..N-1`` range in
    any particular order relative to array position -- only that they are
    non-negative integers -- so it remains correct even if
    :func:`~forest_acoustics.ecology.place_sources`'s internal id-assignment
    order ever changes.
    """
    if len(sources) == 0:
        return np.empty(0, dtype=np.int64)
    size = int(sources.source_id.max()) + 1
    lookup = np.full(size, -1, dtype=np.int64)
    lookup[sources.source_id] = sources.site_id
    return lookup


def _build_detection_array(
    *,
    species: SpeciesConfig,
    layout: StationLayout,
    schedule: RecordingSchedule,
    calls: CallSet,
    call_site_id: np.ndarray,
    sensor: SensorCfg,
    env: Environment,
    cfg: RunConfig,
    g_det: np.random.Generator,
    g_classifier: np.random.Generator,
    station_active_until_s: np.ndarray | None = None,
) -> tuple[np.ndarray, int, float, int]:
    """Compute the ``(S, J, K)`` detection array and total call-level detections.

    Iterates occasions (outer) then sites (inner) -- a fixed order chosen so
    that a single shared ``g_det`` generator produces a reproducible draw
    sequence (see the module docstring's determinism contract). For each
    (occasion, site) pair, calls whose source is associated with that site
    and whose emission time falls in the occasion window are observed
    together via one :func:`~forest_acoustics.acoustics.observe_calls` call;
    (occasion, site) pairs with no eligible calls are skipped entirely
    (``observe_calls`` never touches ``g_det`` for an empty `CallSet`, so
    skipping does not change the draw sequence for later pairs).

    The Milestone-8 classifier stage (:func:`~forest_acoustics.sensors.classifier.apply_classifier`)
    is applied, per (occasion, site) pair, to every acoustically-detected
    call in that pair using the shared ``g_classifier`` generator, in the
    same iteration order. ``n_detections_total`` counts *acoustic*
    detections (``det_result.detected``), unaffected by classification; the
    returned ``y`` array reflects *classified* species labels, so a call
    relabeled by confusion contributes a detection to the relabeled
    species, not the true one, and a call dropped by recall contributes no
    detection at all.
    """
    n_guilds = len(species.guilds)
    n_sites = layout.n_sites
    n_occasions = schedule.n_occasions
    y = np.zeros((n_guilds, n_sites, n_occasions), dtype=np.int64)
    n_detections_total = 0
    loc_error_sum_m = 0.0
    loc_count = 0

    if len(calls) == 0:
        return y, n_detections_total, loc_error_sum_m, loc_count

    for k in range(n_occasions):
        start_s = float(schedule.occasion_start_s[k])
        end_s = start_s + schedule.occasion_length_s
        time_mask = (calls.t_s >= start_s) & (calls.t_s < end_s)
        if not np.any(time_mask):
            continue
        for j in range(n_sites):
            # Station attrition (StaticStationCfg.attrition_rate_per_day): a
            # station lost/failed before this occasion begins records nothing.
            # `station_active_until_s is None` (default) => no attrition, so the
            # draw sequence is byte-identical to prior behavior.
            if station_active_until_s is not None and start_s >= station_active_until_s[j]:
                continue
            site_id_value = int(layout.site_id[j])
            mask = time_mask & (call_site_id == site_id_value)
            if not np.any(mask):
                continue
            subset = calls.select(mask)
            det_result = observe_calls(
                subset,
                float(layout.x_m[j]),
                float(layout.y_m[j]),
                float(layout.z_m[j]),
                sensor,
                env,
                cfg.acoustics,
                g_det,
                t_s=start_s,
            )
            n_detections_total += int(np.count_nonzero(det_result.detected))
            s, c = localization_capability_proxy_sum_count(
                subset.x_m, subset.y_m, det_result.detected,
                float(layout.x_m[j]), float(layout.y_m[j]), sensor.array_size,
            )
            loc_error_sum_m += s
            loc_count += c
            if np.any(det_result.detected):
                classified = apply_classifier(
                    subset.species_index,
                    det_result.detected,
                    cfg.acoustics.classifier,
                    n_species=n_guilds,
                    gen=g_classifier,
                )
                classified_species = classified[classified >= 0]
                if classified_species.size > 0:
                    y[np.unique(classified_species), j, k] = 1

    return y, n_detections_total, loc_error_sum_m, loc_count


def run_static_survey(
    cfg: RunConfig,
    sm: SeedManager,
    *,
    env: Environment | None = None,
) -> SurveyResult:
    """Run the static-station survey pipeline for one Monte Carlo replication.

    Args:
        cfg: a fully resolved :class:`~forest_acoustics.config.RunConfig`
            with ``cfg.community.species_config`` and
            ``cfg.platforms.static.config`` both set to valid YAML paths.
        sm: the *per-replication* :class:`~forest_acoustics.simulation.seeds.SeedManager`
            child (i.e. ``SeedManager(master_seed).replication(r)``) -- see
            the module docstring's determinism contract. Passing the root
            manager would collapse every replication onto the same streams.
        env: an already-built :class:`~forest_acoustics.environment.Environment`
            to reuse instead of building a fresh one from ``sm``'s
            ``"landscape"`` stream. Primarily useful for tests that want to
            hold the landscape fixed across otherwise-independent
            replications; the default (``None``) builds a fresh,
            per-replication environment realization, matching
            CLAUDE.md's "independent random-number streams for landscape
            generation" requirement.

    Returns:
        A :class:`SurveyResult` bundling the detection history, the
        realized layout/schedule, true occupancy state, and operational
        metrics for this replication.
    """
    if env is None:
        env = build_environment(cfg, sm)

    if cfg.community.species_config is None:
        raise ValueError("run_static_survey requires cfg.community.species_config to be set")
    if cfg.platforms.static.config is None:
        raise ValueError("run_static_survey requires cfg.platforms.static.config to be set")

    species = SpeciesConfig.from_yaml(cfg.community.species_config)
    static_cfg = StaticStationCfg.from_yaml(cfg.platforms.static.config)
    static_cfg = prepare_platform_cfg("static", static_cfg, cfg)

    net = StaticNetwork.build(static_cfg, env, sm, cfg.simulation.duration_s)
    layout, schedule, sensor = net.layout, net.schedule, net.sensor

    # Single "occurrence" generator instance, threaded sequentially through
    # both consumers -- see module docstring.
    g_occ = sm.generator("occurrence")
    z_true = assign_occupancy(species, layout.habitat_covariate, g_occ)
    psi_true = np.stack(
        [occupancy_probability(guild, layout.habitat_covariate) for guild in species.guilds]
    )

    sources = place_sources(species, layout, z_true, env, g_occ)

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

    # Animal movement (community.movement_speed_m_per_day): when > 0, sources
    # drift over the window and each call is re-attributed to the nearest station
    # by its drifted position -- a static station only hears a source that
    # wanders within range. Drawn from the "movement" stream; a no-op (and no
    # draw) when speed == 0, so default behavior/determinism is unchanged.
    if cfg.community.movement_speed_m_per_day > 0.0 and len(calls) > 0:
        calls = drift_calls(
            calls, len(sources), cfg.community.movement_speed_m_per_day,
            sm.generator("movement"), env.grid.width_m, env.grid.height_m,
        )
        call_site_id = nearest_site_ids(
            calls.x_m, calls.y_m, layout.x_m, layout.y_m, layout.site_id
        )

    # Station attrition (StaticStationCfg.attrition_rate_per_day): when > 0, draw
    # each station's loss time ~Exponential(rate) over the calendar window from
    # the otherwise-unused "movement" stream (so the "sensor"/"classifier" draw
    # sequences -- and thus default, rate=0 behavior -- are unchanged). Stations
    # whose loss time exceeds the survey duration never fail.
    station_active_until_s: np.ndarray | None = None
    stations_lost = 0
    if static_cfg.attrition_rate_per_day > 0.0:
        rate_per_s = static_cfg.attrition_rate_per_day / 86400.0
        # "propagation" stream is otherwise unused in the static pipeline; the
        # "movement" stream is reserved for the movement model above.
        g_attr = sm.generator("propagation")
        station_active_until_s = g_attr.exponential(scale=1.0 / rate_per_s, size=layout.n_sites)
        stations_lost = int(np.count_nonzero(station_active_until_s < cfg.simulation.duration_s))

    g_det = sm.generator("sensor")
    g_classifier = sm.generator("classifier")
    y, n_detections, loc_error_sum_m, loc_count = _build_detection_array(
        species=species,
        layout=layout,
        schedule=schedule,
        calls=calls,
        call_site_id=call_site_id,
        sensor=sensor,
        env=env,
        cfg=cfg,
        g_det=g_det,
        g_classifier=g_classifier,
        station_active_until_s=station_active_until_s,
    )
    localization_error_m = loc_error_sum_m / loc_count if loc_count > 0 else float("nan")

    species_ids = [guild.id for guild in species.guilds]
    detection_history = DetectionHistory(
        y=y,
        species_ids=species_ids,
        site_id=layout.site_id,
        occasion_time_s=schedule.occasion_start_s,
        z_true=z_true,
        site_habitat_covariate=layout.habitat_covariate,
        guild_vertical_mean_m=np.array([guild.vertical.mean_m for guild in species.guilds]),
    )

    n_sites = layout.n_sites
    total_recording_time_s = schedule.total_recording_time_s()
    operational = {
        "recording_time_s": total_recording_time_s,
        "sensor_hours": n_sites * total_recording_time_s / 3600.0,
        # Network-total energy/data volume: per-station accounting
        # (`platforms.energy`) multiplied by the number of stations, since
        # every station in the network records independently and
        # concurrently. Documented here as the MVP convention for
        # "operational cost of this replication" -- richer per-station
        # breakdowns are available from `layout`/`schedule`/`static_cfg` if a
        # caller needs them.
        "energy_wh": n_sites
        * recording_energy_wh(static_cfg.record_power_w, total_recording_time_s),
        "data_gb": n_sites * data_volume_gb(static_cfg.data_rate_mb_s, total_recording_time_s),
        "n_sites": float(n_sites),
        "n_occasions": float(schedule.n_occasions),
        "stations_lost": float(stations_lost),
        "localization_error_m": localization_error_m,
        "area_m2": float(env.grid.width_m * env.grid.height_m),
    }

    return SurveyResult(
        detection_history=detection_history,
        layout=layout,
        schedule=schedule,
        species_ids=species_ids,
        z_true=z_true,
        psi_true=psi_true,
        n_calls=len(calls),
        n_detections=n_detections,
        operational=operational,
    )


def build_observation_rows(result: SurveyResult) -> list[dict]:
    """Flatten a :class:`SurveyResult` into occasion-level observation rows.

    One row per ``(species, site, occasion)`` triple -- aggregated, not
    one-row-per-call, so the table size is bounded by
    ``S * J * K`` rather than the (potentially much larger) number of raw
    call events, per CLAUDE.md's "Platform observation" guidance to avoid a
    prohibitively large one-row-per-source-platform-pair table.

    Row order is fixed (species outer, then site, then occasion) for
    deterministic output.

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

"""Milestone-1 simulation engine: a trivial, fully deterministic run.

Purpose
-------
This module's only job at Milestone 1 is to prove that
config -> seeds -> IO -> provenance are wired together correctly and that a
run is byte-for-byte reproducible given an identical resolved configuration.
It does **not** implement real environment, ecological, acoustic, or
disturbance physics -- those arrive in later milestones (see CLAUDE.md,
"Implementation milestones"). Every quantity computed here is an explicit
placeholder ("stub"): a synthetic landscape grid and a handful of stub
per-(platform, replication) metrics, all drawn exclusively from the
:class:`~forest_acoustics.simulation.seeds.SeedManager` streams so that no
hidden global randomness or wall-clock dependence leaks into result tables.

Determinism contract
---------------------
``run_simulation`` must produce byte-identical ``replication_metrics.parquet``
and ``aggregated_metrics.parquet`` content across repeated calls with an
identical resolved config (independent of ``output_dir``). This holds
because:

- ``make_run_id`` is a pure function of the resolved config (which already
  embeds ``master_seed``);
- all randomness is drawn from :class:`SeedManager`-derived generators,
  never from :mod:`numpy.random` global state or :mod:`random`;
- no wall-clock timestamp or other non-deterministic value is written into
  any of the parquet tables (the manifest's ``created_utc`` field is the
  one place such a timestamp is permitted, per
  :mod:`forest_acoustics.io.metadata`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

from forest_acoustics.config import (
    RunConfig,
    SpeciesConfig,
    UAVCfg,
    UGVCfg,
    dump_resolved_config,
    resolved_config_dict,
    validate_config,
)
from forest_acoustics.inference import estimate_occupancy_all
from forest_acoustics.io import (
    create_output_tree,
    get_logger,
    simulator_version,
    write_aggregated_metrics,
    write_failures,
    write_manifest,
    write_observations,
    write_replication_metrics,
    write_scenario_table,
    write_software_environment,
)
from forest_acoustics.metrics import compute_ecological_metrics
from forest_acoustics.platforms.base import resolved_policy
from forest_acoustics.simulation.history import (
    support_occupancy_rmse,
    support_richness_recall,
)
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.state import RunState
from forest_acoustics.simulation.survey import (
    SurveyResult,
    build_observation_rows,
    run_static_survey,
)
from forest_acoustics.simulation.survey_v2 import SurveyResultV2, run_survey_v2
from forest_acoustics.simulation.truth import LatentTruth, build_latent_truth
from forest_acoustics.simulation.uav_survey import (
    UAVSurveyResult,
    build_uav_observation_rows,
    run_uav_survey,
)
from forest_acoustics.simulation.ugv_survey import (
    UGVSurveyResult,
    build_ugv_observation_rows,
    run_ugv_survey,
)

#: Fixed platform iteration order. Significant for reproducibility of row
#: ordering in intermediate (pre-sort) construction; the final on-disk row
#: order is additionally stabilized by the sort performed inside the
#: `forest_acoustics.io.results` writers.
_PLATFORM_ORDER: tuple[str, ...] = ("static", "uav", "ugv")

#: Stub metric keys computed per (platform, replication). These are
#: explicit placeholders -- see module docstring -- and are named with a
#: `stub_` prefix (where not already an established descriptive name) so
#: that later milestones cannot mistake them for validated ecological or
#: operational metrics.
_STUB_METRIC_KEYS: tuple[str, ...] = ("mean_landscape", "stub_detection_rate", "stub_n_events")

#: Vertical height (m above local ground) splitting "ground/understory" from
#: "canopy" guilds for the canopy/ground detection-ratio and vertical-guild-bias
#: metrics (math-model PDF eqs 130-131).
_VERTICAL_SPLIT_M: float = 10.0

#: Uniform habitat-covariate grid over canopy cover's natural [0, 1] range,
#: used by the landscape-scale `occupancy_map_rmse` metric to evaluate each
#: platform's fitted occupancy-habitat model across the *whole* covariate range
#: (rewarding sampling breadth), independent of which sites were visited.
_LANDSCAPE_COVARIATE_GRID: np.ndarray = np.linspace(0.0, 1.0, 51)

#: Operational metric keys computed per replication by the Milestone-2
#: static-survey path from the `SurveyResult.operational` tallies.
_STATIC_SURVEY_OPERATIONAL_KEYS: tuple[str, ...] = (
    "recording_time_s",
    "sensor_hours",
    "energy_wh",
    "data_gb",
    "n_sites",
    "n_occasions",
    "stations_lost",
    "localization_error_m",
    "n_calls",
    "n_detections",
)

#: Ecological metric keys returned by
#: :func:`forest_acoustics.metrics.compute_ecological_metrics` and merged into
#: each static-survey replication row. Occupancy estimates come from the
#: single-season MacKenzie model in :mod:`forest_acoustics.inference.occupancy`.
_STATIC_SURVEY_ECOLOGICAL_KEYS: tuple[str, ...] = (
    "observed_richness",
    "true_richness",
    "richness_recall",
    "occupancy_rmse",
    "rare_species_detection_probability",
    "false_absence_rate",
    "canopy_ground_detection_ratio",
    "vertical_guild_bias",
    "habitat_effect_bias",
    "habitat_effect_sign_recovery",
    "occupancy_map_rmse",
)

#: All per-replication metric keys aggregated (per platform) for the
#: Milestone-2 static-survey path.
_STATIC_SURVEY_METRIC_KEYS: tuple[str, ...] = (
    _STATIC_SURVEY_OPERATIONAL_KEYS + _STATIC_SURVEY_ECOLOGICAL_KEYS
)

#: Operational metric keys computed per replication by the Milestone-3
#: UAV-survey path from the `UAVSurveyResult.operational`/`.mission` tallies.
_UAV_SURVEY_OPERATIONAL_KEYS: tuple[str, ...] = (
    "recording_time_s",
    "sensor_hours",
    "energy_wh",
    "distance_m",
    "flight_time_s",
    "waypoints_visited",
    "waypoints_planned",
    "n_sites",
    "n_passes",
    "sorties_per_pass",
    "n_sorties",
    "n_occasions",
    "localization_error_m",
    "n_calls",
    "n_detections",
    "returned_to_base",
    "nominal_recording_time_s",
    "effective_recording_time_s",
    "effective_recording_fraction",
    "suppressed_call_fraction",
    "masking_enabled",
    "behavioral_suppression_enabled",
)

#: Ecological metric keys for the UAV-survey path -- identical set to the
#: static-survey path (same `compute_ecological_metrics` call), named
#: separately here for clarity at the call site.
_UAV_SURVEY_ECOLOGICAL_KEYS: tuple[str, ...] = _STATIC_SURVEY_ECOLOGICAL_KEYS

#: All per-replication metric keys aggregated (per platform) for the
#: Milestone-3 UAV-survey path.
_UAV_SURVEY_METRIC_KEYS: tuple[str, ...] = (
    _UAV_SURVEY_OPERATIONAL_KEYS + _UAV_SURVEY_ECOLOGICAL_KEYS
)

#: Operational metric keys computed per replication by the Milestone-4
#: UGV-survey path from the `UGVSurveyResult.operational`/`.mission` tallies.
_UGV_SURVEY_OPERATIONAL_KEYS: tuple[str, ...] = (
    "recording_time_s",
    "sensor_hours",
    "energy_wh",
    "distance_m",
    "travel_time_s",
    "settling_time_s",
    "waypoints_visited",
    "waypoints_planned",
    "waypoints_inaccessible",
    "effective_speed_ms",
    "sensor_quality",
    "n_sites",
    "n_passes",
    "sorties_per_pass",
    "n_sorties",
    "n_occasions",
    "localization_error_m",
    "n_calls",
    "n_detections",
    "returned_to_base",
    "nominal_recording_time_s",
    "effective_recording_time_s",
    "effective_recording_fraction",
    "suppressed_call_fraction",
    "masking_enabled",
    "behavioral_suppression_enabled",
)

#: Ecological metric keys for the UGV-survey path -- identical set to the
#: static-/UAV-survey paths (same `compute_ecological_metrics` call), named
#: separately here for clarity at the call site.
_UGV_SURVEY_ECOLOGICAL_KEYS: tuple[str, ...] = _STATIC_SURVEY_ECOLOGICAL_KEYS

#: All per-replication metric keys aggregated (per platform) for the
#: Milestone-4 UGV-survey path.
_UGV_SURVEY_METRIC_KEYS: tuple[str, ...] = (
    _UGV_SURVEY_OPERATIONAL_KEYS + _UGV_SURVEY_ECOLOGICAL_KEYS
)

#: Operational keys for the corrected (`science_model_version: v2`) path.
#:
#: A *union* over the three platform adapters rather than a per-platform tuple:
#: the v2 path runs every enabled platform inside one run, so all of them share
#: one replication-metrics schema. Keys a given platform does not report are
#: filled with NaN (see :func:`_v2_replication_row`), which keeps the parquet
#: schema stable across cells that enable different platform sets -- a
#: precondition for the paired cross-platform analysis, where a missing column
#: and a zero must not be confused.
_V2_OPERATIONAL_KEYS: tuple[str, ...] = (
    # Reported by every adapter.
    "n_receivers",
    "n_intervals",
    "n_occasions",
    "n_passes",
    "n_sorties",
    "nominal_recording_time_s",
    "effective_recording_time_s",
    "effective_recording_fraction",
    "suppressed_call_fraction",
    "n_calls_observed",
    "distance_m",
    # Static only.
    "n_stations",
    "stations_lost",
    # Mobile only.
    "sorties_per_pass",
    "waypoints_visited",
    "waypoints_planned",
    "energy_wh",
    "returned_to_base",
    # UAV only.
    "flight_time_s",
    # UGV only.
    "travel_time_s",
    "settling_time_s",
    "waypoints_inaccessible",
    "effective_speed_ms",
    "sensor_quality",
    # An explicitly-labelled proxy, NOT a measured localization accuracy. It is
    # emitted for study but excluded from headline platform-selection claims
    # (corrective plan section 12.2); the analysis layer enforces that.
    "localization_capability_proxy_m",
    # Realized resources and the budget actually enforced (WP4). Reported for
    # every budget type, capped only by the corrected ones.
    "realized_cost",
    "realized_labor_h",
    "realized_calendar_time_s",
    "realized_recorded_audio_h",
    "realized_active_time_h",
    "cost_capital",
    "cost_operation",
    "cost_labor",
    "cost_transport",
    "cost_maintenance",
    "cost_attrition",
    "cost_total",
    "labor_setup_h",
    "labor_deployment_h",
    "labor_supervision_h",
    "labor_service_h",
    "labor_recovery_h",
    "labor_retrieval_h",
    "labor_total_h",
    "requested_effort",
    "realized_effort",
    "budget_cap_value",
    "budget_utilization",
    # The swept platform parameters, as actually applied. A sensitivity sweep
    # has to be able to *show* that its parameter reached the observation
    # model; without these a sweep that silently failed to take effect is
    # indistinguishable from one whose parameter has no effect.
    "realized_dwell_s",
    "realized_settling_time_s",
    "realized_self_noise_hover_db",
    "realized_self_noise_transit_db",
    "realized_self_noise_landed_db",
    "realized_self_noise_recording_db",
    "realized_payload_mass_kg",
    "realized_sensor_quality_gain_per_kg",
    "realized_sensor_self_noise_db",
    "realized_sensor_array_size",
    "realized_sensor_array_gain_db",
    "realized_sensor_gain_db_total",
    "realized_mast_height_m",
    "realized_n_stations",
    "realized_occasions",
    "realized_occasion_length_s",
    "realized_duty_cycle",
    "realized_attrition_rate_per_day",
)

#: Source-centred evaluation keys (`history.source_centred_recall`). Distinct
#: from the receiver-centred ecological metrics: these compare against the
#: shared latent truth directly and are only available to a simulator.
_V2_SOURCE_RECALL_KEYS: tuple[str, ...] = (
    "call_recall",
    "source_recall",
    "species_recall",
    "mean_receivers_per_detected_call",
)

#: Absolute per-stratum detection counts, replacing the `inf`-prone
#: `canopy_ground_detection_ratio` for vertical-composition claims
#: (corrective plan section 4.10). Names track `VERTICAL_STRATUM_EDGES_M`.
_V2_STRATUM_KEYS: tuple[str, ...] = (
    "ground_detection_count",
    "understory_detection_count",
    "mid_canopy_detection_count",
    "high_canopy_detection_count",
)

#: Per-stratum guild outcomes (corrective plan section 13.1). Absolute and
#: recall-based, so a vertical claim rests on which guilds were actually
#: recovered rather than on a ratio between two detection counts.
_V2_STRATUM_GUILD_KEYS: tuple[str, ...] = tuple(
    f"{name}_{suffix}"
    for name in ("ground", "understory", "mid_canopy", "high_canopy")
    for suffix in ("richness_recall", "false_absence_rate")
)

#: Ecological keys for the v2 path: the legacy set plus the cross-platform
#: comparable support-grid occupancy RMSE. `occupancy_rmse` remains but is
#: computed over each platform's *own* sampled site subset and so is not
#: directly comparable across platforms -- see `simulation/history.py`.
_V2_ECOLOGICAL_KEYS: tuple[str, ...] = (
    *_STATIC_SURVEY_ECOLOGICAL_KEYS,
    "support_occupancy_rmse",
    "support_richness_recall",
    "n_calls",
    "n_detections",
)

#: All per-replication metric keys aggregated (per platform) for the v2 path.
_V2_METRIC_KEYS: tuple[str, ...] = (
    _V2_OPERATIONAL_KEYS
    + _V2_ECOLOGICAL_KEYS
    + _V2_SOURCE_RECALL_KEYS
    + _V2_STRATUM_KEYS
    + _V2_STRATUM_GUILD_KEYS
)


def make_run_id(cfg: RunConfig) -> str:
    """Derive a short, stable run identifier from the resolved config.

    The identifier is the first 12 hex characters of the SHA-256 digest of
    the resolved configuration (serialized as sorted-key JSON). Since
    ``master_seed`` is itself a field of the resolved config, the run ID is
    implicitly a function of both the configuration and the seed. No
    timestamp or other non-deterministic input is used, so an identical
    config always yields an identical run ID -- keeping run directories
    reproducible across repeated invocations.
    """
    config_dict = resolved_config_dict(cfg)
    payload = json.dumps(config_dict, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return digest[:12]


def _build_landscape_grid(cfg: RunConfig, seed_manager: SeedManager) -> tuple[int, int, float]:
    """Build a placeholder synthetic environment grid.

    Returns ``(nx, ny, mean_value)``. This is a stand-in for the real
    terrain/canopy/habitat rasters implemented in Milestone 2
    (:mod:`forest_acoustics.environment`); it exists only to demonstrate
    that grid dimensions are derived from ``cfg.environment`` and that grid
    contents are drawn from the injected ``"landscape"`` RNG stream rather
    than any global random state.
    """
    nx = int(cfg.environment.width_m / cfg.environment.resolution_m)
    ny = int(cfg.environment.height_m / cfg.environment.resolution_m)
    grid = seed_manager.generator("landscape").random((ny, nx))
    return nx, ny, float(grid.mean())


def _stub_replication_row(
    *,
    scenario_id: str,
    platform: str,
    platform_index: int,
    replication_id: int,
    child_seed_manager: SeedManager,
    mean_landscape: float,
    budget_type_value: str,
) -> dict[str, object]:
    """Compute one stub replication-metric row.

    All values are placeholders (see module docstring) but are fully
    deterministic functions of ``(platform, replication_id, master_seed)``:
    the underlying draws come only from ``child_seed_manager``'s "calls" and
    "sensor" streams, and ``platform_index`` (the platform's fixed position
    in :data:`_PLATFORM_ORDER`) is mixed in analytically so that the three
    platforms do not collapse onto identical stub metrics for a shared
    replication index.
    """
    calls_gen = child_seed_manager.generator("calls")
    sensor_gen = child_seed_manager.generator("sensor")

    stub_n_events = int(calls_gen.poisson(lam=5.0 + platform_index))
    raw_rate = float(sensor_gen.random())
    # Deterministic, analytic (non-random) platform-dependent perturbation so
    # that otherwise-identical underlying draws still differ by platform.
    stub_detection_rate = min(1.0, raw_rate * (0.8 + 0.1 * platform_index))

    return {
        "scenario_id": scenario_id,
        "replication_id": replication_id,
        "seed": child_seed_manager.replication_seed(),
        "platform": platform,
        "policy": "none",
        "budget_type": budget_type_value,
        "simulator_version": simulator_version(),
        "status": "completed",
        "mean_landscape": mean_landscape,
        "stub_detection_rate": stub_detection_rate,
        "stub_n_events": stub_n_events,
    }


def _aggregate_by_platform(
    replication_rows: list[dict[str, object]],
    *,
    scenario_id: str,
    budget_type_value: str,
    metric_keys: tuple[str, ...] = _STUB_METRIC_KEYS,
    platform_order: tuple[str, ...] = _PLATFORM_ORDER,
) -> list[dict[str, object]]:
    """Mean-aggregate ``metric_keys`` across replications, per platform.

    Shared by both the Milestone-1 stub path (default ``metric_keys``,
    ``platform_order``) and the Milestone-2 static-survey path (which passes
    :data:`_STATIC_SURVEY_METRIC_KEYS` and ``("static",)``).
    """
    by_platform: dict[str, list[dict[str, object]]] = {}
    for row in replication_rows:
        platform = str(row["platform"])
        by_platform.setdefault(platform, []).append(row)

    aggregated_rows: list[dict[str, object]] = []
    for platform in platform_order:
        rows = by_platform.get(platform)
        if not rows:
            continue
        aggregated_row: dict[str, object] = {
            "scenario_id": scenario_id,
            "replication_id": None,
            "seed": None,
            "platform": platform,
            "policy": "none",
            "budget_type": budget_type_value,
            "simulator_version": simulator_version(),
            "status": "aggregated",
        }
        for key in metric_keys:
            aggregated_row[key] = mean(float(row[key]) for row in rows)  # type: ignore[arg-type]
        aggregated_rows.append(aggregated_row)
    return aggregated_rows


def _uses_static_survey(cfg: RunConfig) -> bool:
    """Whether ``cfg`` is fully wired for the Milestone-2 static-survey path.

    ``True`` iff the static platform is enabled *and* both
    ``community.species_config`` and ``platforms.static.config`` are set
    (non-``None``) -- i.e. there is a species community and a static-station
    network configuration to actually run. Otherwise `run_simulation` falls
    back to the Milestone-1 stub path unchanged, so that
    `configs/experiments/smoke.yaml` (which enables all three platforms but
    sets neither config path) continues to behave exactly as before.
    """
    return (
        cfg.platforms.static.enabled
        and cfg.community.species_config is not None
        and cfg.platforms.static.config is not None
    )


def _static_survey_replication_row(
    *,
    scenario_id: str,
    replication_id: int,
    child_seed_manager: SeedManager,
    budget_type_value: str,
    result: SurveyResult,
    species: SpeciesConfig,
) -> dict[str, object]:
    """Build one replication-metrics row from a static-survey `SurveyResult`.

    Operational tallies come from ``result.operational``. Ecological metrics
    come from :func:`forest_acoustics.metrics.compute_ecological_metrics`,
    which needs, in addition to the ``DetectionHistory``:

    - estimated per-site occupancy ``psi_hat`` and the estimated habitat-effect
      coefficient, obtained by fitting the single-season occupancy model
      (:func:`forest_acoustics.inference.estimate_occupancy_all`) to the
      observed detection history;
    - the *true* per-site occupancy probabilities (``result.psi_true``) and the
      *true* habitat coefficients + rarity flags, read from the generating
      ``species`` config (the true generative parameters, not the realized
      draws).

    This is where imperfect detection is turned into the ecological error
    signals (occupancy RMSE, vertical-guild bias, habitat-effect recovery)
    that the platform comparison ultimately rests on.
    """
    dh = result.detection_history

    estimates = estimate_occupancy_all(dh)
    psi_hat_sj = np.stack([e.psi_hat for e in estimates])
    estimated_habitat_coef = np.array([e.habitat_coef for e in estimates], dtype=float)
    true_habitat_coef = np.array([g.occupancy.habitat_coef for g in species.guilds], dtype=float)
    estimated_intercept = np.array([e.intercept for e in estimates], dtype=float)
    true_intercept = np.array([g.occupancy.intercept_logit for g in species.guilds], dtype=float)
    rare_mask = np.array([g.rare for g in species.guilds], dtype=bool)

    ecological = compute_ecological_metrics(
        dh,
        psi_hat_sj,
        result.psi_true,
        estimated_habitat_coef,
        true_habitat_coef,
        rare_mask,
        split_m=_VERTICAL_SPLIT_M,
        estimated_intercept=estimated_intercept,
        true_intercept=true_intercept,
        landscape_covariate=_LANDSCAPE_COVARIATE_GRID,
    )

    row: dict[str, object] = {
        "scenario_id": scenario_id,
        "replication_id": replication_id,
        "seed": child_seed_manager.replication_seed(),
        "platform": "static",
        "policy": "none",
        "budget_type": budget_type_value,
        "simulator_version": simulator_version(),
        "status": "completed",
        "recording_time_s": result.operational["recording_time_s"],
        "sensor_hours": result.operational["sensor_hours"],
        "energy_wh": result.operational["energy_wh"],
        "data_gb": result.operational["data_gb"],
        "n_sites": result.operational["n_sites"],
        "n_occasions": result.operational["n_occasions"],
        "stations_lost": result.operational["stations_lost"],
        "localization_error_m": result.operational["localization_error_m"],
        "n_calls": result.n_calls,
        "n_detections": result.n_detections,
    }
    row.update(ecological)
    return row


def _run_static_survey_replications(
    state: RunState,
    seed_manager: SeedManager,
    budget_type_value: str,
) -> tuple[list[dict[str, object]], list[dict]]:
    """Run the Milestone-2 static-survey pipeline for every replication.

    Returns ``(replication_rows, observation_rows)``. ``observation_rows``
    (occasion-level rows for `observations.parquet`, see
    :func:`~forest_acoustics.simulation.survey.build_observation_rows`) are
    taken from replication ``0`` only: writing every replication's
    occasion-level table would multiply `observations.parquet`'s size by
    ``replications`` for data that is otherwise fully summarized by
    `replication_metrics.parquet`'s per-replication richness/operational
    columns. This is a documented MVP choice, not a hidden truncation --
    replication ``0`` is deterministic given the run's ``master_seed``, so
    the emitted table is itself fully reproducible.
    """
    # The species/community config is a required input for the static-survey
    # path (guaranteed non-None by `_uses_static_survey`); load it once and
    # reuse across replications to source the true generative parameters
    # (habitat coefficients, rarity) used by the ecological metrics.
    assert state.config.community.species_config is not None
    species = SpeciesConfig.from_yaml(state.config.community.species_config)

    replication_rows: list[dict[str, object]] = []
    observation_rows: list[dict] = []
    for replication_id in range(state.config.simulation.replications):
        child_seed_manager = seed_manager.replication(replication_id)
        result = run_static_survey(state.config, child_seed_manager)
        replication_rows.append(
            _static_survey_replication_row(
                scenario_id=state.scenario_id,
                replication_id=replication_id,
                child_seed_manager=child_seed_manager,
                budget_type_value=budget_type_value,
                result=result,
                species=species,
            )
        )
        if replication_id == 0:
            observation_rows = build_observation_rows(result)
    return replication_rows, observation_rows


def _uses_uav_survey(cfg: RunConfig) -> bool:
    """Whether ``cfg`` is fully wired for the Milestone-3 UAV-survey path.

    ``True`` iff the UAV platform is enabled *and* both
    ``community.species_config`` and ``platforms.uav.config`` are set
    (non-``None``) *and* the static-survey path (:func:`_uses_static_survey`)
    does not already apply. Static takes precedence over UAV: combined
    multi-platform dispatch (running both pipelines and merging their
    outputs into one set of result tables) is a later milestone, not this
    one, so a config that happens to have both platforms fully wired still
    resolves unambiguously to the static path, matching the Milestone-2
    dispatch's existing behavior unchanged.
    """
    return (
        cfg.platforms.uav.enabled
        and cfg.community.species_config is not None
        and cfg.platforms.uav.config is not None
        and not _uses_static_survey(cfg)
    )


def _uav_survey_replication_row(
    *,
    scenario_id: str,
    replication_id: int,
    child_seed_manager: SeedManager,
    budget_type_value: str,
    result: UAVSurveyResult,
    species: SpeciesConfig,
    route_policy: str,
) -> dict[str, object]:
    """Build one replication-metrics row from a UAV-survey `UAVSurveyResult`.

    Structurally identical to :func:`_static_survey_replication_row`:
    operational tallies come from ``result.operational``/``result.mission``,
    and ecological metrics come from the same
    :func:`forest_acoustics.metrics.compute_ecological_metrics` call fed by
    the single-season occupancy fit (see
    :mod:`forest_acoustics.simulation.uav_survey`'s module docstring for why
    the UAV path's ``K = 1`` history makes that fit weakly identified --
    expected, not special-cased here).
    """
    dh = result.detection_history

    estimates = estimate_occupancy_all(dh)
    psi_hat_sj = np.stack([e.psi_hat for e in estimates])
    estimated_habitat_coef = np.array([e.habitat_coef for e in estimates], dtype=float)
    true_habitat_coef = np.array([g.occupancy.habitat_coef for g in species.guilds], dtype=float)
    estimated_intercept = np.array([e.intercept for e in estimates], dtype=float)
    true_intercept = np.array([g.occupancy.intercept_logit for g in species.guilds], dtype=float)
    rare_mask = np.array([g.rare for g in species.guilds], dtype=bool)

    ecological = compute_ecological_metrics(
        dh,
        psi_hat_sj,
        result.psi_true,
        estimated_habitat_coef,
        true_habitat_coef,
        rare_mask,
        split_m=_VERTICAL_SPLIT_M,
        estimated_intercept=estimated_intercept,
        true_intercept=true_intercept,
        landscape_covariate=_LANDSCAPE_COVARIATE_GRID,
    )

    row: dict[str, object] = {
        "scenario_id": scenario_id,
        "replication_id": replication_id,
        "seed": child_seed_manager.replication_seed(),
        "platform": "uav",
        "policy": route_policy,
        "budget_type": budget_type_value,
        "simulator_version": simulator_version(),
        "status": "completed",
        "recording_time_s": result.operational["recording_time_s"],
        "sensor_hours": result.operational["sensor_hours"],
        "energy_wh": result.operational["energy_wh"],
        "distance_m": result.operational["distance_m"],
        "flight_time_s": result.operational["flight_time_s"],
        "waypoints_visited": result.mission.waypoints_visited,
        "waypoints_planned": result.mission.waypoints_planned,
        "n_sites": result.operational["n_sites"],
        "n_passes": result.operational["n_passes"],
        "sorties_per_pass": result.operational["sorties_per_pass"],
        "n_sorties": result.operational["n_sorties"],
        "n_occasions": result.operational["n_occasions"],
        "localization_error_m": result.operational["localization_error_m"],
        "n_calls": result.n_calls,
        "n_detections": result.n_detections,
        "returned_to_base": result.mission.returned_to_base,
        "nominal_recording_time_s": result.operational["nominal_recording_time_s"],
        "effective_recording_time_s": result.operational["effective_recording_time_s"],
        "effective_recording_fraction": result.operational["effective_recording_fraction"],
        "suppressed_call_fraction": result.operational["suppressed_call_fraction"],
        "masking_enabled": result.operational["masking_enabled"],
        "behavioral_suppression_enabled": result.operational["behavioral_suppression_enabled"],
    }
    row.update(ecological)
    return row


def _run_uav_survey_replications(
    state: RunState,
    seed_manager: SeedManager,
    budget_type_value: str,
) -> tuple[list[dict[str, object]], list[dict]]:
    """Run the Milestone-3 UAV-survey pipeline for every replication.

    Returns ``(replication_rows, observation_rows)``, mirroring
    :func:`_run_static_survey_replications` -- ``observation_rows`` are
    taken from replication ``0`` only (same documented MVP rationale).
    """
    assert state.config.community.species_config is not None
    assert state.config.platforms.uav.config is not None
    species = SpeciesConfig.from_yaml(state.config.community.species_config)
    uav_cfg = UAVCfg.from_yaml(state.config.platforms.uav.config)

    replication_rows: list[dict[str, object]] = []
    observation_rows: list[dict] = []
    for replication_id in range(state.config.simulation.replications):
        child_seed_manager = seed_manager.replication(replication_id)
        result = run_uav_survey(state.config, child_seed_manager)
        replication_rows.append(
            _uav_survey_replication_row(
                scenario_id=state.scenario_id,
                replication_id=replication_id,
                child_seed_manager=child_seed_manager,
                budget_type_value=budget_type_value,
                result=result,
                species=species,
                route_policy=uav_cfg.route_policy,
            )
        )
        if replication_id == 0:
            observation_rows = build_uav_observation_rows(result)
    return replication_rows, observation_rows


def _uses_ugv_survey(cfg: RunConfig) -> bool:
    """Whether ``cfg`` is fully wired for the Milestone-4 UGV-survey path.

    ``True`` iff the UGV platform is enabled *and* both
    ``community.species_config`` and ``platforms.ugv.config`` are set
    (non-``None``) *and* neither the static- nor the UAV-survey path
    (:func:`_uses_static_survey`, :func:`_uses_uav_survey`) already applies.
    Dispatch precedence is static -> uav -> ugv -> stub: combined
    multi-platform dispatch is a later milestone, not this one, so a config
    that happens to have several platforms fully wired still resolves
    unambiguously, matching the existing Milestone-2/3 dispatch behavior
    unchanged.
    """
    return (
        cfg.platforms.ugv.enabled
        and cfg.community.species_config is not None
        and cfg.platforms.ugv.config is not None
        and not _uses_static_survey(cfg)
        and not _uses_uav_survey(cfg)
    )


def _ugv_survey_replication_row(
    *,
    scenario_id: str,
    replication_id: int,
    child_seed_manager: SeedManager,
    budget_type_value: str,
    result: UGVSurveyResult,
    species: SpeciesConfig,
    route_policy: str,
) -> dict[str, object]:
    """Build one replication-metrics row from a UGV-survey `UGVSurveyResult`.

    Structurally identical to :func:`_uav_survey_replication_row`:
    operational tallies come from ``result.operational``, and ecological
    metrics come from the same
    :func:`forest_acoustics.metrics.compute_ecological_metrics` call fed by
    the single-season occupancy fit (see
    :mod:`forest_acoustics.simulation.ugv_survey`'s module docstring for why
    the UGV path's ``K = 1`` history makes that fit weakly identified --
    expected, not special-cased here).
    """
    dh = result.detection_history

    estimates = estimate_occupancy_all(dh)
    psi_hat_sj = np.stack([e.psi_hat for e in estimates])
    estimated_habitat_coef = np.array([e.habitat_coef for e in estimates], dtype=float)
    true_habitat_coef = np.array([g.occupancy.habitat_coef for g in species.guilds], dtype=float)
    estimated_intercept = np.array([e.intercept for e in estimates], dtype=float)
    true_intercept = np.array([g.occupancy.intercept_logit for g in species.guilds], dtype=float)
    rare_mask = np.array([g.rare for g in species.guilds], dtype=bool)

    ecological = compute_ecological_metrics(
        dh,
        psi_hat_sj,
        result.psi_true,
        estimated_habitat_coef,
        true_habitat_coef,
        rare_mask,
        split_m=_VERTICAL_SPLIT_M,
        estimated_intercept=estimated_intercept,
        true_intercept=true_intercept,
        landscape_covariate=_LANDSCAPE_COVARIATE_GRID,
    )

    row: dict[str, object] = {
        "scenario_id": scenario_id,
        "replication_id": replication_id,
        "seed": child_seed_manager.replication_seed(),
        "platform": "ugv",
        "policy": route_policy,
        "budget_type": budget_type_value,
        "simulator_version": simulator_version(),
        "status": "completed",
        "recording_time_s": result.operational["recording_time_s"],
        "sensor_hours": result.operational["sensor_hours"],
        "energy_wh": result.operational["energy_wh"],
        "distance_m": result.operational["distance_m"],
        "travel_time_s": result.operational["travel_time_s"],
        "settling_time_s": result.operational["settling_time_s"],
        "waypoints_visited": result.mission.waypoints_visited,
        "waypoints_planned": result.mission.waypoints_planned,
        "waypoints_inaccessible": result.mission.waypoints_inaccessible,
        "effective_speed_ms": result.operational["effective_speed_ms"],
        "sensor_quality": result.operational["sensor_quality"],
        "n_sites": result.operational["n_sites"],
        "n_passes": result.operational["n_passes"],
        "sorties_per_pass": result.operational["sorties_per_pass"],
        "n_sorties": result.operational["n_sorties"],
        "n_occasions": result.operational["n_occasions"],
        "localization_error_m": result.operational["localization_error_m"],
        "n_calls": result.n_calls,
        "n_detections": result.n_detections,
        "returned_to_base": result.mission.returned_to_base,
        "nominal_recording_time_s": result.operational["nominal_recording_time_s"],
        "effective_recording_time_s": result.operational["effective_recording_time_s"],
        "effective_recording_fraction": result.operational["effective_recording_fraction"],
        "suppressed_call_fraction": result.operational["suppressed_call_fraction"],
        "masking_enabled": result.operational["masking_enabled"],
        "behavioral_suppression_enabled": result.operational["behavioral_suppression_enabled"],
    }
    row.update(ecological)
    return row


def _run_ugv_survey_replications(
    state: RunState,
    seed_manager: SeedManager,
    budget_type_value: str,
) -> tuple[list[dict[str, object]], list[dict]]:
    """Run the Milestone-4 UGV-survey pipeline for every replication.

    Returns ``(replication_rows, observation_rows)``, mirroring
    :func:`_run_uav_survey_replications` -- ``observation_rows`` are taken
    from replication ``0`` only (same documented MVP rationale).
    """
    assert state.config.community.species_config is not None
    assert state.config.platforms.ugv.config is not None
    species = SpeciesConfig.from_yaml(state.config.community.species_config)
    ugv_cfg = UGVCfg.from_yaml(state.config.platforms.ugv.config)

    replication_rows: list[dict[str, object]] = []
    observation_rows: list[dict] = []
    for replication_id in range(state.config.simulation.replications):
        child_seed_manager = seed_manager.replication(replication_id)
        result = run_ugv_survey(state.config, child_seed_manager)
        replication_rows.append(
            _ugv_survey_replication_row(
                scenario_id=state.scenario_id,
                replication_id=replication_id,
                child_seed_manager=child_seed_manager,
                budget_type_value=budget_type_value,
                result=result,
                species=species,
                route_policy=ugv_cfg.route_policy,
            )
        )
        if replication_id == 0:
            observation_rows = build_ugv_observation_rows(result)
    return replication_rows, observation_rows


def _uses_v2_survey(cfg: RunConfig) -> bool:
    """Whether ``cfg`` selects the corrected (shared-truth) survey pipeline.

    Opt-in and checked *before* the three legacy dispatches, so that
    ``science_model_version: "v2"`` overrides them rather than competing with
    them. Every existing manifest omits the field (it defaults to
    ``"legacy_v1"``) and therefore keeps its exact previous dispatch.
    """
    return (
        cfg.experiment.science_model_version == "v2" and cfg.community.species_config is not None
    )


def _v2_replication_row(
    *,
    scenario_id: str,
    replication_id: int,
    child_seed_manager: SeedManager,
    budget_type_value: str,
    result: SurveyResultV2,
    truth: LatentTruth,
    species: SpeciesConfig,
    cfg: RunConfig,
) -> dict[str, object]:
    """Build one replication-metrics row from a corrected `SurveyResultV2`.

    Differs from the three legacy row builders in three ways that matter for
    the paired analysis:

    - ``truth_id`` is recorded, so that pairing across platforms is *verifiable*
      in the outputs rather than assumed from equal seeds;
    - ``psi_true`` is sliced to the platform's own sampled cells to match the
      detection history's ``J`` axis, while ``support_occupancy_rmse`` evaluates
      the same fitted model over the *whole* support and is therefore the
      cross-platform comparable occupancy error;
    - absolute per-stratum detection counts are emitted instead of relying on
      the ``inf``-prone canopy/ground ratio.
    """
    dh = result.detection_history

    estimates = estimate_occupancy_all(dh)
    psi_hat_sj = np.stack([e.psi_hat for e in estimates])
    estimated_habitat_coef = np.array([e.habitat_coef for e in estimates], dtype=float)
    true_habitat_coef = np.array([g.occupancy.habitat_coef for g in species.guilds], dtype=float)
    estimated_intercept = np.array([e.intercept for e in estimates], dtype=float)
    true_intercept = np.array([g.occupancy.intercept_logit for g in species.guilds], dtype=float)
    rare_mask = np.array([g.rare for g in species.guilds], dtype=bool)

    # The history's J axis is this platform's sampled subset of support cells;
    # psi_true must be sliced to match rather than compared across mismatched
    # axes.
    psi_true_sampled = (
        result.psi_true[:, dh.site_id] if dh.site_id.size else result.psi_true[:, :0]
    )

    ecological = compute_ecological_metrics(
        dh,
        psi_hat_sj,
        psi_true_sampled,
        estimated_habitat_coef,
        true_habitat_coef,
        rare_mask,
        split_m=_VERTICAL_SPLIT_M,
        estimated_intercept=estimated_intercept,
        true_intercept=true_intercept,
        landscape_covariate=_LANDSCAPE_COVARIATE_GRID,
    )

    # Project each guild's fitted occupancy-habitat model onto the full support
    # so that every platform's error is measured over the same landscape.
    support_covariate = truth.ecological_support.habitat_covariate
    # Clipped like `inference.occupancy._sigmoid`: an unidentified guild can fit
    # an arbitrarily large coefficient, and the saturated probability is the
    # intended value there -- not an overflow warning.
    logits = np.clip(
        estimated_intercept[:, None]
        + estimated_habitat_coef[:, None] * support_covariate[None, :],
        -500.0,
        500.0,
    )
    psi_hat_support = 1.0 / (1.0 + np.exp(-logits))

    row: dict[str, object] = {
        "scenario_id": scenario_id,
        "replication_id": replication_id,
        "seed": child_seed_manager.replication_seed(),
        "platform": result.platform,
        "policy": resolved_policy(cfg, result.platform),
        "budget_type": budget_type_value,
        "simulator_version": simulator_version(),
        "status": "infeasible" if result.infeasible_reason else "completed",
        # Provenance for the corrected schema (corrective plan section 19).
        "science_model_version": "v2",
        "truth_id": result.truth_id,
        "disturbance_model": cfg.disturbance.model,
        # The attenuation the run actually used. A scenario-level parameter
        # rather than a platform-operational one, so it is recorded here and
        # not through `_V2_OPERATIONAL_KEYS`. Reported for the same reason as
        # the `realized_*` platform parameters: a sweep that never reached the
        # propagation model is indistinguishable from one with no effect.
        "realized_veg_attenuation_db_per_m": float(cfg.acoustics.veg_attenuation_db_per_m),
        "infeasible_reason": result.infeasible_reason or "",
        "n_calls": float(result.n_calls),
        "n_detections": float(result.n_detections),
        "support_occupancy_rmse": support_occupancy_rmse(psi_hat_support, truth),
        "support_richness_recall": support_richness_recall(result.detection_history, truth),
    }

    # Union schema: a key this platform's adapter does not report is NaN, never
    # silently zero.
    for key in _V2_OPERATIONAL_KEYS:
        row[key] = float(result.operational.get(key, float("nan")))

    for key, value in zip(_V2_STRATUM_KEYS, result.stratum_detection_counts, strict=True):
        row[key] = float(value)

    for key in _V2_SOURCE_RECALL_KEYS:
        row[key] = float(result.source_recall[key])

    for key in _V2_STRATUM_GUILD_KEYS:
        row[key] = float(result.stratum_metrics.get(key, float("nan")))

    row.update(ecological)
    return row


def _run_v2_replications(
    state: RunState,
    seed_manager: SeedManager,
    budget_type_value: str,
) -> list[dict[str, object]]:
    """Run the corrected pipeline for every replication and enabled platform.

    The replication loop is *outer* and the platform loop *inner*, so that one
    :class:`~forest_acoustics.simulation.truth.LatentTruth` is built once and
    observed by each platform in turn. That ordering is the whole point of the
    corrective pass: it is what makes the cross-platform differences paired
    (same animals, same calls, same landscape) rather than confounded with
    three independent ecological realizations.
    """
    cfg = state.config
    assert cfg.community.species_config is not None
    species = SpeciesConfig.from_yaml(cfg.community.species_config)

    replication_rows: list[dict[str, object]] = []
    for replication_id in range(cfg.simulation.replications):
        child_seed_manager = seed_manager.replication(replication_id)
        truth = build_latent_truth(cfg, child_seed_manager)

        for platform in state.enabled_platforms:
            result = run_survey_v2(cfg, child_seed_manager, platform, truth=truth)
            replication_rows.append(
                _v2_replication_row(
                    scenario_id=state.scenario_id,
                    replication_id=replication_id,
                    child_seed_manager=child_seed_manager,
                    budget_type_value=budget_type_value,
                    result=result,
                    truth=truth,
                    species=species,
                    cfg=cfg,
                )
            )
    return replication_rows


def run_simulation(cfg: RunConfig, output_dir: str | Path | None = None) -> Path:
    """Run one `forest_acoustics` simulation and write the standard output tree.

    Validates ``cfg`` and writes the standard provenance artifacts (resolved
    config, software environment, manifest) unconditionally. The scientific
    computation then dispatches on :func:`_uses_static_survey`,
    :func:`_uses_uav_survey`, and :func:`_uses_ugv_survey`, in that order:

    - if the static platform is enabled with both a species-community
      config and a static-station config set, runs the Milestone-2
      static-survey pipeline (:func:`~forest_acoustics.simulation.survey.run_static_survey`)
      once per replication, writing real operational and richness metrics
      plus an occasion-level `observations.parquet` table;
    - otherwise, if the UAV platform is enabled with both a species-community
      config and a UAV config set, runs the Milestone-3 UAV-survey pipeline
      (:func:`~forest_acoustics.simulation.uav_survey.run_uav_survey`) once
      per replication, writing the same shape of operational/richness
      metrics and occasion-level `observations.parquet` table (platform
      ``"uav"``);
    - otherwise, if the UGV platform is enabled with both a species-community
      config and a UGV config set, runs the Milestone-4 UGV-survey pipeline
      (:func:`~forest_acoustics.simulation.ugv_survey.run_ugv_survey`) once
      per replication, writing the same shape of operational/richness
      metrics and occasion-level `observations.parquet` table (platform
      ``"ugv"``);
    - otherwise, falls back unchanged to the Milestone-1 stub path: a
      placeholder synthetic landscape grid and stub per-(platform,
      replication) metrics drawn from :class:`SeedManager`-derived
      generators, with no `observations.parquet` written (there is no real
      per-occasion observation data to report in the stub path).

    All four paths write the standard result tables (`replication_metrics`,
    `aggregated_metrics`, `scenario_table`, `failures`).

    Args:
        cfg: a fully resolved, already-validated-or-validatable
            :class:`RunConfig`.
        output_dir: destination directory for this run's outputs. If
            ``None``, defaults to ``cfg.experiment.output_dir / make_run_id(cfg)``.

    Returns:
        The output directory path (as a :class:`Path`).
    """
    validate_config(cfg)

    run_id = make_run_id(cfg)
    if output_dir is None:
        output_dir = Path(cfg.experiment.output_dir) / run_id
    output_dir = Path(output_dir)

    scenario_id = run_id
    enabled_platforms = tuple(p for p in _PLATFORM_ORDER if getattr(cfg.platforms, p).enabled)
    state = RunState(
        run_id=run_id,
        output_dir=output_dir,
        config=cfg,
        scenario_id=scenario_id,
        enabled_platforms=enabled_platforms,
    )

    logger = get_logger("forest_acoustics.engine")
    logger.info(
        "starting run run_id=%s scenario_id=%s output_dir=%s platforms=%s",
        state.run_id,
        state.scenario_id,
        state.output_dir,
        state.enabled_platforms,
    )

    create_output_tree(state.output_dir)
    dump_resolved_config(state.config, state.output_dir / "resolved_config.yaml")
    write_software_environment(state.output_dir)

    seed_manager = SeedManager(state.config.simulation.master_seed)
    budget_type_value = state.config.experiment.budget_type.value

    if _uses_v2_survey(state.config):
        replication_rows = _run_v2_replications(state, seed_manager, budget_type_value)
        write_replication_metrics(replication_rows, state.output_dir)

        aggregated_rows = _aggregate_by_platform(
            replication_rows,
            scenario_id=state.scenario_id,
            budget_type_value=budget_type_value,
            metric_keys=_V2_METRIC_KEYS,
            platform_order=state.enabled_platforms,
        )
        write_aggregated_metrics(aggregated_rows, state.output_dir)

        env_cfg = state.config.environment
        grid_nx = int(round(env_cfg.width_m / env_cfg.resolution_m))
        grid_ny = int(round(env_cfg.height_m / env_cfg.resolution_m))
        scenario_rows: list[dict[str, object]] = [
            {
                "scenario_id": state.scenario_id,
                "replication_id": None,
                "seed": None,
                "platform": platform,
                "policy": resolved_policy(state.config, platform),
                "budget_type": budget_type_value,
                "simulator_version": simulator_version(),
                "status": "completed",
                "science_model_version": "v2",
                "priority": state.config.experiment.priority,
                "n_platforms": len(state.enabled_platforms),
                "replications": state.config.simulation.replications,
                "grid_nx": grid_nx,
                "grid_ny": grid_ny,
            }
            for platform in state.enabled_platforms
        ]
        write_scenario_table(scenario_rows, state.output_dir)
    elif _uses_static_survey(state.config):
        replication_rows, observation_rows = _run_static_survey_replications(
            state, seed_manager, budget_type_value
        )
        write_replication_metrics(replication_rows, state.output_dir)
        write_observations(observation_rows, state.output_dir)

        aggregated_rows = _aggregate_by_platform(
            replication_rows,
            scenario_id=state.scenario_id,
            budget_type_value=budget_type_value,
            metric_keys=_STATIC_SURVEY_METRIC_KEYS,
            platform_order=("static",),
        )
        write_aggregated_metrics(aggregated_rows, state.output_dir)

        env_cfg = state.config.environment
        grid_nx = int(round(env_cfg.width_m / env_cfg.resolution_m))
        grid_ny = int(round(env_cfg.height_m / env_cfg.resolution_m))
        scenario_row: dict[str, object] = {
            "scenario_id": state.scenario_id,
            "replication_id": None,
            "seed": None,
            "platform": "static",
            "policy": "none",
            "budget_type": budget_type_value,
            "simulator_version": simulator_version(),
            "status": "completed",
            "priority": state.config.experiment.priority,
            "n_platforms": 1,
            "replications": state.config.simulation.replications,
            "grid_nx": grid_nx,
            "grid_ny": grid_ny,
        }
        write_scenario_table([scenario_row], state.output_dir)
    elif _uses_uav_survey(state.config):
        replication_rows, observation_rows = _run_uav_survey_replications(
            state, seed_manager, budget_type_value
        )
        write_replication_metrics(replication_rows, state.output_dir)
        write_observations(observation_rows, state.output_dir)

        aggregated_rows = _aggregate_by_platform(
            replication_rows,
            scenario_id=state.scenario_id,
            budget_type_value=budget_type_value,
            metric_keys=_UAV_SURVEY_METRIC_KEYS,
            platform_order=("uav",),
        )
        write_aggregated_metrics(aggregated_rows, state.output_dir)

        env_cfg = state.config.environment
        grid_nx = int(round(env_cfg.width_m / env_cfg.resolution_m))
        grid_ny = int(round(env_cfg.height_m / env_cfg.resolution_m))
        scenario_row = {
            "scenario_id": state.scenario_id,
            "replication_id": None,
            "seed": None,
            "platform": "uav",
            "policy": "none",
            "budget_type": budget_type_value,
            "simulator_version": simulator_version(),
            "status": "completed",
            "priority": state.config.experiment.priority,
            "n_platforms": 1,
            "replications": state.config.simulation.replications,
            "grid_nx": grid_nx,
            "grid_ny": grid_ny,
        }
        write_scenario_table([scenario_row], state.output_dir)
    elif _uses_ugv_survey(state.config):
        replication_rows, observation_rows = _run_ugv_survey_replications(
            state, seed_manager, budget_type_value
        )
        write_replication_metrics(replication_rows, state.output_dir)
        write_observations(observation_rows, state.output_dir)

        aggregated_rows = _aggregate_by_platform(
            replication_rows,
            scenario_id=state.scenario_id,
            budget_type_value=budget_type_value,
            metric_keys=_UGV_SURVEY_METRIC_KEYS,
            platform_order=("ugv",),
        )
        write_aggregated_metrics(aggregated_rows, state.output_dir)

        env_cfg = state.config.environment
        grid_nx = int(round(env_cfg.width_m / env_cfg.resolution_m))
        grid_ny = int(round(env_cfg.height_m / env_cfg.resolution_m))
        scenario_row = {
            "scenario_id": state.scenario_id,
            "replication_id": None,
            "seed": None,
            "platform": "ugv",
            "policy": "none",
            "budget_type": budget_type_value,
            "simulator_version": simulator_version(),
            "status": "completed",
            "priority": state.config.experiment.priority,
            "n_platforms": 1,
            "replications": state.config.simulation.replications,
            "grid_nx": grid_nx,
            "grid_ny": grid_ny,
        }
        write_scenario_table([scenario_row], state.output_dir)
    else:
        nx, ny, mean_landscape = _build_landscape_grid(state.config, seed_manager)

        replication_rows = []
        for platform_index, platform in enumerate(_PLATFORM_ORDER):
            if platform not in state.enabled_platforms:
                continue
            for replication_id in range(state.config.simulation.replications):
                child_seed_manager = seed_manager.replication(replication_id)
                replication_rows.append(
                    _stub_replication_row(
                        scenario_id=state.scenario_id,
                        platform=platform,
                        platform_index=platform_index,
                        replication_id=replication_id,
                        child_seed_manager=child_seed_manager,
                        mean_landscape=mean_landscape,
                        budget_type_value=budget_type_value,
                    )
                )

        write_replication_metrics(replication_rows, state.output_dir)

        aggregated_rows = _aggregate_by_platform(
            replication_rows, scenario_id=state.scenario_id, budget_type_value=budget_type_value
        )
        write_aggregated_metrics(aggregated_rows, state.output_dir)

        scenario_row = {
            "scenario_id": state.scenario_id,
            "replication_id": None,
            "seed": None,
            "platform": "all",
            "policy": "none",
            "budget_type": budget_type_value,
            "simulator_version": simulator_version(),
            "status": "completed",
            "priority": state.config.experiment.priority,
            "n_platforms": len(state.enabled_platforms),
            "replications": state.config.simulation.replications,
            "grid_nx": nx,
            "grid_ny": ny,
        }
        write_scenario_table([scenario_row], state.output_dir)

    write_failures([], state.output_dir)

    write_manifest(
        state.output_dir,
        run_id=state.run_id,
        config_dict=resolved_config_dict(state.config),
        master_seed=state.config.simulation.master_seed,
        simulator_version=simulator_version(),
    )

    logger.info("completed run run_id=%s output_dir=%s", state.run_id, state.output_dir)
    return state.output_dir

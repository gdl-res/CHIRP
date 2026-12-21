"""The corrected survey pipeline: one shared truth, one multi-receiver matcher.

Replaces the three near-identical legacy pipelines (``survey.py``,
``uav_survey.py``, ``ugv_survey.py``), which duplicated the whole truth-
generation chain and then each ran their own site-bound detection loop. Here the
platform-specific part is reduced to a single question -- *which receivers are
live, where, and when?* -- answered by a small adapter per platform, after which
every platform runs identical code.

Flow::

    build_latent_truth(cfg, sm)            # shared, platform-independent
        -> adapter.plan(...)               # missions + ReceiverIntervals
        -> disturbance thinning            # per-platform, derives a new CallSet
        -> match_indexed(...)              # every call x every live receiver
        -> build_detection_history(...)    # receiver-centred, for inference
        -> source_centred_recall(...)      # source-centred, for evaluation

Selected by ``experiment.science_model_version: "v2"``. The legacy modules are
frozen and still reachable via ``"legacy_v1"``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from forest_acoustics.acoustics.range import conservative_max_range_m
from forest_acoustics.config import SpeciesConfig
from forest_acoustics.simulation.history import (
    build_detection_history,
    localization_capability_proxy_m,
    source_centred_recall,
    stratum_guild_metrics,
    vertical_stratum_counts,
)
from forest_acoustics.simulation.matching import match_indexed, match_reference
from forest_acoustics.simulation.pair_rng import PairRandom
from forest_acoustics.simulation.records import DetectionHistory, ReceiverIntervals
from forest_acoustics.simulation.truth import LatentTruth, build_latent_truth

if TYPE_CHECKING:
    from forest_acoustics.config.models import RunConfig
    from forest_acoustics.simulation.matching import DetectionTable
    from forest_acoustics.simulation.seeds import SeedManager

__all__ = ["SurveyResultV2", "run_survey_v2"]

#: Vertical stratum boundaries (m above local ground) for the absolute
#: guild-support metrics that replace the inf-prone canopy/ground ratio.
VERTICAL_STRATUM_EDGES_M: tuple[float, ...] = (2.0, 10.0, 25.0)

#: Ambient level assumed when bounding the prune radius. Deliberately below any
#: configured habitat baseline so the bound stays conservative.
_MIN_AMBIENT_DB = 10.0


@dataclass
class SurveyResultV2:
    """One replication of a corrected survey.

    Carries both observation views the corrective plan requires to stay
    separate: ``detection_history`` is the receiver-centred field observation
    that inference sees, ``source_recall`` is the source-centred ground-truth
    comparison available only to a simulator.
    """

    platform: str
    truth_id: str
    detection_history: DetectionHistory
    intervals: ReceiverIntervals
    table: DetectionTable
    species_ids: list[str]
    z_true: np.ndarray
    psi_true: np.ndarray
    n_calls: int
    n_detections: int
    source_recall: dict[str, float]
    stratum_detection_counts: np.ndarray
    operational: dict[str, float] = field(default_factory=dict)
    stratum_metrics: dict[str, float] = field(default_factory=dict)
    infeasible_reason: str | None = None


def _guild_vertical_mean_m(truth: LatentTruth) -> np.ndarray:
    """Per-guild mean source height, for vertical-composition metrics."""
    return np.array(
        [
            float(truth.sources.z_m[truth.sources.species_index == s].mean())
            if np.any(truth.sources.species_index == s)
            else 0.0
            for s in range(len(truth.species_ids))
        ],
        dtype=np.float64,
    )


def _prune_radius_m(cfg: RunConfig, intervals: ReceiverIntervals) -> float:
    """Conservative maximum range for this platform's sensors."""
    if cfg.community.species_config is None:
        return float("inf")
    species = SpeciesConfig.from_yaml(cfg.community.species_config)
    extra_gain_db = float(intervals.sensor_gain_db.max()) if len(intervals) else 0.0
    return conservative_max_range_m(
        species,
        list(intervals.sensors),
        cfg.acoustics,
        min_ambient_db=_MIN_AMBIENT_DB,
        extra_gain_db=extra_gain_db,
    )


def _effective_recording_metrics(
    cfg: RunConfig,
    intervals: ReceiverIntervals,
    recording: ReceiverIntervals,
) -> dict[str, float]:
    """Effective recording time, from the same state that drives thinning.

    The legacy diagnostic used an independent closed form that assumed exposure
    equal to 1, ignored the approach entirely, was time-weighted where the
    realized suppressed fraction was call-weighted, and extrapolated one window
    across all passes -- four separate reasons it could not agree with the
    simulation. Sharing :func:`disturbance_state` removes the discrepancy by
    construction rather than reconciling two numbers.

    Evaluated at each receiver's own position, i.e. "what fraction of the calls
    of a caller at the receiver survives?", which is the quantity the recording
    is actually about.
    """
    from forest_acoustics.disturbance.trajectory import (
        effective_recording_fraction_v2,
        segments_from_intervals,
    )

    nominal_s = recording.total_recording_time_s()
    if (
        not cfg.disturbance.enabled
        or not cfg.disturbance.behavioral_suppression
        or cfg.disturbance.model != "trajectory_state"
        or cfg.disturbance.suppression_amplitude == 0.0
        or len(recording) == 0
    ):
        return {
            "effective_recording_fraction": 1.0,
            "effective_recording_time_s": nominal_s,
        }

    segments = segments_from_intervals(intervals, cfg.disturbance)
    weighted_s = 0.0
    for m in range(len(recording)):
        window_s = float(recording.active_end_s[m] - recording.active_start_s[m])
        if window_s <= 0.0:
            continue
        weighted_s += window_s * effective_recording_fraction_v2(
            float(recording.x_m[m]),
            float(recording.y_m[m]),
            float(recording.z_m[m]),
            float(recording.active_start_s[m]),
            float(recording.active_end_s[m]),
            segments,
            cfg.disturbance,
        )

    return {
        "effective_recording_fraction": weighted_s / nominal_s if nominal_s > 0 else 1.0,
        "effective_recording_time_s": weighted_s,
    }


def run_survey_v2(
    cfg: RunConfig,
    sm: SeedManager,
    platform: str,
    *,
    truth: LatentTruth | None = None,
    use_reference_matcher: bool = False,
) -> SurveyResultV2:
    """Run one corrected-survey replication for ``platform``.

    Args:
        cfg: the resolved run configuration.
        sm: a replication-level seed manager.
        platform: ``"static"``, ``"uav"`` or ``"ugv"``.
        truth: the shared latent truth. Built here when omitted, but callers
            comparing platforms should build it once and pass it, so the
            pairing is explicit rather than incidental.
        use_reference_matcher: use the exhaustive matcher. Slower, and
            required to produce identical results (it does, by construction),
            so this is for tests and small scenarios.
    """
    from forest_acoustics.platforms.budget_v2 import plan_within_budget
    from forest_acoustics.simulation.adapters import get_adapter

    if truth is None:
        truth = build_latent_truth(cfg, sm)

    adapter = get_adapter(platform)
    budgeted = plan_within_budget(adapter, cfg, sm, truth)
    plan = budgeted.plan

    intervals = plan.intervals
    recording = intervals.recording

    observed_calls, call_uid = adapter.disturb(cfg, sm, truth, intervals)

    pair_rng = PairRandom(sm, f"platform/{platform}/sensor")
    matcher = match_reference if use_reference_matcher else match_indexed
    table = matcher(
        truth,
        recording,
        cfg.acoustics,
        pair_rng,
        calls=observed_calls,
        call_uid=call_uid,
        max_range_m=_prune_radius_m(cfg, recording),
    )

    classifier_cfg = cfg.acoustics.classifier
    history = build_detection_history(
        table,
        truth,
        recording,
        guild_vertical_mean_m=_guild_vertical_mean_m(truth),
        classifier_cfg=classifier_cfg,
        classifier_gen=(
            sm.stream(f"platform/{platform}/classifier") if classifier_cfg else None
        ),
    )

    operational = dict(plan.operational)
    operational["n_receivers"] = float(len(np.unique(recording.receiver_id)))
    operational["n_intervals"] = float(len(recording))
    # Already set by `PlatformPlan.__post_init__` (pricing needs it before the
    # survey runs); restated here so the reported value is unambiguously the
    # realized recording time of this plan.
    operational["nominal_recording_time_s"] = recording.total_recording_time_s()
    operational["n_calls_observed"] = float(len(observed_calls))
    operational["suppressed_call_fraction"] = (
        1.0 - len(observed_calls) / len(truth.calls) if len(truth.calls) else 0.0
    )
    operational.update(_effective_recording_metrics(cfg, intervals, recording))
    operational.update(budgeted.as_dict())
    # Named for what it is, and kept out of the headline rankings
    # (corrective plan section 12).
    operational["localization_capability_proxy_m"] = localization_capability_proxy_m(
        table, truth, recording
    )

    return SurveyResultV2(
        platform=platform,
        truth_id=truth.truth_id,
        detection_history=history,
        intervals=intervals,
        table=table,
        species_ids=list(truth.species_ids),
        z_true=history.z_true,
        psi_true=truth.psi_true,
        n_calls=len(truth.calls),
        n_detections=table.n_detections,
        source_recall=source_centred_recall(table, truth),
        stratum_detection_counts=vertical_stratum_counts(
            table, truth, VERTICAL_STRATUM_EDGES_M
        ),
        stratum_metrics=stratum_guild_metrics(history, truth, VERTICAL_STRATUM_EDGES_M),
        operational=operational,
        infeasible_reason=budgeted.infeasible_reason,
    )

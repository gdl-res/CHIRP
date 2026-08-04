"""Interval-driven behavioral disturbance for the corrected pipeline.

Dispatches on ``disturbance.model``:

``"trajectory_state"``
    The corrected model. The platform's whole realized presence timeline --
    approach, settling and recording alike -- drives a disturbance state whose
    approach phase *accumulates*
    (:mod:`forest_acoustics.disturbance.trajectory`).

``"legacy_impulse"``
    The frozen legacy kernel, evaluated per interval and combined by taking the
    maximum. Reproduces the legacy single-visit result exactly when one interval
    is in play, and is retained so legacy comparisons remain runnable.

Either way this returns the surviving calls together with their indices in the
shared truth: those indices key the per-pair randomness, so a suppressed call
must not shift its neighbours' draws.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from forest_acoustics.config import SpeciesConfig
from forest_acoustics.disturbance.suppression import suppression_probability
from forest_acoustics.disturbance.trajectory import (
    segments_from_intervals,
    suppression_probability_v2,
)

if TYPE_CHECKING:
    from forest_acoustics.config.models import RunConfig
    from forest_acoustics.simulation.records import CallSet, ReceiverIntervals
    from forest_acoustics.simulation.truth import LatentTruth

__all__ = ["apply_platform_disturbance", "guild_sensitivity_per_call"]


def guild_sensitivity_per_call(cfg: RunConfig, truth: LatentTruth) -> np.ndarray:
    """Per-call disturbance sensitivity, from each call's guild."""
    if cfg.community.species_config is None:
        return np.ones(len(truth.calls), dtype=np.float64)
    species = SpeciesConfig.from_yaml(cfg.community.species_config)
    per_guild = np.array(
        [float(g.disturbance_sensitivity) for g in species.guilds], dtype=np.float64
    )
    if len(truth.calls) == 0:
        return np.empty(0, dtype=np.float64)
    return per_guild[truth.calls.species_index]


def apply_platform_disturbance(
    cfg: RunConfig,
    truth: LatentTruth,
    intervals: ReceiverIntervals,
    gen: np.random.Generator,
) -> tuple[CallSet, np.ndarray]:
    """Thin the shared truth's calls by this platform's disturbance.

    Returns:
        ``(surviving_calls, indices_into_truth_calls)``.
    """
    n_calls = len(truth.calls)
    all_indices = np.arange(n_calls, dtype=np.int64)
    if n_calls == 0 or len(intervals) == 0 or cfg.disturbance.suppression_amplitude == 0.0:
        return truth.calls, all_indices

    if cfg.disturbance.model == "trajectory_state":
        p = suppression_probability_v2(
            truth.calls,
            segments_from_intervals(intervals, cfg.disturbance),
            cfg.disturbance,
            sensitivity=guild_sensitivity_per_call(cfg, truth),
        )
    else:
        # Legacy kernel: one decaying impulse per interval, combined by maximum
        # so the result stays a probability without an ad-hoc clip.
        p = np.zeros(n_calls, dtype=np.float64)
        for m in range(len(intervals)):
            np.maximum(
                p,
                suppression_probability(
                    truth.calls,
                    float(intervals.x_m[m]),
                    float(intervals.y_m[m]),
                    float(intervals.z_m[m]),
                    float(intervals.active_start_s[m]),
                    cfg.disturbance,
                ),
                out=p,
            )

    keep = gen.random(n_calls) >= p
    return truth.calls.select(keep), all_indices[keep]

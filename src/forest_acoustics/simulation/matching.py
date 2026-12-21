"""Pair every call with every plausible active receiver (corrective plan section 4.2, 7).

The legacy pipelines offer each call only to its own home site
(``survey.py:245``, ``uav_survey.py:580``, ``ugv_survey.py:524``), which
suppresses overlapping detection spaces, any effect of station density, and
multi-receiver geometry. This module replaces that with the physically
motivated rule: a call may be heard by *any* receiver that was active when it
was emitted and close enough for detection to be plausible.

Two implementations
-------------------
:func:`match_reference`
    Correctness-first. Every interval is compared against every call. Simple
    enough to audit line by line; intended for tests and small scenarios.

:func:`match_indexed`
    Production. Calls are sorted by time once, each interval binary-searches its
    own window, and a vectorized radius test prunes the remainder.

They are required to agree **exactly**, not statistically -- see Gate 2. That is
possible because per-pair randomness is counter-based
(:class:`~forest_acoustics.simulation.pair_rng.PairRandom`), so a pair's draws
depend only on its identity and never on batch composition or ordering.

Cost
----
The expected number of receivers within range of a given call is
``M_concurrent * pi * r_max^2 / area``, which for a 16-station network with a
~300 m range over 4 km^2 is close to 1. So the pair count scales like the call
count, not like calls x receivers: the multi-receiver model is not intrinsically
expensive, and the site-bound model was discarding the geometry for free.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from forest_acoustics.acoustics.detection import observe_pairs
from forest_acoustics.simulation.records import CallSet, DetectionResult, ReceiverIntervals

if TYPE_CHECKING:
    from forest_acoustics.config.models import AcousticsCfg
    from forest_acoustics.environment import Environment
    from forest_acoustics.simulation.pair_rng import PairRandom
    from forest_acoustics.simulation.truth import LatentTruth

__all__ = ["DetectionTable", "match_indexed", "match_reference"]

#: Pairs evaluated per vectorized batch. Bounds peak memory; results are
#: independent of this value because the per-pair draws are position-independent.
_CHUNK_SIZE = 1 << 20


@dataclass
class DetectionTable:
    """Long-form record: one row per evaluated (call, receiver-interval) pair.

    Keeps the ecological source identity and the observing receiver identity
    strictly separate -- ``source_site_id`` is where the animal was,
    ``receiver_target_site_id`` is where the receiver was. Collapsing the two is
    the legacy defect this table exists to make impossible.
    """

    truth_id: str
    call_index: np.ndarray
    source_id: np.ndarray
    source_site_id: np.ndarray
    species_index: np.ndarray
    receiver_id: np.ndarray
    interval_id: np.ndarray
    receiver_target_site_id: np.ndarray
    occasion_index: np.ndarray
    platform: str
    t_s: np.ndarray
    received_level_db: np.ndarray
    noise_level_db: np.ndarray
    snr_db: np.ndarray
    p_detect: np.ndarray
    detected: np.ndarray
    species_ids: list[str]

    def __len__(self) -> int:
        return len(self.call_index)

    @property
    def n_detections(self) -> int:
        return int(np.count_nonzero(self.detected))

    def detected_rows(self) -> DetectionTable:
        """The subset of pairs that were detected."""
        mask = np.asarray(self.detected, dtype=bool)
        return DetectionTable(
            truth_id=self.truth_id,
            platform=self.platform,
            species_ids=self.species_ids,
            **{
                name: getattr(self, name)[mask]
                for name in (
                    "call_index",
                    "source_id",
                    "source_site_id",
                    "species_index",
                    "receiver_id",
                    "interval_id",
                    "receiver_target_site_id",
                    "occasion_index",
                    "t_s",
                    "received_level_db",
                    "noise_level_db",
                    "snr_db",
                    "p_detect",
                    "detected",
                )
            },
        )


def _empty_pairs() -> tuple[np.ndarray, np.ndarray]:
    return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)


def _reference_pairs(
    calls: CallSet, intervals: ReceiverIntervals, max_range_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """All (call, interval) pairs, by exhaustive comparison."""
    if len(calls) == 0 or len(intervals) == 0:
        return _empty_pairs()

    call_parts: list[np.ndarray] = []
    interval_parts: list[np.ndarray] = []
    all_calls = np.arange(len(calls), dtype=np.int64)

    for m in range(len(intervals)):
        in_window = (calls.t_s >= intervals.active_start_s[m]) & (
            calls.t_s < intervals.active_end_s[m]
        )
        if np.isfinite(max_range_m):
            dx = calls.x_m - intervals.x_m[m]
            dy = calls.y_m - intervals.y_m[m]
            in_window &= (dx * dx + dy * dy) <= max_range_m * max_range_m
        selected = all_calls[in_window]
        if selected.size:
            call_parts.append(selected)
            interval_parts.append(np.full(selected.size, m, dtype=np.int64))

    if not call_parts:
        return _empty_pairs()
    return np.concatenate(call_parts), np.concatenate(interval_parts)


def _indexed_pairs(
    calls: CallSet, intervals: ReceiverIntervals, max_range_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """All (call, interval) pairs, via a temporal index plus a radius test."""
    if len(calls) == 0 or len(intervals) == 0:
        return _empty_pairs()

    order = np.argsort(calls.t_s, kind="stable")
    t_sorted = calls.t_s[order]
    x_sorted = calls.x_m[order]
    y_sorted = calls.y_m[order]

    lo = np.searchsorted(t_sorted, intervals.active_start_s, side="left")
    hi = np.searchsorted(t_sorted, intervals.active_end_s, side="left")

    call_parts: list[np.ndarray] = []
    interval_parts: list[np.ndarray] = []
    finite_range = np.isfinite(max_range_m)
    r2 = max_range_m * max_range_m if finite_range else 0.0

    for m in range(len(intervals)):
        start, stop = int(lo[m]), int(hi[m])
        if stop <= start:
            continue
        candidates = order[start:stop]
        if finite_range:
            dx = x_sorted[start:stop] - intervals.x_m[m]
            dy = y_sorted[start:stop] - intervals.y_m[m]
            candidates = candidates[(dx * dx + dy * dy) <= r2]
            if candidates.size == 0:
                continue
        call_parts.append(np.asarray(candidates, dtype=np.int64))
        interval_parts.append(np.full(candidates.size, m, dtype=np.int64))

    if not call_parts:
        return _empty_pairs()

    call_index = np.concatenate(call_parts)
    interval_index = np.concatenate(interval_parts)

    # Canonical (interval, call) ordering so the two matchers produce
    # element-wise comparable tables, not merely equal sets.
    sort_key = np.lexsort((call_index, interval_index))
    return call_index[sort_key], interval_index[sort_key]


def _evaluate(
    truth: LatentTruth,
    calls: CallSet,
    call_uid: np.ndarray,
    source_site_id: np.ndarray,
    intervals: ReceiverIntervals,
    call_index: np.ndarray,
    interval_index: np.ndarray,
    acoustics: AcousticsCfg,
    env: Environment,
    pair_rng: PairRandom,
) -> DetectionTable:
    """Run the acoustic model over a pair list, in memory-bounded chunks.

    ``call_uid`` gives each observed call its identity *in the shared truth*,
    which is what keys the per-pair randomness. Using the position within a
    disturbance-thinned array instead would make a call's draws depend on how
    many other calls happened to be suppressed before it -- reintroducing
    exactly the batch-composition dependence this design removes.
    """
    receiver_id = intervals.receiver_id[interval_index]

    results: list[DetectionResult] = []
    for start in range(0, call_index.size, _CHUNK_SIZE):
        stop = start + _CHUNK_SIZE
        chunk_calls = call_index[start:stop]
        chunk_intervals = interval_index[start:stop]
        normal, uniform = pair_rng.draws(receiver_id[start:stop], call_uid[chunk_calls])
        results.append(
            observe_pairs(
                calls,
                chunk_calls,
                intervals,
                chunk_intervals,
                env,
                acoustics,
                propagation_normal=normal,
                detection_uniform=uniform,
            )
        )

    def joined(field: str) -> np.ndarray:
        if not results:
            return np.empty(0, dtype=np.float64)
        return np.concatenate([getattr(r, field) for r in results])

    return DetectionTable(
        truth_id=truth.truth_id,
        call_index=call_uid[call_index],
        source_id=calls.source_id[call_index],
        source_site_id=source_site_id[call_index],
        species_index=calls.species_index[call_index],
        receiver_id=receiver_id,
        interval_id=intervals.interval_id[interval_index],
        receiver_target_site_id=intervals.receiver_target_site_id[interval_index],
        occasion_index=intervals.occasion_index[interval_index],
        platform=intervals.platform,
        t_s=calls.t_s[call_index],
        received_level_db=joined("received_level_db"),
        noise_level_db=joined("noise_db"),
        snr_db=joined("snr_db"),
        p_detect=joined("p_detect"),
        detected=(
            np.concatenate([r.detected for r in results])
            if results
            else np.empty(0, dtype=bool)
        ),
        species_ids=list(truth.species_ids),
    )


def _resolve_observed(
    truth: LatentTruth,
    calls: CallSet | None,
    call_uid: np.ndarray | None,
) -> tuple[CallSet, np.ndarray, np.ndarray]:
    """Resolve the observed call set, its truth-level ids, and its support cells."""
    if calls is None:
        observed = truth.calls
        uid = np.arange(len(observed), dtype=np.int64)
        site_id = truth.call_site_id
    else:
        observed = calls
        if call_uid is None:
            raise ValueError(
                "call_uid is required when passing a call set other than truth.calls; "
                "without it a thinned call's per-pair draws would depend on how many "
                "other calls were suppressed before it"
            )
        uid = np.asarray(call_uid, dtype=np.int64)
        if uid.size != len(observed):
            raise ValueError(
                f"call_uid has {uid.size} entries but the call set has {len(observed)}"
            )
        site_id = truth.call_site_id[uid]
    return observed, uid, site_id


def match_reference(
    truth: LatentTruth,
    intervals: ReceiverIntervals,
    acoustics: AcousticsCfg,
    pair_rng: PairRandom,
    *,
    calls: CallSet | None = None,
    call_uid: np.ndarray | None = None,
    max_range_m: float = float("inf"),
) -> DetectionTable:
    """Exhaustive (call x interval) matching. Correctness-first; test-only.

    Args:
        truth: the shared latent truth being observed.
        intervals: the platform's *recording* intervals. Presence-only intervals
            must be filtered out by the caller (see
            :attr:`ReceiverIntervals.recording`) -- a platform that is nearby but
            not listening disturbs animals without hearing them.
        acoustics: propagation and detection parameters.
        pair_rng: counter-based per-pair randomness for this platform.
        calls: the call set to observe; defaults to the undisturbed
            ``truth.calls``. Platforms pass their disturbance-thinned set.
        call_uid: each observed call's index in ``truth.calls``. Required
            whenever ``calls`` is supplied.
        max_range_m: prune radius; ``inf`` evaluates every temporal match.
    """
    observed, uid, site_id = _resolve_observed(truth, calls, call_uid)
    call_index, interval_index = _reference_pairs(observed, intervals, max_range_m)
    return _evaluate(
        truth,
        observed,
        uid,
        site_id,
        intervals,
        call_index,
        interval_index,
        acoustics,
        truth.environment,
        pair_rng,
    )


def match_indexed(
    truth: LatentTruth,
    intervals: ReceiverIntervals,
    acoustics: AcousticsCfg,
    pair_rng: PairRandom,
    *,
    calls: CallSet | None = None,
    call_uid: np.ndarray | None = None,
    max_range_m: float = float("inf"),
) -> DetectionTable:
    """Temporally indexed (call x interval) matching. Production path.

    Produces results bit-identical to :func:`match_reference`, including under
    pruning, because the per-pair draws are position-independent.
    """
    observed, uid, site_id = _resolve_observed(truth, calls, call_uid)
    call_index, interval_index = _indexed_pairs(observed, intervals, max_range_m)
    return _evaluate(
        truth,
        observed,
        uid,
        site_id,
        intervals,
        call_index,
        interval_index,
        acoustics,
        truth.environment,
        pair_rng,
    )

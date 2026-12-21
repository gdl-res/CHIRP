"""Turn a pair-level detection table into inference and evaluation products.

The J-axis reconciliation
-------------------------
After the corrected model there are three distinct index spaces, and conflating
them is what the legacy site-bound pipeline did:

============  =========================================================
support cell  the ecological analysis unit; ``z_true`` lives here
receiver      a physical sensing position
interval      a (receiver, active window) pair
============  =========================================================

:class:`~forest_acoustics.simulation.records.DetectionHistory` needs one ``J``
axis. The rule implemented here:

    ``J`` is the **sampled subset of support cells** -- the cells some receiver
    targeted. ``z_true``, the habitat covariate and the site ids are *slices* of
    the support arrays, never redefined. ``y[s, j, k] == 1`` iff some interval
    targeting sampled cell ``j`` in occasion ``k`` produced a detection
    classified as species ``s``, **regardless of which cell the calling animal
    actually occupied**.

That last clause is deliberate and is the point of the correction. It admits
spatial spillover: a receiver in cell ``j`` can detect an animal living in cell
``j'``, yielding ``y = 1`` where ``z_true = 0``. That is not an error to be
tidied away -- it is the occupancy inflation the site-bound model concealed by
construction, and corrective plan section 7.6 explicitly forbids mapping
detections back onto the true source site when building the field observation.
It flows into the existing ``occupancy_rmse`` and ``false_absence_rate`` metrics
with no change to them.

Cross-platform comparability
----------------------------
``J`` still differs between platforms, because a static network and a UGV tour
sample different numbers of cells. That is the sampling *design* differing, not
the truth: pairing is guaranteed at the truth level (``truth_id``, ``z_true``
over all support cells). Metrics computed over a platform-dependent site subset
-- ``occupancy_rmse`` and ``richness_recall`` among them -- are therefore not
directly comparable across platforms. ``richness_recall`` is the sharper case:
its numerator counts every guild the platform detected anywhere, while its
denominator counts only the guilds occupying the cells that platform sampled,
so a platform that visits few cells can report a recall above 1. The comparable
alternatives are the fixed-grid ``occupancy_map_rmse`` and the support-grid
:func:`support_occupancy_rmse` and :func:`support_richness_recall` below.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from forest_acoustics.simulation.records import DetectionHistory, ReceiverIntervals

if TYPE_CHECKING:
    from forest_acoustics.config.models import ClassifierCfg
    from forest_acoustics.simulation.matching import DetectionTable
    from forest_acoustics.simulation.truth import LatentTruth

__all__ = [
    "build_detection_history",
    "localization_capability_proxy_m",
    "source_centred_recall",
    "stratum_guild_metrics",
    "stratum_index",
    "support_occupancy_rmse",
    "support_richness_recall",
    "vertical_stratum_counts",
]

#: Names of the vertical strata, ordered by increasing height. Indexes the
#: arrays returned by :func:`vertical_stratum_counts` and the keys built by
#: :func:`stratum_guild_metrics`.
STRATUM_NAMES: tuple[str, ...] = (
    "ground",
    "understory",
    "mid_canopy",
    "high_canopy",
)


def stratum_index(heights_m: np.ndarray, stratum_edges_m: tuple[float, ...]) -> np.ndarray:
    """Bin heights (m above local ground) into vertical strata."""
    return np.digitize(
        np.asarray(heights_m, dtype=np.float64), np.asarray(stratum_edges_m, dtype=np.float64)
    )


def stratum_guild_metrics(
    history: DetectionHistory,
    truth: LatentTruth,
    stratum_edges_m: tuple[float, ...],
) -> dict[str, float]:
    """Per-stratum richness recall, false-absence rate and occupancy RMSE.

    Corrective plan sections 4.10 and 13.1. Vertical conclusions previously
    rested on ``canopy_ground_detection_ratio``, which is ``inf`` whenever
    ground detections are zero, and on a bounded high-stratum *fraction*, which
    stays well-defined but can look healthy while resting on almost no
    detections at all. Both hide the thing that actually matters: whether a
    platform recovered the guilds that live at a given height.

    Guilds are assigned to a stratum by their mean true source height, so the
    partition is a property of the shared truth and is identical for every
    platform in a comparison group.
    """
    n_strata = len(stratum_edges_m) + 1
    guild_stratum = stratum_index(
        np.asarray(history.guild_vertical_mean_m, dtype=np.float64), stratum_edges_m
    )

    # A platform that could not be deployed has zero sampled sites, so `y` is
    # empty along the site axis while still having a species axis. Reducing over
    # a zero-length axis would drop the species axis entirely, so the per-species
    # "detected nothing" vector is built from the shape instead.
    n_species = history.y.shape[0]
    detected_any = (
        history.y.max(axis=(1, 2)) > 0
        if history.y.size
        else np.zeros(n_species, dtype=bool)
    )
    present_any = (
        truth.z_true.max(axis=1) > 0
        if truth.z_true.size
        else np.zeros(truth.z_true.shape[0], dtype=bool)
    )

    metrics: dict[str, float] = {}
    for s in range(n_strata):
        name = STRATUM_NAMES[s] if s < len(STRATUM_NAMES) else f"stratum_{s}"
        in_stratum = guild_stratum == s
        present = in_stratum & present_any

        if not np.any(present):
            # No guild of this stratum occupies the landscape: recall of an
            # empty set is undefined, not zero.
            metrics[f"{name}_richness_recall"] = float("nan")
            metrics[f"{name}_false_absence_rate"] = float("nan")
            continue

        recovered = np.count_nonzero(present & detected_any)
        metrics[f"{name}_richness_recall"] = float(recovered / np.count_nonzero(present))
        metrics[f"{name}_false_absence_rate"] = float(
            1.0 - recovered / np.count_nonzero(present)
        )
    return metrics


def localization_capability_proxy_m(
    table: DetectionTable,
    truth: LatentTruth,
    intervals: ReceiverIntervals,
) -> float:
    """Mean per-detection localization capability proxy, in metres.

    An explicitly-named proxy, excluded from headline platform rankings -- see
    :mod:`forest_acoustics.metrics.localization` for why dividing by the
    microphone count builds the array advantage into the definition.
    """
    if len(table) == 0:
        return float("nan")
    detected = np.asarray(table.detected, dtype=bool)
    if not np.any(detected):
        return float("nan")

    # `table.interval_id` carries the intervals' own ids, not row positions.
    order = np.argsort(intervals.interval_id, kind="stable")
    slot = order[
        np.searchsorted(intervals.interval_id[order], table.interval_id[detected])
    ]

    call_idx = table.call_index[detected]
    dx = truth.calls.x_m[call_idx] - intervals.x_m[slot]
    dy = truth.calls.y_m[call_idx] - intervals.y_m[slot]

    array_size = np.array(
        [max(1, int(getattr(sensor, "array_size", 1) or 1)) for sensor in intervals.sensors],
        dtype=np.float64,
    )
    per_detection_array = array_size[intervals.sensor_index[slot]]
    return float(np.mean(np.hypot(dx, dy) / per_detection_array))


def build_detection_history(
    table: DetectionTable,
    truth: LatentTruth,
    intervals: ReceiverIntervals,
    *,
    guild_vertical_mean_m: np.ndarray,
    classifier_cfg: ClassifierCfg | None = None,
    classifier_gen: np.random.Generator | None = None,
) -> DetectionHistory:
    """Collapse evaluated pairs into a (species x site x occasion) history.

    Args:
        table: the evaluated pairs for one platform.
        truth: the shared latent truth, supplying ``z_true`` and the support.
        intervals: the platform's recording intervals, defining which support
            cells were sampled and how many occasions there were.
        guild_vertical_mean_m: per-guild mean source height, for vertical
            metrics.
        classifier_cfg: optional imperfect-classifier stage. ``None`` means a
            perfect classifier and makes no RNG draw.
        classifier_gen: generator for the classifier stage; required when
            ``classifier_cfg`` is set.
    """
    from forest_acoustics.sensors.classifier import apply_classifier

    support = truth.ecological_support
    n_species = len(truth.species_ids)

    sampled_site_ids = (
        np.unique(intervals.receiver_target_site_id)
        if len(intervals)
        else np.empty(0, dtype=np.int64)
    )
    n_occasions = (
        int(intervals.occasion_index.max()) + 1 if len(intervals) else 0
    )
    n_sites = sampled_site_ids.size

    y = np.zeros((n_species, n_sites, max(n_occasions, 1)), dtype=np.int64)

    if len(table):
        detected = np.asarray(table.detected, dtype=bool)
        if classifier_cfg is not None:
            if classifier_gen is None:
                raise ValueError("classifier_gen is required when classifier_cfg is set")
            labels = apply_classifier(
                table.species_index, detected, classifier_cfg, n_species, classifier_gen
            )
        else:
            labels = np.where(detected, table.species_index, -1).astype(np.int64)

        keep = labels >= 0
        if np.any(keep):
            # Position of each detection's *receiver* cell along the J axis --
            # never the source's cell (see the module docstring).
            site_slot = np.searchsorted(
                sampled_site_ids, table.receiver_target_site_id[keep]
            )
            y[labels[keep], site_slot, table.occasion_index[keep]] = 1

    occasion_time_s = np.zeros(max(n_occasions, 1), dtype=np.float64)
    if len(intervals) and n_occasions:
        # Nominal occasion time: the earliest activity in each occasion.
        for k in range(n_occasions):
            in_occasion = intervals.occasion_index == k
            if np.any(in_occasion):
                occasion_time_s[k] = float(intervals.active_start_s[in_occasion].min())

    return DetectionHistory(
        y=y,
        species_ids=list(truth.species_ids),
        site_id=np.asarray(sampled_site_ids, dtype=np.int64),
        occasion_time_s=occasion_time_s,
        z_true=np.ascontiguousarray(truth.z_true[:, sampled_site_ids]),
        site_habitat_covariate=np.ascontiguousarray(
            support.habitat_covariate[sampled_site_ids]
        ),
        guild_vertical_mean_m=np.asarray(guild_vertical_mean_m, dtype=np.float64),
    )


def source_centred_recall(table: DetectionTable, truth: LatentTruth) -> dict[str, float]:
    """Evaluation-side view: what fraction of the truth was actually observed.

    Complements the receiver-centred :class:`DetectionHistory`, which is what
    realistic inference sees. Both are kept because they answer different
    questions: the history is the *field observation*, this is the *simulation
    ground-truth comparison*, and corrective plan section 7.6 requires the two
    to stay separate.
    """
    n_calls = len(truth.calls)
    n_sources = len(truth.sources.source_id)

    if len(table) == 0:
        return {
            "call_recall": 0.0,
            "source_recall": 0.0,
            "species_recall": 0.0,
            "mean_receivers_per_detected_call": 0.0,
        }

    detected = np.asarray(table.detected, dtype=bool)
    detected_calls = np.unique(table.call_index[detected])
    detected_sources = np.unique(table.source_id[detected])
    detected_species = np.unique(table.species_index[detected])

    true_species = np.unique(truth.calls.species_index) if n_calls else np.empty(0)

    return {
        "call_recall": float(detected_calls.size / n_calls) if n_calls else 0.0,
        "source_recall": float(detected_sources.size / n_sources) if n_sources else 0.0,
        "species_recall": (
            float(detected_species.size / true_species.size) if true_species.size else 0.0
        ),
        # >1 means the multi-receiver geometry is genuinely being exercised.
        "mean_receivers_per_detected_call": (
            float(np.count_nonzero(detected) / detected_calls.size)
            if detected_calls.size
            else 0.0
        ),
    }


def support_occupancy_rmse(psi_hat: np.ndarray, truth: LatentTruth) -> float:
    """Occupancy RMSE over *all* support cells, not just the sampled subset.

    Cross-platform comparable, unlike an RMSE over each platform's own visited
    sites: the denominator is the same landscape for every platform.

    Args:
        psi_hat: predicted occupancy over the full support, shape ``(S, J_T)``.
        truth: the shared latent truth.
    """
    predicted = np.asarray(psi_hat, dtype=np.float64)
    actual = np.asarray(truth.z_true, dtype=np.float64)
    if predicted.shape != actual.shape:
        raise ValueError(
            f"psi_hat has shape {predicted.shape} but the support truth is {actual.shape}"
        )
    finite = np.isfinite(predicted)
    if not np.any(finite):
        return float("nan")
    return float(np.sqrt(np.mean((predicted[finite] - actual[finite]) ** 2)))


def support_richness_recall(history: DetectionHistory, truth: LatentTruth) -> float:
    """Richness recall against the *landscape* species pool.

    The ``richness_recall`` reported alongside this one divides observed
    richness by the richness of each platform's own sampled cells. Under the
    corrected model a receiver detects animals living outside the cell it
    targets, so the numerator is landscape-scope while that denominator is
    subset-scope, and the ratio can exceed 1 (a UGV visiting few cells is the
    extreme case). It is also not comparable across platforms, because the
    denominator is a property of the sampling design.

    This version fixes the denominator to the guilds present anywhere in the
    shared truth, which every platform is trying to recover. It is bounded by
    ``[0, 1]`` and comparable across platforms; ``richness_recall`` is left
    untouched so legacy outputs keep their meaning.

    Args:
        history: the platform's detection history.
        truth: the shared latent truth.

    Returns:
        Detected guilds / guilds occupying any support cell; ``nan`` when no
        guild occupies the landscape. A platform that sampled no cells at all
        (an undeployable UGV) scores ``0.0``: it detected nothing, which is an
        outcome, not missing data.
    """
    z_true = np.asarray(truth.z_true)
    if z_true.size == 0:
        return float("nan")
    n_true = int(np.count_nonzero(z_true.max(axis=1) > 0))
    if n_true == 0:
        return float("nan")

    # `y` is (S, J, K) with J == 0 when the platform reached no sites. Reducing
    # over the flattened empty axis would raise rather than yield "nothing
    # detected", so the empty case is handled from the shape -- as
    # `stratum_guild_metrics` does for the same reason.
    y = np.asarray(history.y)
    if y.size == 0:
        return 0.0
    n_observed = int(np.count_nonzero(y.reshape(y.shape[0], -1).max(axis=1) > 0))
    return float(n_observed / n_true)


def vertical_stratum_counts(
    table: DetectionTable,
    truth: LatentTruth,
    stratum_edges_m: tuple[float, ...],
) -> np.ndarray:
    """Absolute detection counts per vertical stratum.

    Absolute counts rather than a ratio: the legacy
    ``canopy_ground_detection_ratio`` returns ``inf`` when ground detections are
    zero, which poisons cell means (corrective plan section 4.10).
    """
    n_strata = len(stratum_edges_m) + 1
    counts = np.zeros(n_strata, dtype=np.int64)
    if len(table) == 0:
        return counts

    detected = np.asarray(table.detected, dtype=bool)
    if not np.any(detected):
        return counts

    heights = truth.calls.z_m[table.call_index[detected]]
    stratum = np.digitize(heights, np.asarray(stratum_edges_m, dtype=np.float64))
    for s in range(n_strata):
        counts[s] = int(np.count_nonzero(stratum == s))
    return counts

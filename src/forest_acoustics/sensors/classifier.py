"""Classifier response models: perfect and confusion-matrix classifiers.

Classification is a separate, optional stage from acoustic detection
(CLAUDE.md: "Classification must be a separate optional stage"). Every
classifier in this module operates only on already-*detected* calls (see
:class:`~forest_acoustics.simulation.records.DetectionResult`); an undetected
call is never classified and always gets label ``-1`` / confidence ``0.0``.

:class:`PerfectClassifier` lets the simulator "run with a perfect classifier
to isolate physical sampling effects" (CLAUDE.md), i.e. the propagation,
sensor, and detection-probability stages, from classifier error.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from forest_acoustics.config.models import ClassifierCfg

__all__ = ["ConfusionMatrixClassifier", "PerfectClassifier", "apply_classifier"]


class PerfectClassifier:
    """A classifier with perfect recall and zero confusion.

    Every detected call is labeled with its true species index at
    confidence ``1.0``; every undetected call gets label ``-1`` and
    confidence ``0.0``.
    """

    def classify(
        self,
        species_index: ArrayLike,
        detected: ArrayLike,
        gen: np.random.Generator | None = None,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Classify detected calls. ``gen`` is accepted but unused (no randomness)."""
        species_arr = np.asarray(species_index, dtype=np.int64)
        detected_arr = np.asarray(detected, dtype=bool)
        label = np.where(detected_arr, species_arr, -1).astype(np.int64)
        confidence = np.where(detected_arr, 1.0, 0.0).astype(np.float64)
        return label, confidence


class ConfusionMatrixClassifier:
    """A classifier parameterized by per-species recall and a confusion matrix.

    Parameters
    ----------
    recall:
        Per-species probability that a *detected* call of that species is
        successfully classified at all; shape ``(S,)``, values in
        ``[0, 1]``. A call that fails this draw gets label ``-1`` (detected
        but unclassified), matching a realistic "detected, but the
        classifier declined/failed to label it" outcome.
    confusion:
        Row-stochastic ``(S, S)`` matrix. ``confusion[i, j]`` is the
        probability that a call of true species ``i``, given that it *is*
        classified, is assigned label ``j``. Each row must sum to 1
        (within floating-point tolerance).

    This is an intentionally simple, documented Milestone-2 model: each
    call is classified independently (no bout/temporal structure, no
    dependence on SNR beyond what already went into the detection draw).
    """

    def __init__(self, recall: ArrayLike, confusion: ArrayLike) -> None:
        recall_arr = np.asarray(recall, dtype=np.float64)
        confusion_arr = np.asarray(confusion, dtype=np.float64)

        if confusion_arr.ndim != 2 or confusion_arr.shape[0] != confusion_arr.shape[1]:
            raise ValueError(f"confusion must be square (S, S), got shape {confusion_arr.shape}")
        n_species = confusion_arr.shape[0]
        if recall_arr.shape != (n_species,):
            raise ValueError(f"recall must have shape ({n_species},), got {recall_arr.shape}")
        if np.any(recall_arr < 0.0) or np.any(recall_arr > 1.0):
            raise ValueError("recall values must be in [0, 1]")
        row_sums = confusion_arr.sum(axis=1)
        if not np.allclose(row_sums, 1.0):
            raise ValueError(f"confusion rows must each sum to 1.0, got row sums {row_sums}")

        self.recall: NDArray[np.float64] = recall_arr
        self.confusion: NDArray[np.float64] = confusion_arr

    def classify(
        self,
        species_index: ArrayLike,
        detected: ArrayLike,
        gen: np.random.Generator,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Sample predicted labels/confidences for detected calls using ``gen``."""
        species_arr = np.asarray(species_index, dtype=np.int64)
        detected_arr = np.asarray(detected, dtype=bool)
        n = species_arr.shape[0]

        label = np.full(n, -1, dtype=np.int64)
        confidence = np.zeros(n, dtype=np.float64)

        det_idx = np.flatnonzero(detected_arr)
        if det_idx.size == 0:
            return label, confidence

        species_at_det = species_arr[det_idx]
        recall_at_det = self.recall[species_at_det]
        classified_mask = gen.random(det_idx.size) < recall_at_det
        classified_idx = det_idx[classified_mask]
        if classified_idx.size == 0:
            return label, confidence

        species_classified = species_arr[classified_idx]
        row_probs = self.confusion[species_classified]  # shape (m, S)
        cumulative = np.cumsum(row_probs, axis=1)
        cumulative[:, -1] = 1.0  # guard against floating-point round-off short of 1.0

        u = gen.random(classified_idx.size)[:, None]
        predicted = np.argmax(u < cumulative, axis=1)

        label[classified_idx] = predicted
        confidence[classified_idx] = row_probs[np.arange(classified_idx.size), predicted]

        return label, confidence


def apply_classifier(
    species_index: ArrayLike,
    detected: ArrayLike,
    classifier_cfg: ClassifierCfg | None,
    n_species: int,
    gen: np.random.Generator,
) -> NDArray[np.int64]:
    """Apply the config-gated classifier stage to a batch of calls.

    This is the Milestone-8 "classifier error" structural alternative
    (CLAUDE.md Priority 5; math-model doc §9.6): a config-driven front end
    that survey modules call, per site/occasion, on the calls whose
    acoustic-detection outcome (``detected``) has already been decided by
    :func:`~forest_acoustics.acoustics.observe_calls`.

    Args:
        species_index: per-call true species index, shape ``(N,)``, any
            integer dtype.
        detected: per-call boolean acoustic-detection mask, shape ``(N,)``
            (from ``DetectionResult.detected``). Undetected calls are never
            classified.
        classifier_cfg: the classifier configuration, or ``None`` for a
            perfect classifier (see below).
        n_species: total number of species/guilds ``S`` in the community;
            used to sample a uniformly-random *different* species on
            confusion.
        gen: an injected, caller-owned :class:`numpy.random.Generator`
            (the "classifier" RNG stream). Threaded across every call to
            this function within one replication, in the same fixed
            (site[, occasion]) order as the acoustic-detection loop, so
            that draws are reproducible given a fixed seed.

    Returns:
        A per-call ``classified_species`` int64 array, shape ``(N,)``:

        - ``-1`` for every undetected call, always.
        - ``mode is None`` or ``classifier_cfg.mode == "perfect"``: every
          detected call keeps its true ``species_index`` unchanged. **No
          draw is made on `gen` in this path** -- `gen` is not touched at
          all, so calling this function with a perfect/``None`` config
          never advances the "classifier" RNG stream. This is required for
          Milestone-8 backward compatibility: every existing scenario
          (which has no ``classifier`` config, i.e. implicitly perfect)
          must reproduce byte-identical output to before this stage
          existed.
        - ``mode == "imperfect"``: for each detected call, in this exact
          order:

          1. **recall draw**: draw ``u ~ Uniform(0, 1)`` from ``gen``,
             one value per detected call (vectorized,
             ``gen.random(n_detected)``). If ``u >= recall`` the call is
             dropped (label ``-1``); otherwise it is retained.
          2. **confusion draw** (retained calls only, in the same relative
             order): draw a second ``v ~ Uniform(0, 1)`` from ``gen`` for
             every *retained* call (vectorized,
             ``gen.random(n_retained)``). If ``v < confusion`` the call is
             relabeled to a species drawn uniformly at random from the
             ``n_species - 1`` species other than its true label (via a
             third draw, ``gen.integers(0, n_species - 1, ...)`` folded
             past the true index); otherwise it keeps its true label.
             If ``n_species <= 1`` there is no "different species" to
             relabel to, so no relabeling occurs regardless of
             ``confusion`` (and no third draw is made).

    Notes:
        The two vectorized draws above are always issued in this fixed
        order (recall over all detected calls, then confusion over the
        surviving subset, then the relabel-index draw over the confused
        subset) so that results are deterministic given ``gen``'s state,
        independent of numpy version, as long as the *counts* of detected
        calls at each stage are the same.
    """
    species_arr = np.asarray(species_index, dtype=np.int64)
    detected_arr = np.asarray(detected, dtype=bool)
    n = species_arr.shape[0]

    classified = np.full(n, -1, dtype=np.int64)

    if classifier_cfg is None or classifier_cfg.mode == "perfect":
        classified[detected_arr] = species_arr[detected_arr]
        return classified

    det_idx = np.flatnonzero(detected_arr)
    if det_idx.size == 0:
        return classified

    # 1. Recall draw: one uniform per detected call, in detected-index order.
    recall_draw = gen.random(det_idx.size)
    retained_mask = recall_draw < classifier_cfg.recall
    retained_idx = det_idx[retained_mask]
    if retained_idx.size == 0:
        return classified

    classified[retained_idx] = species_arr[retained_idx]

    # 2. Confusion draw: one uniform per retained call, in retained-index order.
    if n_species >= 2 and classifier_cfg.confusion > 0.0:
        confusion_draw = gen.random(retained_idx.size)
        confused_mask = confusion_draw < classifier_cfg.confusion
        confused_idx = retained_idx[confused_mask]
        if confused_idx.size > 0:
            true_labels = species_arr[confused_idx]
            # 3. Relabel-index draw: pick a uniformly-random offset in
            # [0, n_species - 1) and fold it past the true label so the
            # result is always a *different* species in [0, n_species).
            offset = gen.integers(0, n_species - 1, size=confused_idx.size)
            new_labels = offset + (offset >= true_labels).astype(np.int64)
            classified[confused_idx] = new_labels

    return classified

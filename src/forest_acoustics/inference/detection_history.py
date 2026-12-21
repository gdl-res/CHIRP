"""Naive (design-based) summaries of a detection history.

See :class:`~forest_acoustics.simulation.records.DetectionHistory`.

These summaries do not fit any statistical model -- they are simple
arithmetic reductions of the raw ``y`` detection array, used both as
verification baselines and as fallback estimators when a model-based fit
(e.g. :func:`forest_acoustics.inference.occupancy.fit_occupancy`) is not
identifiable.
"""

from __future__ import annotations

import numpy as np


def detected_any(y: np.ndarray) -> np.ndarray:
    """Return whether each species/site was detected on at least one occasion.

    Reduces over the trailing (occasion) axis, so it works for both a
    single-species detection array of shape ``(J, K)`` (returns shape
    ``(J,)``) and a multi-species array of shape ``(S, J, K)`` (returns
    shape ``(S, J)``).

    Parameters
    ----------
    y:
        Detection array (0/1 or boolean), occasions on the last axis.

    Returns
    -------
    numpy.ndarray
        Boolean array with the occasion axis removed.
    """
    return np.asarray(np.asarray(y).astype(bool).any(axis=-1))


def naive_occupancy(y: np.ndarray) -> np.ndarray:
    """Per-species naive occupancy: fraction of sites detected at least once.

    Parameters
    ----------
    y:
        Detection array of shape ``(S, J, K)``.

    Returns
    -------
    numpy.ndarray
        Shape ``(S,)``, each entry in ``[0, 1]``.
    """
    y = np.asarray(y)
    if y.ndim != 3:
        raise ValueError(f"y must have shape (S, J, K), got ndim={y.ndim}")
    any_detected_sj = detected_any(y)  # (S, J)
    return any_detected_sj.mean(axis=-1)


__all__ = ["detected_any", "naive_occupancy"]

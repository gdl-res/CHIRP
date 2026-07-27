"""Species-richness summaries computed from a detection history."""

from __future__ import annotations

import numpy as np


def observed_richness(y: np.ndarray) -> int:
    """Number of species detected at least once, anywhere in the survey.

    Parameters
    ----------
    y:
        Detection array of shape ``(S, J, K)``.
    """
    y = np.asarray(y)
    if y.ndim != 3:
        raise ValueError(f"y must have shape (S, J, K), got ndim={y.ndim}")
    detected_per_species = y.astype(bool).any(axis=(1, 2))
    return int(detected_per_species.sum())


def true_richness(z_true: np.ndarray) -> int:
    """Number of species occupying at least one site.

    Parameters
    ----------
    z_true:
        True latent occupancy, shape ``(S, J)``.
    """
    z_true = np.asarray(z_true)
    if z_true.ndim != 2:
        raise ValueError(f"z_true must have shape (S, J), got ndim={z_true.ndim}")
    occupies_any_site = z_true.astype(bool).any(axis=1)
    return int(occupies_any_site.sum())


def richness_recall(y: np.ndarray, z_true: np.ndarray) -> float:
    """Fraction of the true species pool that was observed.

    ``observed_richness(y) / true_richness(z_true)``. If no species truly
    occupies any site (``true_richness == 0``), the ratio is undefined; this
    function returns ``0.0`` in that degenerate case.
    """
    true_n = true_richness(z_true)
    if true_n == 0:
        return 0.0
    return observed_richness(y) / true_n


__all__ = ["observed_richness", "richness_recall", "true_richness"]

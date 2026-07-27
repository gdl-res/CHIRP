"""Habitat / land-cover synthesis.

``canopy_cover`` (a value in ``[0, 1]`` per grid cell) is *the* habitat
covariate consumed by downstream occupancy models
(:mod:`forest_acoustics.ecology.occupancy`) and vegetation-attenuation terms
(:mod:`forest_acoustics.acoustics.attenuation`); ``habitat_class`` is a
coarse categorical derivative of it for models that prefer discrete strata.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .grid import Grid, _smooth_field_2d

__all__ = ["synthetic_canopy_cover", "classify_habitat"]


def synthetic_canopy_cover(
    grid: Grid,
    rng: np.random.Generator,
    correlation_m: float = 50.0,
) -> NDArray[np.float64]:
    """Synthesize a spatially smooth ``canopy_cover`` field in ``[0, 1]``.

    A white-noise field is drawn from ``rng``, smoothed with a Gaussian
    kernel of width ``correlation_m`` (converted to grid cells), standardized
    to unit variance, and squashed into ``(0, 1)`` with a logistic function
    so the result is always a valid cover fraction without clipping
    artifacts.

    Args:
        grid: target raster geometry.
        rng: injected random generator (use the "landscape" seed stream).
        correlation_m: approximate spatial correlation length, in meters.
            Must be > 0.

    Returns:
        A ``grid.shape`` array of canopy cover fraction, in ``[0, 1]``.
    """
    if not correlation_m > 0:
        raise ValueError(f"correlation_m must be > 0, got {correlation_m}")

    field = rng.standard_normal(grid.shape)
    sigma_cells = correlation_m / grid.resolution_m
    smoothed = _smooth_field_2d(field, sigma_cells)

    smoothed = smoothed - smoothed.mean()
    std = smoothed.std()
    if std > 0:
        smoothed = smoothed / std

    return 1.0 / (1.0 + np.exp(-smoothed))


def classify_habitat(canopy_cover: NDArray[np.float64], n_classes: int = 3) -> NDArray[np.int64]:
    """Threshold a ``canopy_cover`` field into ``n_classes`` equal-width bins.

    Class ``0`` is the least-covered bin (e.g. "open"), class
    ``n_classes - 1`` the most-covered (e.g. "closed canopy"); intermediate
    classes are evenly spaced in cover fraction.

    Args:
        canopy_cover: array of cover fraction in ``[0, 1]``.
        n_classes: number of discrete habitat classes to produce. Must be
            >= 1.

    Returns:
        An integer array (same shape as ``canopy_cover``) with values in
        ``{0, ..., n_classes - 1}``.
    """
    if n_classes < 1:
        raise ValueError(f"n_classes must be >= 1, got {n_classes}")
    if n_classes == 1:
        return np.zeros_like(canopy_cover, dtype=np.int64)

    edges = np.linspace(0.0, 1.0, n_classes + 1)[1:-1]
    return np.digitize(canopy_cover, edges).astype(np.int64)

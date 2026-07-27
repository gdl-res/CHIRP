"""Canopy-height synthesis.

Canopy height (together with habitat, see :mod:`.habitat`) is the primary
driver of vertical source structure and propagation attenuation in the
Milestone-2 Minimum Viable Model; ground terrain may remain flat (see
:mod:`.terrain`).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .grid import Grid, _smooth_field_2d

__all__ = ["synthetic_canopy"]


def synthetic_canopy(
    grid: Grid,
    rng: np.random.Generator,
    mean_height_m: float,
    std_height_m: float,
    correlation_m: float = 50.0,
) -> NDArray[np.float64]:
    """Synthesize a spatially smooth, non-negative canopy-height field.

    A white-noise field is drawn from ``rng``, smoothed with a Gaussian
    kernel of width ``correlation_m`` (converted to grid cells), standardized
    to unit variance, and rescaled to a clipped
    ``Normal(mean_height_m, std_height_m)``-like field. Clipping at zero
    means the realized mean/std can differ slightly from the nominal
    parameters when ``std_height_m`` is large relative to ``mean_height_m``;
    this is an explicit, documented truncation, not a hidden correction.

    Args:
        grid: target raster geometry.
        rng: injected random generator (use the "landscape" seed stream).
        mean_height_m: nominal mean canopy height, in meters. Must be >= 0.
        std_height_m: nominal standard deviation of canopy height, in
            meters. Must be >= 0. ``0`` yields a homogeneous canopy at
            exactly ``mean_height_m``.
        correlation_m: approximate spatial correlation length, in meters.
            Must be > 0.

    Returns:
        A ``grid.shape`` array of canopy height, in meters, everywhere >= 0.
    """
    if mean_height_m < 0:
        raise ValueError(f"mean_height_m must be >= 0, got {mean_height_m}")
    if std_height_m < 0:
        raise ValueError(f"std_height_m must be >= 0, got {std_height_m}")
    if not correlation_m > 0:
        raise ValueError(f"correlation_m must be > 0, got {correlation_m}")

    if std_height_m == 0:
        return np.full(grid.shape, mean_height_m, dtype=np.float64)

    field = rng.standard_normal(grid.shape)
    sigma_cells = correlation_m / grid.resolution_m
    smoothed = _smooth_field_2d(field, sigma_cells)

    smoothed = smoothed - smoothed.mean()
    std = smoothed.std()
    if std > 0:
        smoothed = smoothed / std

    heights = mean_height_m + std_height_m * smoothed
    return np.clip(heights, 0.0, None)

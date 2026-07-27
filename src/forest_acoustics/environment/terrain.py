"""Ground-elevation (terrain) synthesis.

Milestone 2 targets the Minimum Viable Model, which permits flat terrain:
canopy height and habitat (not ground relief) drive vertical structure and
propagation for the first stable release. :func:`flat_terrain` implements
that baseline. :func:`correlated_terrain` is provided so that a spatially
correlated synthetic terrain is selectable later (Priority 5 "alternative ...
real versus synthetic landscape maps" robustness work) without requiring a
new module; :func:`build_environment` in :mod:`.container` does not call it
by default.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .grid import Grid, _smooth_field_2d

__all__ = ["flat_terrain", "correlated_terrain"]


def flat_terrain(grid: Grid) -> NDArray[np.float64]:
    """Zero ground elevation everywhere (the Milestone-2 MVP default)."""
    return np.zeros(grid.shape, dtype=np.float64)


def correlated_terrain(
    grid: Grid,
    rng: np.random.Generator,
    relief_m: float,
    correlation_m: float = 100.0,
) -> NDArray[np.float64]:
    """Synthetic spatially correlated terrain via smoothed Gaussian noise.

    A white-noise field is drawn from ``rng`` and smoothed with a Gaussian
    kernel whose width is ``correlation_m`` (converted to grid cells), then
    rescaled to zero mean and standard deviation ``relief_m``.

    Args:
        grid: target raster geometry.
        rng: injected random generator (use the "landscape" seed stream).
        relief_m: standard deviation of the resulting elevation field, in
            meters. Must be >= 0.
        correlation_m: approximate spatial correlation length, in meters.
            Must be > 0.

    Returns:
        A ``grid.shape`` array of ground elevation, in meters, with mean 0.
    """
    if relief_m < 0:
        raise ValueError(f"relief_m must be >= 0, got {relief_m}")
    if not correlation_m > 0:
        raise ValueError(f"correlation_m must be > 0, got {correlation_m}")

    field = rng.standard_normal(grid.shape)
    sigma_cells = correlation_m / grid.resolution_m
    smoothed = _smooth_field_2d(field, sigma_cells)

    smoothed = smoothed - smoothed.mean()
    std = smoothed.std()
    if std > 0:
        smoothed = smoothed / std
    return smoothed * relief_m

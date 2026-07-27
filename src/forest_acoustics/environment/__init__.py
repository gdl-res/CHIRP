"""Terrain, canopy, habitat, traversability, and ambient noise models.

Milestone 2 (static-station reference pipeline) public API: the
:class:`~.grid.Grid` raster geometry, the :class:`~.container.Environment`
container and its :func:`~.container.build_environment` factory, the
per-field synthesis functions, and the :class:`~.ambient_noise.AmbientNoiseModel`.

Traversability (UGV routing graph) is a separate Milestone-4 concern and is
intentionally not implemented by this module.
"""

from .ambient_noise import AmbientNoiseModel
from .canopy import synthetic_canopy
from .container import Environment, build_environment
from .grid import Grid
from .habitat import classify_habitat, synthetic_canopy_cover
from .terrain import correlated_terrain, flat_terrain

__all__ = [
    "AmbientNoiseModel",
    "Environment",
    "Grid",
    "build_environment",
    "classify_habitat",
    "correlated_terrain",
    "flat_terrain",
    "synthetic_canopy",
    "synthetic_canopy_cover",
]

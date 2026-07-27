"""Terrain, canopy, habitat, traversability, and ambient noise models.

Milestone 2 (static-station reference pipeline) public API: the
:class:`~.grid.Grid` raster geometry, the :class:`~.container.Environment`
container and its :func:`~.container.build_environment` factory, the
per-field synthesis functions, and the :class:`~.ambient_noise.AmbientNoiseModel`.

Milestone 4 adds the UGV traversability field and weighted routing graph
(:mod:`.traversability`): :func:`~.traversability.traversability_field`,
:func:`~.traversability.passable_mask`,
:class:`~.traversability.TraversabilityGraph`, and
:func:`~.traversability.build_traversability_graph`.
"""

from .ambient_noise import AmbientNoiseModel
from .canopy import synthetic_canopy
from .container import Environment, build_environment
from .grid import Grid
from .habitat import classify_habitat, synthetic_canopy_cover
from .terrain import correlated_terrain, flat_terrain
from .traversability import (
    TraversabilityGraph,
    build_traversability_graph,
    passable_mask,
    traversability_field,
)

__all__ = [
    "AmbientNoiseModel",
    "Environment",
    "Grid",
    "TraversabilityGraph",
    "build_environment",
    "build_traversability_graph",
    "classify_habitat",
    "correlated_terrain",
    "flat_terrain",
    "passable_mask",
    "synthetic_canopy",
    "synthetic_canopy_cover",
    "traversability_field",
]

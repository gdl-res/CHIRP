"""Source-to-sensor distance and the minimum-viable received-level model.

Implements the CLAUDE.md "Minimum viable propagation model": 3-D distance,
spherical (or configurable-exponent) spreading, habitat-dependent
attenuation, and additive stochastic propagation variability. Each loss term
is delegated to :mod:`forest_acoustics.acoustics.attenuation` so it remains
independently testable.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .attenuation import atmospheric_loss_db, spreading_loss_db, vegetation_loss_db

__all__ = ["distance_3d_m", "received_level_db"]


def distance_3d_m(
    x1_m: ArrayLike,
    y1_m: ArrayLike,
    z1_m: ArrayLike,
    x2_m: ArrayLike,
    y2_m: ArrayLike,
    z2_m: ArrayLike,
) -> NDArray[np.float64]:
    """Euclidean (3-D) distance between two points, in meters.

    Accepts scalars or :mod:`numpy`-broadcastable arrays for each coordinate.
    """
    x1 = np.asarray(x1_m, dtype=np.float64)
    y1 = np.asarray(y1_m, dtype=np.float64)
    z1 = np.asarray(z1_m, dtype=np.float64)
    x2 = np.asarray(x2_m, dtype=np.float64)
    y2 = np.asarray(y2_m, dtype=np.float64)
    z2 = np.asarray(z2_m, dtype=np.float64)
    return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2)


def received_level_db(
    source_level_db: ArrayLike,
    r_m: ArrayLike,
    *,
    spreading_exponent_db: float,
    air_coef_db_per_m: float,
    veg_coef_db_per_m: float,
    canopy_cover: ArrayLike,
    gen: np.random.Generator | None = None,
    stochastic_sd_db: float = 0.0,
) -> NDArray[np.float64]:
    """Received sound level at the sensor, in dB.

    ``received = source_level - spreading_loss - atmospheric_loss -
    vegetation_loss + eps``, where ``eps ~ Normal(0, stochastic_sd_db)`` is
    drawn from ``gen`` (independently per output element) when ``gen`` is
    not ``None`` and ``stochastic_sd_db > 0``; otherwise ``eps = 0``
    (deterministic).

    Monotonically non-increasing in ``r_m`` whenever ``stochastic_sd_db ==
    0`` (or ``gen is None``) -- this is the Milestone-2 verification target
    for "received level decreases monotonically with distance".
    """
    source = np.asarray(source_level_db, dtype=np.float64)
    r = np.asarray(r_m, dtype=np.float64)

    spreading = spreading_loss_db(r, exponent_db=spreading_exponent_db)
    atmospheric = atmospheric_loss_db(r, air_coef_db_per_m)
    vegetation = vegetation_loss_db(r, veg_coef_db_per_m, canopy_cover)

    level = np.asarray(source - spreading - atmospheric - vegetation, dtype=np.float64)

    if gen is not None and stochastic_sd_db > 0.0:
        eps = gen.normal(0.0, stochastic_sd_db, size=level.shape)
        level = level + eps

    return level

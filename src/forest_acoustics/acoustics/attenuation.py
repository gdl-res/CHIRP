"""Independently testable acoustic-attenuation loss terms.

Each function here returns one interpretable loss term, in dB, of the
Milestone-2 "minimum viable propagation model" decomposition documented in
``CLAUDE.md``::

    received level
    = source level
    - geometric spreading
    - atmospheric absorption
    - vegetation attenuation
    - ... (ground effect, barrier loss, directivity loss: later milestones)
    + stochastic propagation variation

All three functions are pure, vectorized (accept scalars or
:mod:`numpy`-broadcastable arrays), and independently unit-tested for
monotonicity, per the CLAUDE.md verification requirements. They do not read
any configuration object directly; :mod:`forest_acoustics.acoustics.propagation`
is responsible for wiring :class:`~forest_acoustics.config.models.AcousticsCfg`
fields into these positional/keyword arguments.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["atmospheric_loss_db", "spreading_loss_db", "vegetation_loss_db"]


def spreading_loss_db(
    r_m: ArrayLike, exponent_db: float = 20.0, r0_m: float = 1.0
) -> NDArray[np.float64]:
    """Geometric-spreading loss, in dB.

    ``exponent_db * log10(max(r_m, r0_m) / r0_m)``.

    ``exponent_db=20.0`` is spherical spreading (the MVP default);
    ``exponent_db=10.0`` is cylindrical spreading. Distance is clamped to
    ``r0_m`` (a small reference distance, default 1 m) before taking the
    logarithm so that the loss is finite and zero at/inside the reference
    distance rather than diverging to ``-inf`` as ``r_m -> 0``.

    Monotonically non-decreasing in ``r_m`` for ``exponent_db >= 0``.
    """
    r = np.asarray(r_m, dtype=np.float64)
    r_clamped = np.maximum(r, r0_m)
    return exponent_db * np.log10(r_clamped / r0_m)


def atmospheric_loss_db(r_m: ArrayLike, coef_db_per_m: float) -> NDArray[np.float64]:
    """Frequency-independent atmospheric-absorption loss, in dB.

    ``coef_db_per_m * r_m``. Linear (and hence monotonically non-decreasing)
    in path length for ``coef_db_per_m >= 0``.
    """
    r = np.asarray(r_m, dtype=np.float64)
    return coef_db_per_m * r


def vegetation_loss_db(
    r_m: ArrayLike, veg_coef_db_per_m: float, canopy_cover: ArrayLike
) -> NDArray[np.float64]:
    """Vegetation/foliage attenuation loss, in dB.

    ``veg_coef_db_per_m * r_m * canopy_cover``, where ``canopy_cover`` is a
    fractional cover value in ``[0, 1]`` scaling the per-meter coefficient by
    vegetation density along the propagation path.

    MVP path-integration assumption: rather than integrating cover along the
    full source-to-sensor path, callers pass in a single representative
    ``canopy_cover`` value (this module's caller,
    :func:`~forest_acoustics.acoustics.propagation.received_level_db` via
    :func:`~forest_acoustics.acoustics.observe_calls`, uses the cover sampled
    at the path midpoint). This is documented as an explicit MVP
    simplification; a path-integrated extension is listed in CLAUDE.md's
    "Extended propagation model" section.

    Monotonically non-decreasing in both ``r_m`` and ``canopy_cover`` for
    ``veg_coef_db_per_m >= 0``.
    """
    r = np.asarray(r_m, dtype=np.float64)
    cover = np.asarray(canopy_cover, dtype=np.float64)
    return veg_coef_db_per_m * r * cover

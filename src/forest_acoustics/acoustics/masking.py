"""Correct combination of sound levels expressed in decibels.

CLAUDE.md is explicit that acoustic power must be combined correctly and
that decibel values must never be added arithmetically. This module provides
the single sanctioned utility for doing so; every other module in this
package (and in :mod:`forest_acoustics.sensors`) that needs to combine two or
more sound levels (e.g. ambient noise + sensor self-noise) must go through
:func:`combine_levels_db` rather than reimplementing the power-sum.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["combine_levels_db"]


def combine_levels_db(*levels_db: ArrayLike) -> NDArray[np.float64]:
    """Power-sum two or more sound levels expressed in dB.

    ``10 * log10(sum(10 ** (L_i / 10)))`` -- the only physically correct way
    to add sound levels expressed in decibels (they are combined as acoustic
    *power*, not summed arithmetically on the dB scale).

    Arguments may be scalars or :mod:`numpy`-broadcastable arrays; the result
    shape follows normal :mod:`numpy` broadcasting rules.

    ``-inf`` (representing a zero-power/silent contribution, e.g.
    :data:`forest_acoustics.sensors.platform_noise.PLATFORM_NOISE_DB` for a
    static station) is treated as a no-op: ``10 ** (-inf / 10) == 0.0``, so
    combining any level with ``-inf`` returns that level unchanged. Combining
    only ``-inf`` values correctly returns ``-inf``.
    """
    if not levels_db:
        raise ValueError("combine_levels_db requires at least one level")

    arrays = [np.asarray(level, dtype=np.float64) for level in levels_db]
    powers = [np.power(10.0, arr / 10.0) for arr in arrays]
    total_power = powers[0]
    for p in powers[1:]:
        total_power = total_power + p

    with np.errstate(divide="ignore"):
        combined = 10.0 * np.log10(total_power)
    return np.asarray(combined, dtype=np.float64)

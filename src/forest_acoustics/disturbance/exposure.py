"""Instantaneous spatial disturbance-exposure field (math-model doc §7.2-7.3).

A disturbing platform's influence on a caller's behavior is modeled as a
factor in ``[0, 1]`` that decays with horizontal distance from the platform
(a Gaussian spatial kernel, §7.2) and with vertical separation between the
source and the platform (a symmetric Gaussian vertical kernel, §7.3 MVP
form). The product of the two factors is the instantaneous exposure used by
:mod:`.suppression` to scale the maximum suppression amplitude.

Vertical-kernel assumption (explicit, per CLAUDE.md "Transparent
assumptions"): :func:`vertical_sensitivity` uses a single symmetric Gaussian
in ``|source_z - platform_z|``, i.e. a source exactly at the platform's
altitude is maximally exposed regardless of whether the platform is a
ground-based UGV or an airborne UAV. Math-model doc §7.3 anticipates
platform-specific (UAV vs. UGV) vertical forms as a later extension; this
module implements only the shared MVP symmetric kernel so both platform
types can be exercised from the same code path until that extension lands.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["exposure_factor", "horizontal_decay", "vertical_sensitivity"]


def horizontal_decay(distance_m: ArrayLike, radius_m: float) -> NDArray[np.float64]:
    """Gaussian horizontal spatial-decay kernel (§7.2, eq. 42).

    ``exp(-distance_m**2 / (2 * radius_m**2))``. Equal to ``1.0`` at
    ``distance_m == 0`` and monotonically decreasing in
    ``abs(distance_m)``; always in ``[0, 1]``.

    Args:
        distance_m: horizontal distance(s) between source and platform,
            meters. Scalar or array; may be negative (only magnitude
            matters, since the kernel is squared).
        radius_m: disturbance spatial-decay scale, meters (``R`` in §7;
            ``DisturbanceCfg.radius_m``). Must be ``> 0``.

    Returns:
        Array (matching ``distance_m``'s shape) of decay factors in
        ``[0, 1]``.
    """
    d = np.asarray(distance_m, dtype=np.float64)
    return np.exp(-(d**2) / (2.0 * radius_m**2))


def vertical_sensitivity(
    source_z_m: ArrayLike, platform_z_m: ArrayLike, vertical_scale_m: float
) -> NDArray[np.float64]:
    """Symmetric Gaussian vertical-sensitivity kernel (§7.3 MVP form).

    ``exp(-((source_z_m - platform_z_m)**2) / (2 * vertical_scale_m**2))``.
    Equal to ``1.0`` when the source and platform are at the same height and
    monotonically decreasing in the absolute vertical separation; always in
    ``(0, 1]``.

    This is the MVP symmetric-Gaussian vertical kernel: it treats a source
    below the platform the same as one above it. Math-model doc §7.3's
    UAV/UGV-specific asymmetric forms (e.g. penalizing understory exposure
    to an overhead UAV differently from canopy exposure to a ground-based
    UGV) are a documented later extension, not implemented here.

    Args:
        source_z_m: source (call) height(s) above local ground, meters.
        platform_z_m: platform height(s) above local ground, meters.
        vertical_scale_m: vertical decay length, meters
            (``DisturbanceCfg.vertical_scale_m``). Must be ``> 0``.

    Returns:
        Array (broadcasting ``source_z_m`` and ``platform_z_m``) of
        sensitivity factors in ``(0, 1]``.
    """
    src_z = np.asarray(source_z_m, dtype=np.float64)
    plat_z = np.asarray(platform_z_m, dtype=np.float64)
    dz = src_z - plat_z
    return np.exp(-(dz**2) / (2.0 * vertical_scale_m**2))


def exposure_factor(
    distance_m: ArrayLike,
    source_z_m: ArrayLike,
    platform_z_m: ArrayLike,
    radius_m: float,
    vertical_scale_m: float,
) -> NDArray[np.float64]:
    """Combined instantaneous exposure factor: horizontal x vertical kernel.

    ``horizontal_decay(distance_m, radius_m) *
    vertical_sensitivity(source_z_m, platform_z_m, vertical_scale_m)``,
    always in ``[0, 1]`` and maximal (``1.0``) when the source is
    horizontally coincident with the platform and at the same height.

    Args:
        distance_m: horizontal distance(s) between source and platform,
            meters (see :func:`horizontal_decay`).
        source_z_m: source (call) height(s) above local ground, meters.
        platform_z_m: platform height(s) above local ground, meters.
        radius_m: disturbance spatial-decay scale, meters. Must be ``> 0``.
        vertical_scale_m: vertical decay length, meters. Must be ``> 0``.

    Returns:
        Array (broadcasting the inputs) of exposure factors in ``[0, 1]``.
    """
    h = horizontal_decay(distance_m, radius_m)
    v = vertical_sensitivity(source_z_m, platform_z_m, vertical_scale_m)
    return h * v

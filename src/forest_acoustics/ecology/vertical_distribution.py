"""Truncated-normal vertical (height-above-ground) source distribution.

CLAUDE.md ("Vertical source distribution") requires the source height to be
relative to local terrain and constrained by local canopy where applicable,
and to never exceed local canopy or fall below the guild's configured
minimum height.

No `scipy` dependency is available in this project (see `pyproject.toml`),
so the truncated normal is realized by rejection sampling against the
injected generator rather than an inverse-CDF (`scipy.stats.truncnorm`)
approach. A bounded number of rejection rounds is used; any residual
unresolved draws (a practical impossibility except in pathological
sd_m/bounds combinations) are clipped into range as a safety net so the
"never exceed canopy / never below z_min_m" invariant always holds exactly.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from forest_acoustics.config import VerticalCfg

__all__ = ["sample_source_height"]

#: Maximum number of rejection-sampling rounds before falling back to
#: clipping any still-unresolved draws into range.
_MAX_REJECTION_ROUNDS = 200


def sample_source_height(
    vertical: VerticalCfg,
    canopy_height_m: ArrayLike,
    gen: np.random.Generator,
    size: int | Sequence[int] | None = None,
) -> NDArray[np.float64]:
    """Draw source height(s) above local ground from a truncated Normal.

    The distribution is ``Normal(vertical.mean_m, vertical.sd_m)`` truncated
    to ``[vertical.z_min_m, min(vertical.z_max_m, canopy_height_m)]``: the
    upper bound is capped, per output element, by the local canopy height so
    a sampled source is never placed above the canopy actually present at
    its location.

    Args:
        vertical: the guild's vertical-distribution configuration.
        canopy_height_m: local canopy height(s) above ground, in meters.
            May be a scalar or an array; height above ground, per the
            `Environment` convention (already ground-relative, so no ground
            elevation offset is added here).
        gen: an injected random generator (never the numpy global RNG).
        size: output shape. If ``None``, the output shape matches
            ``canopy_height_m``'s (broadcast) shape -- i.e. one draw per
            input element. If given, ``canopy_height_m`` is broadcast to
            ``size`` first (this supports e.g. a scalar canopy height with a
            batch ``size``).

    Returns:
        An array of heights above local ground, in meters, guaranteed to lie
        within ``[z_min_m, min(z_max_m, local canopy)]`` everywhere
        (``sd_m == 0`` returns the guild mean clipped into that range).
    """
    canopy = np.asarray(canopy_height_m, dtype=np.float64)
    if size is None:
        out_shape: tuple[int, ...] = canopy.shape
        canopy_b = canopy
    else:
        out_shape = (size,) if isinstance(size, int) else tuple(size)
        canopy_b = np.broadcast_to(canopy, out_shape)

    lower = np.full(out_shape, vertical.z_min_m, dtype=np.float64)
    upper = np.minimum(vertical.z_max_m, canopy_b)
    # Guard against a local canopy below z_min_m (e.g. a sparse/short-canopy
    # cell for a guild whose minimum height sits above it): collapse to the
    # single feasible point z_min_m rather than producing an empty interval.
    upper = np.maximum(upper, lower)

    if vertical.sd_m == 0.0:
        mean = np.full(out_shape, vertical.mean_m, dtype=np.float64)
        return np.clip(mean, lower, upper)

    result = gen.normal(vertical.mean_m, vertical.sd_m, size=out_shape)
    for _ in range(_MAX_REJECTION_ROUNDS):
        within = (result >= lower) & (result <= upper)
        pending = ~within
        n_pending = int(np.count_nonzero(pending))
        if n_pending == 0:
            break
        result[pending] = gen.normal(vertical.mean_m, vertical.sd_m, size=n_pending)
    else:
        pending = (result < lower) | (result > upper)
        if np.any(pending):
            result[pending] = np.clip(result[pending], lower[pending], upper[pending])

    return result

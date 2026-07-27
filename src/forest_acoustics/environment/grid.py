"""Regular raster grid geometry shared by every environment field.

A :class:`Grid` fixes the mapping between continuous world coordinates
(meters, origin at the lower-left corner of the surveyed rectangle) and the
integer ``(row, col)`` indices of the 2-D arrays that back
:class:`forest_acoustics.environment.container.Environment`. All field arrays
in this package use ``shape == (ny, nx)`` (row-major, y first) so that they
can be indexed and displayed like a raster/image.

This module also hosts a small, dependency-free Gaussian smoothing helper
(:func:`_smooth_field_2d`) used by :mod:`terrain`, :mod:`canopy`, and
:mod:`habitat` to synthesize spatially correlated random fields without a
``scipy`` dependency. It is private (leading underscore, not exported from
``forest_acoustics.environment``) because it is an implementation detail
shared across sibling modules rather than part of the public environment API.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["Grid"]


@dataclass(frozen=True)
class Grid:
    """A regular, axis-aligned raster grid over a ``width_m`` x ``height_m`` area.

    Attributes:
        width_m: extent of the surveyed area along x, in meters (> 0).
        height_m: extent of the surveyed area along y, in meters (> 0).
        resolution_m: edge length of one (square) grid cell, in meters (> 0).

    Notes:
        ``nx``/``ny`` are computed as ``round(width_m / resolution_m)`` and
        ``round(height_m / resolution_m)``. Callers that construct a `Grid`
        from a :class:`~forest_acoustics.config.models.EnvironmentCfg` get an
        evenly-divisible extent for free, because
        :func:`forest_acoustics.config.validation.validate_config` already
        enforces that ``width_m``/``height_m`` are (near-)evenly divisible by
        ``resolution_m``. `Grid` itself does not re-enforce that constraint
        (it tolerates a non-evenly-divisible extent by rounding), so it
        remains usable outside the config-driven path.
    """

    width_m: float
    height_m: float
    resolution_m: float

    def __post_init__(self) -> None:
        if not self.width_m > 0:
            raise ValueError(f"width_m must be > 0, got {self.width_m}")
        if not self.height_m > 0:
            raise ValueError(f"height_m must be > 0, got {self.height_m}")
        if not self.resolution_m > 0:
            raise ValueError(f"resolution_m must be > 0, got {self.resolution_m}")

    @property
    def nx(self) -> int:
        """Number of grid columns (x direction)."""
        return round(self.width_m / self.resolution_m)

    @property
    def ny(self) -> int:
        """Number of grid rows (y direction)."""
        return round(self.height_m / self.resolution_m)

    @property
    def shape(self) -> tuple[int, int]:
        """Array shape ``(ny, nx)`` used by every environment field."""
        return (self.ny, self.nx)

    @property
    def cell_area_m2(self) -> float:
        """Area of one grid cell, in square meters."""
        return self.resolution_m**2

    def world_to_index(
        self, x_m: ArrayLike, y_m: ArrayLike
    ) -> tuple[int, int] | tuple[NDArray[np.intp], NDArray[np.intp]]:
        """Map world coordinates to ``(ix, iy)`` cell indices.

        Indices are clipped to ``[0, nx-1]`` / ``[0, ny-1]`` so that points
        slightly outside the surveyed rectangle (e.g. from floating-point
        roundoff, or an animal/platform position exactly on the boundary)
        still resolve to the nearest valid cell rather than raising or
        wrapping. Use :meth:`in_bounds` to detect genuinely out-of-range
        points before calling this method if that distinction matters.

        Accepts scalars or numpy arrays for ``x_m``/``y_m``; returns a
        matching scalar-int or array-of-int pair.
        """
        x_arr = np.asarray(x_m, dtype=np.float64)
        y_arr = np.asarray(y_m, dtype=np.float64)
        ix = np.clip(np.floor(x_arr / self.resolution_m).astype(np.intp), 0, self.nx - 1)
        iy = np.clip(np.floor(y_arr / self.resolution_m).astype(np.intp), 0, self.ny - 1)
        if np.ndim(x_m) == 0 and np.ndim(y_m) == 0:
            return int(ix), int(iy)
        return ix, iy

    def index_to_world(
        self, ix: ArrayLike, iy: ArrayLike
    ) -> tuple[float, float] | tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Map ``(ix, iy)`` cell indices to their cell-center world coordinates.

        Accepts scalars or numpy arrays; returns a matching scalar-float or
        array-of-float pair.
        """
        ix_arr = np.asarray(ix, dtype=np.float64)
        iy_arr = np.asarray(iy, dtype=np.float64)
        x = (ix_arr + 0.5) * self.resolution_m
        y = (iy_arr + 0.5) * self.resolution_m
        if np.ndim(ix) == 0 and np.ndim(iy) == 0:
            return float(x), float(y)
        return x, y

    def in_bounds(self, x_m: ArrayLike, y_m: ArrayLike) -> bool | NDArray[np.bool_]:
        """Return whether ``(x_m, y_m)`` falls strictly inside the surveyed rectangle.

        Unlike :meth:`world_to_index`, this method does not clip: points on
        or beyond the far edge (``x_m >= width_m`` or ``y_m >= height_m``) or
        with a negative coordinate are reported as out of bounds.
        """
        x_arr = np.asarray(x_m, dtype=np.float64)
        y_arr = np.asarray(y_m, dtype=np.float64)
        result = (x_arr >= 0.0) & (x_arr < self.width_m) & (y_arr >= 0.0) & (y_arr < self.height_m)
        if np.ndim(x_m) == 0 and np.ndim(y_m) == 0:
            return bool(result)
        return result


def _gaussian_kernel_1d(sigma_cells: float) -> NDArray[np.float64]:
    """A normalized 1-D Gaussian kernel with a +/-3-sigma radius (>= 1 cell)."""
    radius = max(1, int(round(3.0 * sigma_cells)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma_cells) ** 2)
    kernel_sum = kernel.sum()
    return kernel / kernel_sum


def _convolve_axis(
    field: NDArray[np.float64], kernel: NDArray[np.float64], axis: int
) -> NDArray[np.float64]:
    """1-D convolution of ``field`` with ``kernel`` along ``axis``, same-size output.

    Uses reflect padding so that edge cells are not artificially darkened
    (biased toward zero) relative to interior cells, then a "valid"
    convolution so the output shape exactly matches the input shape.
    """
    radius = (len(kernel) - 1) // 2
    pad_width = [(0, 0), (0, 0)]
    pad_width[axis] = (radius, radius)
    padded = np.pad(field, pad_width, mode="reflect")
    return np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="valid"), axis, padded)


def _smooth_field_2d(field: NDArray[np.float64], sigma_cells: float) -> NDArray[np.float64]:
    """Separable Gaussian blur of a 2-D field, in units of grid cells.

    ``sigma_cells <= 0`` returns an unmodified copy (no smoothing / white
    noise passthrough), which lets callers pass a degenerate correlation
    length without a special case.
    """
    if sigma_cells <= 0:
        return np.array(field, dtype=np.float64, copy=True)
    kernel = _gaussian_kernel_1d(sigma_cells)
    smoothed = _convolve_axis(field, kernel, axis=1)
    smoothed = _convolve_axis(smoothed, kernel, axis=0)
    return smoothed

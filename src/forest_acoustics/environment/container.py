"""The vectorized forest-environment container queried by downstream modules.

:class:`Environment` bundles a :class:`~.grid.Grid` with the raster fields
(ground elevation, canopy height, habitat class, canopy cover) and the
ambient-noise model for one scenario, and exposes vectorized "query at a
world position" methods so that ecology, acoustics, and platform code never
touches raw array indexing directly. :func:`build_environment` is the single
factory downstream code should call to construct one from a resolved
:class:`~forest_acoustics.config.models.RunConfig`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .ambient_noise import AmbientNoiseModel
from .canopy import synthetic_canopy
from .grid import Grid
from .habitat import classify_habitat, synthetic_canopy_cover
from .terrain import flat_terrain

if TYPE_CHECKING:
    from forest_acoustics.config.models import RunConfig
    from forest_acoustics.simulation.seeds import SeedManager

__all__ = ["Environment", "build_environment"]

#: Fallback ambient-noise parameters used when a `RunConfig`'s
#: `acoustics.ambient_noise` is absent (e.g. an older config predating that
#: optional field) or explicitly `None`. Matches the "documented defaults"
#: called for in this module's task contract.
_DEFAULT_AMBIENT_BASE_DB = 35.0
_DEFAULT_AMBIENT_DIEL_AMPLITUDE_DB = 0.0
_DEFAULT_AMBIENT_STOCHASTIC_SD_DB = 0.0

#: Default spatial correlation lengths for the synthetic canopy-height and
#: canopy-cover random fields. Not yet exposed as config fields; documented
#: here as an explicit MVP assumption.
_DEFAULT_CANOPY_CORRELATION_M = 50.0
_DEFAULT_HABITAT_CORRELATION_M = 50.0

#: Default number of discrete habitat classes derived from canopy_cover.
_DEFAULT_N_HABITAT_CLASSES = 3


@dataclass
class Environment:
    """Spatially aligned forest-environment fields for one scenario.

    All raster attributes share ``grid.shape == (ny, nx)``.

    Attributes:
        grid: the raster geometry shared by every field.
        ground_elevation_m: ground elevation, in meters (flat/zero for the
            Milestone-2 MVP baseline).
        canopy_height_m: canopy height above local ground, in meters.
            Always >= 0.
        habitat_class: coarse integer habitat/land-cover class, derived from
            ``canopy_cover`` by thresholding.
        canopy_cover: fractional canopy cover in ``[0, 1]``. This is *the*
            habitat covariate used by occupancy models and vegetation
            attenuation.
        ambient_noise: the ambient-noise model for this scenario.
    """

    grid: Grid
    ground_elevation_m: NDArray[np.float64]
    canopy_height_m: NDArray[np.float64]
    habitat_class: NDArray[np.int64]
    canopy_cover: NDArray[np.float64]
    ambient_noise: AmbientNoiseModel

    def __post_init__(self) -> None:
        shape = self.grid.shape
        for name, arr in (
            ("ground_elevation_m", self.ground_elevation_m),
            ("canopy_height_m", self.canopy_height_m),
            ("habitat_class", self.habitat_class),
            ("canopy_cover", self.canopy_cover),
        ):
            if arr.shape != shape:
                raise ValueError(
                    f"Environment.{name} has shape {arr.shape}, expected grid.shape {shape}"
                )
        if np.any(self.canopy_height_m < 0):
            raise ValueError("Environment.canopy_height_m must be >= 0 everywhere")
        if np.any(self.canopy_cover < 0.0) or np.any(self.canopy_cover > 1.0):
            raise ValueError("Environment.canopy_cover must be in [0, 1] everywhere")

    def _sample_at(self, field: NDArray[np.generic], x_m: ArrayLike, y_m: ArrayLike) -> np.ndarray:
        ix, iy = self.grid.world_to_index(x_m, y_m)
        return field[iy, ix]

    def ground_elevation_m_at(self, x_m: ArrayLike, y_m: ArrayLike) -> np.ndarray:
        """Ground elevation, in meters, at the cell containing ``(x_m, y_m)``."""
        return self._sample_at(self.ground_elevation_m, x_m, y_m)

    def canopy_height_m_at(self, x_m: ArrayLike, y_m: ArrayLike) -> np.ndarray:
        """Canopy height, in meters, at the cell containing ``(x_m, y_m)``."""
        return self._sample_at(self.canopy_height_m, x_m, y_m)

    def canopy_cover_at(self, x_m: ArrayLike, y_m: ArrayLike) -> np.ndarray:
        """Canopy cover fraction (``[0, 1]``) at the cell containing ``(x_m, y_m)``."""
        return self._sample_at(self.canopy_cover, x_m, y_m)

    def habitat_class_at(self, x_m: ArrayLike, y_m: ArrayLike) -> np.ndarray:
        """Integer habitat class at the cell containing ``(x_m, y_m)``."""
        return self._sample_at(self.habitat_class, x_m, y_m)

    @overload
    def ambient_noise_db(
        self,
        center_frequency_hz: float,
        x_m: float,
        y_m: float,
        t_s: float,
        rng: np.random.Generator | None = None,
    ) -> float: ...
    @overload
    def ambient_noise_db(
        self,
        center_frequency_hz: ArrayLike,
        x_m: ArrayLike,
        y_m: ArrayLike,
        t_s: ArrayLike,
        rng: np.random.Generator | None = None,
    ) -> NDArray[np.float64]: ...

    def ambient_noise_db(
        self,
        center_frequency_hz: ArrayLike,
        x_m: ArrayLike,
        y_m: ArrayLike,
        t_s: ArrayLike,
        rng: np.random.Generator | None = None,
    ) -> float | NDArray[np.float64]:
        """Total ambient noise level, in dB, at a band/location/time.

        Delegates the time-of-day and stochastic terms to
        ``self.ambient_noise.level_db``. The Milestone-2 MVP ambient-noise
        model is spatially homogeneous: ``x_m``/``y_m`` are accepted (and
        broadcast into the output shape) for API stability with future
        habitat-dependent noise, but do not currently change the returned
        value. Deterministic (mean-only) when ``rng`` is ``None``.
        """
        x_arr = np.asarray(x_m, dtype=np.float64)
        y_arr = np.asarray(y_m, dtype=np.float64)

        level = self.ambient_noise.level_db(center_frequency_hz, t_s, rng=rng)
        # Fold x_m/y_m's shape into the broadcast without altering the
        # (currently spatially homogeneous) value; see docstring above.
        level_arr = np.asarray(level, dtype=np.float64) + 0.0 * x_arr + 0.0 * y_arr

        scalar_input = (
            np.ndim(center_frequency_hz) == 0
            and np.ndim(x_m) == 0
            and np.ndim(y_m) == 0
            and np.ndim(t_s) == 0
        )
        if scalar_input:
            return float(level_arr)
        return level_arr


def build_environment(
    cfg: RunConfig,
    sm: SeedManager,
    *,
    gen: np.random.Generator | None = None,
) -> Environment:
    """Construct an :class:`Environment` from a resolved config and seed manager.

    All stochastic synthesis (canopy height, canopy cover) draws from a single
    generator, in a fixed order (canopy height, then canopy cover), so that
    repeated calls with a fresh
    :class:`~forest_acoustics.simulation.seeds.SeedManager` constructed with
    the same ``master_seed`` are bit-for-bit reproducible.

    ``gen`` defaults to the legacy positional stream ``sm.generator("landscape")``.
    The corrected model passes ``sm.stream("truth/landscape")`` instead, so that
    landscape synthesis lives in the truth namespace family alongside the rest
    of the shared latent state. Draw order is identical either way, so this
    argument changes *which* stream is consumed, never how much of it.

    Terrain is currently always flat (:func:`~.terrain.flat_terrain`); see
    :mod:`.terrain` for the spatially-correlated alternative available to
    later robustness experiments.

    Ambient-noise parameters are read defensively from
    ``cfg.acoustics.ambient_noise`` via ``getattr`` (rather than importing
    ``AmbientNoiseCfg`` by name) so this module keeps working regardless of
    whether that optional field exists on the installed config schema;
    missing/`None` falls back to the documented defaults in this module
    (``base_db=35.0``, ``diel_amplitude_db=0.0``, ``stochastic_sd_db=0.0``).
    """
    grid = Grid(
        width_m=cfg.environment.width_m,
        height_m=cfg.environment.height_m,
        resolution_m=cfg.environment.resolution_m,
    )
    rng = sm.generator("landscape") if gen is None else gen

    ground_elevation_m = flat_terrain(grid)

    canopy_height_m = synthetic_canopy(
        grid,
        rng,
        mean_height_m=cfg.environment.canopy.mean_height_m,
        std_height_m=cfg.environment.canopy.std_height_m,
        correlation_m=_DEFAULT_CANOPY_CORRELATION_M,
    )

    canopy_cover = synthetic_canopy_cover(
        grid,
        rng,
        correlation_m=_DEFAULT_HABITAT_CORRELATION_M,
    )
    habitat_class = classify_habitat(canopy_cover, n_classes=_DEFAULT_N_HABITAT_CLASSES)

    ambient_cfg = getattr(cfg.acoustics, "ambient_noise", None)
    base_db = getattr(ambient_cfg, "base_db", _DEFAULT_AMBIENT_BASE_DB)
    diel_amplitude_db = getattr(
        ambient_cfg, "diel_amplitude_db", _DEFAULT_AMBIENT_DIEL_AMPLITUDE_DB
    )
    stochastic_sd_db = getattr(ambient_cfg, "stochastic_sd_db", _DEFAULT_AMBIENT_STOCHASTIC_SD_DB)
    ambient_noise = AmbientNoiseModel(
        base_db=base_db,
        diel_amplitude_db=diel_amplitude_db,
        stochastic_sd_db=stochastic_sd_db,
    )

    return Environment(
        grid=grid,
        ground_elevation_m=ground_elevation_m,
        canopy_height_m=canopy_height_m,
        habitat_class=habitat_class,
        canopy_cover=canopy_cover,
        ambient_noise=ambient_noise,
    )

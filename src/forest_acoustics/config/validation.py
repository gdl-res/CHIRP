"""Cross-field validation for a fully-constructed :class:`RunConfig`.

Single-field positivity/range checks live as pydantic field validators in
:mod:`forest_acoustics.config.models` and run automatically at construction
time. This module checks invariants that span more than one field (e.g. grid
divisibility) or more than one section (e.g. "at least one platform
enabled"). It is safe to call even though many of the simple checks below
are already unreachable-if-violated via pydantic, because it also guards
against a `RunConfig` built directly (bypassing YAML loading).
"""

from __future__ import annotations

import math

from .models import RunConfig


class ConfigError(Exception):
    """Raised when a resolved :class:`RunConfig` fails cross-field validation."""


def _check_grid_divisibility(extent_m: float, resolution_m: float, *, axis: str) -> None:
    if resolution_m <= 0:
        raise ConfigError(f"environment.resolution_m must be > 0, got {resolution_m}")
    remainder = math.fmod(extent_m, resolution_m)
    # `remainder` is near 0 (or near `resolution_m`, i.e. one cell short of
    # dividing evenly due to floating-point rounding) when the grid extent
    # is an integer number of cells.
    near_zero = math.isclose(remainder, 0.0, abs_tol=1e-6)
    near_full_cell = math.isclose(remainder, resolution_m, abs_tol=1e-6)
    if not (near_zero or near_full_cell):
        raise ConfigError(
            f"environment.{axis}_m ({extent_m}) must be (near-)evenly divisible "
            f"by environment.resolution_m ({resolution_m}); remainder={remainder}"
        )


def validate_config(cfg: RunConfig) -> None:
    """Validate cross-field invariants on a resolved :class:`RunConfig`.

    Raises:
        ConfigError: if any invariant is violated.
    """
    env = cfg.environment
    sim = cfg.simulation

    if not env.resolution_m > 0:
        raise ConfigError(f"environment.resolution_m must be > 0, got {env.resolution_m}")
    if not env.width_m > 0:
        raise ConfigError(f"environment.width_m must be > 0, got {env.width_m}")
    if not env.height_m > 0:
        raise ConfigError(f"environment.height_m must be > 0, got {env.height_m}")

    _check_grid_divisibility(env.width_m, env.resolution_m, axis="width")
    _check_grid_divisibility(env.height_m, env.resolution_m, axis="height")

    if not sim.timestep_s > 0:
        raise ConfigError(f"simulation.timestep_s must be > 0, got {sim.timestep_s}")
    if not sim.duration_s > 0:
        raise ConfigError(f"simulation.duration_s must be > 0, got {sim.duration_s}")
    if sim.replications < 1:
        raise ConfigError(f"simulation.replications must be >= 1, got {sim.replications}")
    if sim.master_seed < 0:
        raise ConfigError(f"simulation.master_seed must be >= 0, got {sim.master_seed}")

    if env.canopy.std_height_m < 0:
        raise ConfigError(
            f"environment.canopy.std_height_m must be >= 0, got {env.canopy.std_height_m}"
        )

    platforms = cfg.platforms
    if not (platforms.static.enabled or platforms.uav.enabled or platforms.ugv.enabled):
        raise ConfigError("at least one platform (static, uav, ugv) must be enabled")

    # NOTE: Milestone 1's `configs/defaults/base.yaml` ships `platforms.static`
    # (and uav/ugv) as `enabled: true` with `config: null`, and existing M1
    # tests load that default verbatim and assert it validates successfully.
    # A hard "static enabled => config must be set" cross-check would break
    # that already-passing M1 behavior, so it is intentionally NOT enforced
    # here. Milestone-2 scenario configs (e.g. configs/experiments/m2_static.yaml)
    # instead set `platforms.static.config` explicitly by convention, and
    # `StaticStationCfg.from_yaml` will raise if that path is missing/invalid
    # when a downstream module actually resolves it.

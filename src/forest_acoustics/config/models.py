"""Pydantic v2 configuration schema for `forest_acoustics`.

Units follow the project-wide SI convention: every scalar field name carries
an explicit unit suffix (``_s`` seconds, ``_m`` meters, ``_db`` decibels,
etc.) and values are expected to already be in that unit at this boundary.
No implicit unit conversion is performed here.

All models forbid unknown fields (``extra="forbid"``) so that a typo in a
YAML configuration fails loudly instead of being silently ignored.

Simple, single-field positivity/range checks live here as pydantic field
validators. Checks that involve more than one field (e.g. grid divisibility,
"at least one platform enabled") live in
:mod:`forest_acoustics.config.validation`.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, field_validator


class BudgetType(str, Enum):  # noqa: UP042 -- public API contract requires (str, Enum)
    """Resource-matching budget used to compare platforms fairly.

    Never combine these into a single unspecified notion of fairness; every
    experiment result must state which of these was used.
    """

    equal_cost = "equal_cost"
    equal_operating_cost = "equal_operating_cost"
    equal_time = "equal_time"
    equal_energy = "equal_energy"
    equal_labor = "equal_labor"
    equal_audio = "equal_audio"
    equal_sensor_hours = "equal_sensor_hours"


class StrictModel(BaseModel):
    """Base class: reject unknown fields for every config section."""

    model_config = ConfigDict(extra="forbid")


class SimulationCfg(StrictModel):
    """Top-level simulation control parameters."""

    duration_s: float
    timestep_s: float
    master_seed: int
    replications: int

    @field_validator("duration_s")
    @classmethod
    def _duration_positive(cls, v: float) -> float:
        if not v > 0:
            raise ValueError("duration_s must be > 0")
        return v

    @field_validator("timestep_s")
    @classmethod
    def _timestep_positive(cls, v: float) -> float:
        if not v > 0:
            raise ValueError("timestep_s must be > 0")
        return v

    @field_validator("replications")
    @classmethod
    def _replications_at_least_one(cls, v: int) -> int:
        if v < 1:
            raise ValueError("replications must be >= 1")
        return v

    @field_validator("master_seed")
    @classmethod
    def _seed_nonnegative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("master_seed must be >= 0")
        return v


class CanopyCfg(StrictModel):
    """Homogeneous canopy-height statistics."""

    mean_height_m: float
    std_height_m: float

    @field_validator("mean_height_m")
    @classmethod
    def _mean_height_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("mean_height_m must be >= 0")
        return v

    @field_validator("std_height_m")
    @classmethod
    def _std_height_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("std_height_m must be >= 0")
        return v


class EnvironmentCfg(StrictModel):
    """Forest environment / landscape configuration."""

    map_type: str
    width_m: float
    height_m: float
    resolution_m: float
    traversability: str
    canopy: CanopyCfg

    @field_validator("width_m", "height_m", "resolution_m")
    @classmethod
    def _grid_dims_positive(cls, v: float) -> float:
        if not v > 0:
            raise ValueError("width_m, height_m, and resolution_m must all be > 0")
        return v


class CommunityCfg(StrictModel):
    """Species/guild community composition."""

    composition: str
    species_config: str | None = None


class AcousticsCfg(StrictModel):
    """Acoustic propagation and ambient-noise model selection."""

    propagation_model: str
    stochastic_sd_db: float
    ambient_noise_model: str

    @field_validator("stochastic_sd_db")
    @classmethod
    def _stochastic_sd_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("stochastic_sd_db must be >= 0")
        return v


class DisturbanceCfg(StrictModel):
    """Behavioral-disturbance and acoustic-masking toggles."""

    enabled: bool
    behavioral_suppression: bool
    masking: bool


class PlatformCfg(StrictModel):
    """Per-platform enable flag and optional platform-specific config path."""

    enabled: bool
    config: str | None = None


class PlatformsCfg(StrictModel):
    """The three (soon: four, with hybrid) platform configurations."""

    static: PlatformCfg
    uav: PlatformCfg
    ugv: PlatformCfg


class ExperimentCfg(StrictModel):
    """Experiment-level priority, budget matching, and output location."""

    priority: int
    budget_type: BudgetType
    output_dir: str

    @field_validator("priority")
    @classmethod
    def _priority_nonnegative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("priority must be >= 0")
        return v


class RunConfig(StrictModel):
    """Top-level, fully-resolved configuration for one experiment run."""

    simulation: SimulationCfg
    environment: EnvironmentCfg
    community: CommunityCfg
    acoustics: AcousticsCfg
    disturbance: DisturbanceCfg
    platforms: PlatformsCfg
    experiment: ExperimentCfg

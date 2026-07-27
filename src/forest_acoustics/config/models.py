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
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator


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


class AmbientNoiseCfg(StrictModel):
    """Frequency-agnostic (species-band) ambient noise level statistics.

    ``base_db`` is the mean ambient noise level (may be any sign in principle
    for a normalized/relative reference, though in practice an SPL-referenced
    value); ``diel_amplitude_db`` and ``stochastic_sd_db`` must be
    non-negative.
    """

    base_db: float
    diel_amplitude_db: float = 0.0
    stochastic_sd_db: float = 0.0

    @field_validator("diel_amplitude_db", "stochastic_sd_db")
    @classmethod
    def _nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("diel_amplitude_db and stochastic_sd_db must be >= 0")
        return v


class AcousticsCfg(StrictModel):
    """Acoustic propagation and ambient-noise model selection.

    The Milestone-2 "minimum viable propagation model" fields
    (``spreading_exponent_db`` onward) all carry defaults so that Milestone-1
    configurations that omit them continue to load unchanged.
    """

    propagation_model: str
    stochastic_sd_db: float
    ambient_noise_model: str

    #: Geometric-spreading law exponent expressed in the usual "dB per decade
    #: of distance" convention: 20.0 => spherical spreading, 10.0 => cylindrical.
    spreading_exponent_db: float = 20.0
    #: Additional frequency-independent atmospheric absorption, dB per meter.
    air_absorption_db_per_m: float = 0.0
    #: Additional vegetation/foliage attenuation, dB per meter of path length.
    veg_attenuation_db_per_m: float = 0.0
    #: Logistic detection-probability model intercept: logit(p_detect) =
    #: detection_beta0 + detection_beta1 * snr_db.
    detection_beta0: float = -5.0
    #: Logistic detection-probability model SNR slope (expected > 0: higher
    #: SNR increases detection probability).
    detection_beta1: float = 0.5
    #: Optional structured ambient-noise model; when None, downstream code
    #: falls back to a documented default derived from ``ambient_noise_model``.
    ambient_noise: AmbientNoiseCfg | None = None

    @field_validator("stochastic_sd_db")
    @classmethod
    def _stochastic_sd_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("stochastic_sd_db must be >= 0")
        return v

    @field_validator("air_absorption_db_per_m", "veg_attenuation_db_per_m")
    @classmethod
    def _attenuation_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("air_absorption_db_per_m and veg_attenuation_db_per_m must be >= 0")
        return v


class DisturbanceCfg(StrictModel):
    """Behavioral-disturbance and acoustic-masking toggles and parameters.

    The Milestone-3 numeric fields (``suppression_amplitude`` onward) all
    carry defaults so that Milestone-1/2 configurations that omit them
    continue to load unchanged.
    """

    enabled: bool
    behavioral_suppression: bool
    masking: bool

    #: Maximum fractional call-rate suppression at zero distance from a
    #: disturbing platform (A in math-model doc §7; 0 = no suppression,
    #: 1 = complete suppression at the source location).
    suppression_amplitude: float = 0.0
    #: Disturbance spatial decay scale, meters (R in §7).
    radius_m: float = 50.0
    #: Post-departure exponential recovery time constant, seconds (tau in §7).
    recovery_time_s: float = 300.0
    #: Vertical decay length for guild-dependent disturbance sensitivity,
    #: meters.
    vertical_scale_m: float = 20.0

    @field_validator("suppression_amplitude")
    @classmethod
    def _suppression_amplitude_in_range(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"suppression_amplitude must be in [0, 1], got {v}")
        return v

    @field_validator("radius_m")
    @classmethod
    def _radius_positive(cls, v: float) -> float:
        if not v > 0:
            raise ValueError(f"radius_m must be > 0, got {v}")
        return v

    @field_validator("recovery_time_s")
    @classmethod
    def _recovery_time_positive(cls, v: float) -> float:
        if not v > 0:
            raise ValueError(f"recovery_time_s must be > 0, got {v}")
        return v

    @field_validator("vertical_scale_m")
    @classmethod
    def _vertical_scale_positive(cls, v: float) -> float:
        if not v > 0:
            raise ValueError(f"vertical_scale_m must be > 0, got {v}")
        return v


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


# ---------------------------------------------------------------------------
# Milestone 2: species/guild, sensor, and static-station configuration.
#
# These models are loaded from their own standalone YAML files (referenced by
# path from RunConfig, e.g. ``community.species_config`` and
# ``platforms.static.config``) rather than being nested inside
# ``configs/defaults/base.yaml``. Each carries a ``from_yaml`` classmethod for
# that purpose so callers do not need to reach into `config.loading`.
# ---------------------------------------------------------------------------


class OccupancyCfg(StrictModel):
    """Site-level Bernoulli occupancy on the logit scale.

    ``logit(psi) = intercept_logit + habitat_coef * habitat_covariate``.
    """

    intercept_logit: float
    habitat_coef: float = 0.0


class VerticalCfg(StrictModel):
    """Truncated-normal vertical (height-above-ground) source distribution."""

    z_min_m: float
    z_max_m: float
    mean_m: float
    sd_m: float

    @field_validator("z_min_m")
    @classmethod
    def _z_min_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("z_min_m must be >= 0")
        return v

    @field_validator("sd_m")
    @classmethod
    def _sd_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("sd_m must be >= 0")
        return v

    @model_validator(mode="after")
    def _z_max_above_z_min(self) -> VerticalCfg:
        if not self.z_max_m > self.z_min_m:
            raise ValueError(f"z_max_m ({self.z_max_m}) must be > z_min_m ({self.z_min_m})")
        return self


class CallingCfg(StrictModel):
    """Inhomogeneous-Poisson call-rate process with an optional diel shape."""

    base_rate_per_hour: float
    diel: Literal["uniform", "gaussian"] = "uniform"
    diel_peak_hour: float = 6.0
    diel_width_hour: float = 3.0

    @field_validator("base_rate_per_hour")
    @classmethod
    def _base_rate_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("base_rate_per_hour must be >= 0")
        return v

    @field_validator("diel_peak_hour")
    @classmethod
    def _diel_peak_in_range(cls, v: float) -> float:
        if not (0 <= v < 24):
            raise ValueError("diel_peak_hour must be in [0, 24)")
        return v

    @field_validator("diel_width_hour")
    @classmethod
    def _diel_width_positive(cls, v: float) -> float:
        if not v > 0:
            raise ValueError("diel_width_hour must be > 0")
        return v


class SourceCfg(StrictModel):
    """Per-call acoustic-source attribute distributions."""

    level_db_mean: float
    level_db_sd: float = 0.0
    center_frequency_hz: float
    center_frequency_sd_hz: float = 0.0
    bandwidth_hz: float
    duration_s_mean: float
    duration_s_sd: float = 0.0

    @field_validator("center_frequency_hz", "bandwidth_hz", "duration_s_mean")
    @classmethod
    def _positive(cls, v: float) -> float:
        if not v > 0:
            raise ValueError("center_frequency_hz, bandwidth_hz, duration_s_mean must all be > 0")
        return v

    @field_validator("level_db_sd", "center_frequency_sd_hz", "duration_s_sd")
    @classmethod
    def _sd_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("level_db_sd, center_frequency_sd_hz, duration_s_sd must be >= 0")
        return v


class GuildCfg(StrictModel):
    """One species or acoustic guild: occupancy, vertical, calling, source."""

    id: str
    occupancy: OccupancyCfg
    vertical: VerticalCfg
    calling: CallingCfg
    source: SourceCfg
    rare: bool = False


class SpeciesConfig(StrictModel):
    """A community of guilds, as loaded from a ``species_config`` YAML file."""

    guilds: list[GuildCfg]

    @model_validator(mode="after")
    def _at_least_one_unique_ids(self) -> SpeciesConfig:
        if len(self.guilds) < 1:
            raise ValueError("guilds must contain at least one entry")
        ids = [g.id for g in self.guilds]
        if len(ids) != len(set(ids)):
            raise ValueError(f"guild ids must be unique, got {ids}")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> SpeciesConfig:
        """Load and validate a species/guild configuration from a YAML file."""
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if data is None:
            data = {}
        return cls.model_validate(data)


class SensorCfg(StrictModel):
    """Microphone/sensor characteristics shared across platforms."""

    id: str = "default"
    self_noise_db: float
    sensitivity_db: float = 0.0
    passband_low_hz: float
    passband_high_hz: float
    mounting_height_m: float
    directivity: Literal["omni"] = "omni"
    array_size: int = 1
    array_gain_db: float = 0.0

    @field_validator("passband_low_hz")
    @classmethod
    def _passband_low_positive(cls, v: float) -> float:
        if not v > 0:
            raise ValueError("passband_low_hz must be > 0")
        return v

    @field_validator("mounting_height_m")
    @classmethod
    def _mounting_height_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("mounting_height_m must be >= 0")
        return v

    @field_validator("array_size")
    @classmethod
    def _array_size_at_least_one(cls, v: int) -> int:
        if v < 1:
            raise ValueError("array_size must be >= 1")
        return v

    @model_validator(mode="after")
    def _passband_high_above_low(self) -> SensorCfg:
        if not self.passband_high_hz > self.passband_low_hz:
            raise ValueError(
                f"passband_high_hz ({self.passband_high_hz}) must be > "
                f"passband_low_hz ({self.passband_low_hz})"
            )
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> SensorCfg:
        """Load and validate a sensor configuration from a YAML file."""
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if data is None:
            data = {}
        return cls.model_validate(data)


class StaticStationCfg(StrictModel):
    """Static-station network configuration (Milestone 2 reference platform)."""

    n_stations: int
    placement: Literal["random", "grid", "habitat_stratified", "maximin"] = "grid"
    recording: Literal["continuous", "scheduled"] = "continuous"
    duty_cycle: float = 1.0
    occasions: int = 1
    occasion_length_s: float
    deploy_disturbance_db: float = 0.0
    sensor: SensorCfg
    battery_wh: float | None = None
    storage_gb: float | None = None
    record_power_w: float | None = None
    data_rate_mb_s: float | None = None
    budget_matched: bool = False

    @field_validator("n_stations")
    @classmethod
    def _n_stations_at_least_one(cls, v: int) -> int:
        if v < 1:
            raise ValueError("n_stations must be >= 1")
        return v

    @field_validator("duty_cycle")
    @classmethod
    def _duty_cycle_in_range(cls, v: float) -> float:
        if not (0 < v <= 1):
            raise ValueError("duty_cycle must be in (0, 1]")
        return v

    @field_validator("occasions")
    @classmethod
    def _occasions_at_least_one(cls, v: int) -> int:
        if v < 1:
            raise ValueError("occasions must be >= 1")
        return v

    @field_validator("occasion_length_s")
    @classmethod
    def _occasion_length_positive(cls, v: float) -> float:
        if not v > 0:
            raise ValueError("occasion_length_s must be > 0")
        return v

    @classmethod
    def from_yaml(cls, path: str | Path) -> StaticStationCfg:
        """Load and validate a static-station configuration from a YAML file."""
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if data is None:
            data = {}
        return cls.model_validate(data)


# ---------------------------------------------------------------------------
# Milestone 3: UAV mission configuration (math-model doc §11).
# ---------------------------------------------------------------------------


class UAVCfg(StrictModel):
    """UAV platform configuration: mission, energy, payload, and self-noise.

    Loaded from its own standalone YAML file (referenced by
    ``platforms.uav.config`` in a :class:`RunConfig`); see
    ``configs/platforms/uav_default.yaml``.

    In-flight power follows the quadratic payload-power model of math-model
    doc §11.3 (eq. 85)::

        P_flight = power_flight_base_w
                   + power_flight_payload_w_per_kg * payload_mass_kg
                   + power_flight_payload_w_per_kg2 * payload_mass_kg**2
    """

    #: Launch/return-to-base position; ``None`` means the simulation engine
    #: chooses the domain center.
    base_x_m: float | None = None
    base_y_m: float | None = None

    #: Horizontal transit (cruise) speed between waypoints.
    cruise_speed_ms: float
    #: Hover/recording altitude above local ground or canopy.
    recording_altitude_m: float

    #: Total usable battery energy.
    battery_wh: float
    #: Fraction of `battery_wh` reserved for the return-to-base leg; the
    #: mission must terminate before dipping into this reserve.
    reserve_fraction: float = 0.2
    #: Carried sensor/array payload mass.
    payload_mass_kg: float = 0.5

    #: In-flight power model coefficients (P0, a1, a2); see class docstring.
    power_flight_base_w: float
    power_flight_payload_w_per_kg: float = 0.0
    power_flight_payload_w_per_kg2: float = 0.0

    #: Mode-dependent electrical power draw.
    power_hover_w: float
    power_landed_w: float = 0.0
    power_idle_w: float = 0.0

    #: Fixed time costs for takeoff and landing maneuvers.
    takeoff_time_s: float = 0.0
    landing_time_s: float = 0.0

    #: Whether recording happens while hovering or after landing/perching.
    recording_mode: Literal["hover", "landed"] = "hover"
    #: Recording duration per waypoint.
    dwell_s: float
    #: Time of day (seconds since midnight, in [0, 86400)) at which the mission
    #: launches. A UAV flies a single short pass, so the whole mission samples a
    #: narrow time-slice of the diel calling cycle; this places that slice (e.g.
    #: the dawn chorus). Default 21600 s = 06:00.
    launch_time_s: float = 21600.0

    #: Mode-dependent platform self-noise levels at the sensor.
    self_noise_hover_db: float
    self_noise_transit_db: float
    self_noise_landed_db: float

    #: Waypoint-selection policy (see `forest_acoustics.routing`).
    route_policy: Literal["coverage", "nearest", "random", "stratified"] = "coverage"
    #: Maximum number of candidate waypoints considered per mission.
    n_waypoints: int
    #: Landing is feasible only where local canopy cover is at or below this
    #: fraction; used when `recording_mode == "landed"`.
    landing_canopy_cover_max: float = 0.3

    sensor: SensorCfg

    @field_validator("cruise_speed_ms")
    @classmethod
    def _cruise_speed_positive(cls, v: float) -> float:
        if not v > 0:
            raise ValueError(f"cruise_speed_ms must be > 0, got {v}")
        return v

    @field_validator("recording_altitude_m")
    @classmethod
    def _recording_altitude_positive(cls, v: float) -> float:
        if not v > 0:
            raise ValueError(f"recording_altitude_m must be > 0, got {v}")
        return v

    @field_validator("battery_wh")
    @classmethod
    def _battery_positive(cls, v: float) -> float:
        if not v > 0:
            raise ValueError(f"battery_wh must be > 0, got {v}")
        return v

    @field_validator("reserve_fraction")
    @classmethod
    def _reserve_fraction_in_range(cls, v: float) -> float:
        if not (0.0 <= v < 1.0):
            raise ValueError(f"reserve_fraction must be in [0, 1), got {v}")
        return v

    @field_validator("payload_mass_kg")
    @classmethod
    def _payload_mass_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"payload_mass_kg must be >= 0, got {v}")
        return v

    @field_validator("power_flight_base_w")
    @classmethod
    def _power_flight_base_positive(cls, v: float) -> float:
        if not v > 0:
            raise ValueError(f"power_flight_base_w must be > 0, got {v}")
        return v

    @field_validator("power_flight_payload_w_per_kg", "power_flight_payload_w_per_kg2")
    @classmethod
    def _power_flight_payload_coeffs_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError(
                "power_flight_payload_w_per_kg and power_flight_payload_w_per_kg2 must be >= 0"
            )
        return v

    @field_validator("power_hover_w")
    @classmethod
    def _power_hover_positive(cls, v: float) -> float:
        if not v > 0:
            raise ValueError(f"power_hover_w must be > 0, got {v}")
        return v

    @field_validator("power_landed_w", "power_idle_w")
    @classmethod
    def _power_landed_idle_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("power_landed_w and power_idle_w must be >= 0")
        return v

    @field_validator("takeoff_time_s", "landing_time_s")
    @classmethod
    def _takeoff_landing_time_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("takeoff_time_s and landing_time_s must be >= 0")
        return v

    @field_validator("launch_time_s")
    @classmethod
    def _launch_time_in_day(cls, v: float) -> float:
        if not (0.0 <= v < 86400.0):
            raise ValueError(f"launch_time_s must be in [0, 86400), got {v}")
        return v

    @field_validator("dwell_s")
    @classmethod
    def _dwell_positive(cls, v: float) -> float:
        if not v > 0:
            raise ValueError(f"dwell_s must be > 0, got {v}")
        return v

    @field_validator("n_waypoints")
    @classmethod
    def _n_waypoints_at_least_one(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"n_waypoints must be >= 1, got {v}")
        return v

    @field_validator("landing_canopy_cover_max")
    @classmethod
    def _landing_canopy_cover_max_in_range(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"landing_canopy_cover_max must be in [0, 1], got {v}")
        return v

    @classmethod
    def from_yaml(cls, path: str | Path) -> UAVCfg:
        """Load and validate a UAV configuration from a YAML file."""
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if data is None:
            data = {}
        return cls.model_validate(data)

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
from typing import Any, Literal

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


class TraversabilityCfg(StrictModel):
    """Tunable coefficients for the UGV traversability model (math-model doc §4.4, §12.2).

    The traversability score ``tau`` for a cell is a sigmoid of a linear
    combination of per-cell penalty terms::

        tau = sigmoid(intercept
                      - slope_coef * slope_penalty
                      - roughness_coef * roughness_penalty
                      - vegetation_coef * vegetation_penalty
                      - obstacle_coef * obstacle_indicator)

    A cell is passable when ``tau >= passable_threshold``. The ``edge_*``
    weights instead parameterize the *graph* edge cost used for UGV routing
    (§12.2): a composite edge cost combining travel distance, slope, terrain
    roughness, and obstacle proximity along an edge. ``obstacle_density`` is
    the fraction of grid cells flagged as synthetic (impassable) obstacles
    when generating a synthetic traversability raster.

    All fields carry documented defaults so the traversability module can
    fall back to them when a scenario omits this block entirely (see
    ``EnvironmentCfg.traversability_params``).
    """

    #: Sigmoid coefficient weighting the per-cell slope penalty.
    slope_coef: float = 5.0
    #: Sigmoid coefficient weighting the per-cell terrain-roughness penalty.
    roughness_coef: float = 3.0
    #: Sigmoid coefficient weighting the per-cell vegetation-obstruction penalty.
    vegetation_coef: float = 2.0
    #: Sigmoid coefficient weighting the per-cell explicit-obstacle indicator.
    obstacle_coef: float = 8.0
    #: Sigmoid intercept (baseline traversability before penalties).
    intercept: float = 2.0
    #: Minimum ``tau`` for a cell to be considered passable.
    passable_threshold: float = 0.5
    #: Fraction of cells that are synthetic (impassable) obstacles when
    #: generating a synthetic traversability raster.
    obstacle_density: float = 0.15
    #: Graph edge-cost weight applied to raw travel distance (§12.2).
    edge_distance_weight: float = 1.0
    #: Graph edge-cost weight applied to slope along an edge.
    edge_slope_weight: float = 1.0
    #: Graph edge-cost weight applied to terrain roughness along an edge.
    edge_roughness_weight: float = 1.0
    #: Graph edge-cost weight applied to obstacle proximity along an edge.
    edge_obstacle_weight: float = 1.0

    @field_validator(
        "slope_coef",
        "roughness_coef",
        "vegetation_coef",
        "obstacle_coef",
        "edge_distance_weight",
        "edge_slope_weight",
        "edge_roughness_weight",
        "edge_obstacle_weight",
    )
    @classmethod
    def _coef_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"traversability coefficients/weights must be >= 0, got {v}")
        return v

    @field_validator("passable_threshold")
    @classmethod
    def _passable_threshold_in_range(cls, v: float) -> float:
        if not (0.0 < v < 1.0):
            raise ValueError(f"passable_threshold must be in (0, 1), got {v}")
        return v

    @field_validator("obstacle_density")
    @classmethod
    def _obstacle_density_in_range(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"obstacle_density must be in [0, 1], got {v}")
        return v


class EnvironmentCfg(StrictModel):
    """Forest environment / landscape configuration."""

    map_type: str
    width_m: float
    height_m: float
    resolution_m: float
    traversability: str
    canopy: CanopyCfg
    #: Optional tunable coefficients for the UGV traversability model
    #: (math-model doc §4.4, §12.2). ``None`` means the traversability
    #: module falls back to :class:`TraversabilityCfg`'s documented
    #: defaults; this keeps every Milestone-1/2/3 configuration, which omits
    #: this field, loading unchanged. Does NOT repurpose or replace the
    #: existing string ``traversability`` field above.
    traversability_params: TraversabilityCfg | None = None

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
    #: Temporal calling regime (Priority-1 "Temporal" factor). ``"common"`` uses
    #: each guild's configured calling rate/diel unchanged; ``"rare"`` makes
    #: calling rarer and more temporally concentrated (applied in
    #: :mod:`forest_acoustics.ecology.calling`). Default ``"common"`` leaves
    #: prior behavior unchanged.
    temporal_regime: Literal["common", "rare"] = "common"
    #: Animal-movement speed (metres per day). ``0.0`` (default) = stationary
    #: sources (prior behavior). When ``> 0``, each source drifts in a fixed
    #: random direction over the calendar window (see
    #: :mod:`forest_acoustics.ecology.movement`), and calls are attributed to the
    #: *nearest* recording site by their drifted emission position -- so a static
    #: station only hears a source that wanders near it, while a mobile platform
    #: sweeping the area can encounter sources across it. Models the "mobile
    #: tracks moving animals" regime (a first-order directional-drift model, not
    #: a full home-range/behaviour simulation).
    movement_speed_m_per_day: float = 0.0

    @field_validator("movement_speed_m_per_day")
    @classmethod
    def _movement_speed_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"movement_speed_m_per_day must be >= 0, got {v}")
        return v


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


class ClassifierCfg(StrictModel):
    """Config-gated automated-classification stage (Milestone-8, structural
    alternative "classifier error"; CLAUDE.md Priority 5 / §9.6).

    Classification is a separate, optional stage from acoustic detection: a
    call must already be acoustically *detected* (see
    :func:`~forest_acoustics.acoustics.observe_calls`) before this stage can
    do anything to it. ``mode="perfect"`` (the default) reproduces the
    pre-Milestone-8 behavior exactly: every detected call keeps its true
    species label. ``mode="imperfect"`` applies two independent, sequential
    error mechanisms to every detected call:

    1. **recall**: the call is retained with probability ``recall`` and
       dropped (label ``-1``, contributes no detection to any species)
       with probability ``1 - recall``.
    2. **confusion**: a retained call is then relabeled to a uniformly
       chosen *different* species with probability ``confusion`` (and kept
       at its true label with probability ``1 - confusion``).

    See :func:`forest_acoustics.sensors.classifier.apply_classifier` for the
    exact draw order and the "no RNG draw in the perfect path" guarantee.
    """

    mode: Literal["perfect", "imperfect"] = "perfect"
    #: Probability a correctly-detected call is retained (and, absent
    #: confusion, correctly labeled). Only consulted when ``mode ==
    #: "imperfect"``.
    recall: float = 1.0
    #: Probability that a retained call is relabeled to a uniformly-random
    #: *different* species. Only consulted when ``mode == "imperfect"``.
    confusion: float = 0.0

    @field_validator("recall", "confusion")
    @classmethod
    def _unit_interval(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("recall and confusion must be in [0, 1]")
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
    #: Optional config-gated automated-classification stage (Milestone-8;
    #: CLAUDE.md Priority 5 "classifier error"). ``None`` (the default)
    #: means a perfect classifier: every detected call keeps its true
    #: species label, identical to pre-Milestone-8 behavior, and no RNG
    #: draw is made for classification (see
    #: :func:`forest_acoustics.sensors.classifier.apply_classifier`).
    classifier: ClassifierCfg | None = None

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
    #: Habituation rate, eta in ``A^(n) = A0 * exp(-eta * n)`` (math-model
    #: doc §7.6, eq. 51), where ``n`` is the number of previous exposures.
    #: ``0.0`` (the default) disables habituation, so repeated exposures use
    #: the same base amplitude every time.
    habituation_rate: float = 0.0
    #: Radius, meters, at which a mobile platform begins to disturb callers
    #: during its approach (i.e. before it reaches its recording waypoint).
    #: Must be ``> 0`` when set. ``None`` (the default) means "no override":
    #: a survey should fall back to using ``radius_m`` as the approach
    #: radius as well.
    approach_radius_m: float | None = None

    @field_validator("habituation_rate")
    @classmethod
    def _habituation_rate_nonnegative(cls, v: float) -> float:
        if not v >= 0.0:
            raise ValueError(f"habituation_rate must be >= 0, got {v}")
        return v

    @field_validator("approach_radius_m")
    @classmethod
    def _approach_radius_positive_if_set(cls, v: float | None) -> float | None:
        if v is not None and not v > 0:
            raise ValueError(f"approach_radius_m must be > 0 if set, got {v}")
        return v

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
    #: Sensor regime (Priority-1 "Sensor" factor). ``"payload"`` uses each
    #: platform's own (realistic) sensor/array/quality; ``"equal"`` substitutes a
    #: common reference microphone for every platform and disables the UGV
    #: payload sensor-quality/array advantage (applied in the survey pipelines),
    #: isolating platform mobility from payload. Default ``"payload"`` leaves
    #: prior behavior unchanged.
    sensor_regime: Literal["equal", "payload"] = "payload"
    #: Reference landscape width (m) for the Priority-1 "survey area" factor.
    #: When set, a mobile platform's candidate-waypoint count (``n_waypoints``)
    #: is scaled by ``environment.width_m / area_ref_width_m`` so its spatial
    #: sampling reach grows with survey area (a mobile platform is limited by
    #: *time*, not sensor count), while a static network's fixed hardware count
    #: (``n_stations``) does not scale -- the modelled mobile-vs-static
    #: asymmetry. Applied in :func:`forest_acoustics.platforms.budget.apply_area_scaling`
    #: before budget matching. ``None`` (default) disables scaling, preserving
    #: prior behavior.
    area_ref_width_m: float | None = None
    #: Experiment-level override of the static network's
    #: ``StaticStationCfg.attrition_rate_per_day`` (loss/theft/failure rate).
    #: ``None`` (default) keeps whatever the loaded static config specifies;
    #: set it to make static attrition an explicit scenario-matrix factor
    #: (applied to the static platform in
    #: `forest_acoustics.platforms.budget.prepare_platform_cfg`). No effect on
    #: mobile platforms.
    static_attrition_rate_per_day: float | None = None

    @field_validator("priority")
    @classmethod
    def _priority_nonnegative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("priority must be >= 0")
        return v

    @field_validator("area_ref_width_m")
    @classmethod
    def _area_ref_positive(cls, v: float | None) -> float | None:
        if v is not None and not v > 0:
            raise ValueError(f"area_ref_width_m must be > 0, got {v}")
        return v

    @field_validator("static_attrition_rate_per_day")
    @classmethod
    def _static_attrition_nonnegative(cls, v: float | None) -> float | None:
        if v is not None and v < 0:
            raise ValueError(f"static_attrition_rate_per_day must be >= 0, got {v}")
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
    #: Mean rate (per day) at which a deployed station is lost to
    #: theft/failure/flood/animal damage. ``0.0`` (default) = no attrition
    #: (prior behavior). When ``> 0`` each station's failure time is drawn
    #: ~Exponential(rate) over the calendar window; sampling occasions after
    #: that time capture nothing (the recorder is gone) -- eroding the static
    #: network's persistent-coverage advantage in long deployments or
    #: high-loss (accessible/populated/wet) environments.
    attrition_rate_per_day: float = 0.0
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

    @field_validator("attrition_rate_per_day")
    @classmethod
    def _attrition_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("attrition_rate_per_day must be >= 0")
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
    #: Ground turnaround between successive sorties within one calendar survey
    #: window: battery swap / recharge plus pre-flight before the platform
    #: re-launches. Together with the per-mission active span this governs how
    #: many sorties fit in `simulation.duration_s` (see
    #: `forest_acoustics.simulation.sortie.n_sorties_in_window`); each extra
    #: sortie adds a sampling occasion and more sensor-hours over the same
    #: calendar time, so `equal_time` budgets deliver comparable mobile effort.
    turnaround_time_s: float = 900.0
    #: Compute/interpretability upper bound on sorties per calendar window (the
    #: physical count is otherwise governed by window / (mission + turnaround)).
    #: At the 24 h pilot scale this rarely binds.
    max_sorties: int = 60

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

    @field_validator("turnaround_time_s")
    @classmethod
    def _turnaround_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"turnaround_time_s must be >= 0, got {v}")
        return v

    @field_validator("max_sorties")
    @classmethod
    def _max_sorties_at_least_one(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"max_sorties must be >= 1, got {v}")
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


# ---------------------------------------------------------------------------
# Milestone 4: UGV platform configuration (math-model doc §4.4, §12-13).
# ---------------------------------------------------------------------------


class UGVCfg(StrictModel):
    """UGV platform configuration: traversability-graph routing, energy, payload.

    Loaded from its own standalone YAML file (referenced by
    ``platforms.ugv.config`` in a :class:`RunConfig`); see
    ``configs/platforms/ugv_default.yaml``.

    Unlike the UAV, the UGV is slow but long-endurance and carries a larger
    payload. Payload mass trades off against speed (eq. 98) but *improves*
    sensor quality (eq. 97), and driving power depends on both payload and
    speed (eq. 99, §12.4)::

        v_max(m) = max_speed_ms * exp(-speed_payload_decay_per_kg * m)      # eq. 98
        Q_sensor(m) = sensor_quality_gain_per_kg * m  (+ a fixed Q0 baseline) # eq. 97
        P_drive(m, v) = power_drive_base_w
                        + power_drive_payload_w_per_kg * m
                        + power_drive_speed_w_per_m2s2 * v**2               # eq. 99, 96

    A UGV mission has three per-waypoint stages (§13): transit (graph-routed),
    settling (mechanical/vibration settle-down after arrival, before
    recording), and recording (stationary dwell).
    """

    #: Launch/return-to-base position; ``None`` means the simulation engine
    #: chooses the domain center.
    base_x_m: float | None = None
    base_y_m: float | None = None

    #: Unladen top speed on the traversability graph, v0 (eq. 98).
    max_speed_ms: float
    #: Total usable battery energy. UGVs carry large batteries for long
    #: endurance relative to a UAV.
    battery_wh: float
    #: Fraction of `battery_wh` reserved for the return-to-base leg.
    reserve_fraction: float = 0.15
    #: Carried sensor/array payload mass; larger than a typical UAV payload.
    payload_mass_kg: float = 5.0
    #: Payload-dependent speed decay rate, alpha_v (eq. 98):
    #: ``v_max(m) = max_speed_ms * exp(-speed_payload_decay_per_kg * m)``.
    speed_payload_decay_per_kg: float = 0.02
    #: Payload-dependent sensor-quality gain, alpha_Q (eq. 97):
    #: ``Q_sensor(m) = Q0 + sensor_quality_gain_per_kg * m``.
    sensor_quality_gain_per_kg: float = 0.5

    #: Driving power model coefficients (P0, alpha_P, av); see class
    #: docstring (eq. 96, 99).
    power_drive_base_w: float
    power_drive_payload_w_per_kg: float = 0.0
    power_drive_speed_w_per_m2s2: float = 0.0
    #: Mode-dependent electrical power draw for settling and recording.
    power_settle_w: float = 0.0
    power_record_w: float = 0.0
    power_idle_w: float = 0.0

    #: Time to mechanically settle after arrival, before recording begins
    #: (§13).
    settling_time_s: float
    #: Recording duration per waypoint; UGVs dwell far longer than a UAV.
    dwell_s: float
    #: Ground turnaround between successive sorties within one calendar survey
    #: window (battery swap / recharge before the next tour). Together with the
    #: per-mission active span this governs how many sorties fit in
    #: `simulation.duration_s` (see
    #: `forest_acoustics.simulation.sortie.n_sorties_in_window`). Larger than the
    #: UAV default: the UGV carries a bigger battery and returns to base less
    #: often, so between-tour servicing is a larger fixed cost.
    turnaround_time_s: float = 1800.0
    #: Compute/interpretability upper bound on sorties per calendar window.
    max_sorties: int = 60

    #: Mode-dependent platform self-noise levels at the sensor. Recording
    #: (stationary, motors off) is expected to be the quietest mode.
    self_noise_transit_db: float
    self_noise_settling_db: float
    self_noise_recording_db: float

    #: Mast-mounted microphone height above local ground.
    mast_height_m: float = 2.0

    #: Waypoint-selection policy (see `forest_acoustics.routing`).
    route_policy: Literal["coverage", "nearest", "random", "stratified"] = "coverage"
    #: Maximum number of candidate waypoints considered per mission.
    n_waypoints: int

    sensor: SensorCfg

    @field_validator("max_speed_ms")
    @classmethod
    def _max_speed_positive(cls, v: float) -> float:
        if not v > 0:
            raise ValueError(f"max_speed_ms must be > 0, got {v}")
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

    @field_validator("speed_payload_decay_per_kg", "sensor_quality_gain_per_kg")
    @classmethod
    def _payload_coeffs_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError(
                "speed_payload_decay_per_kg and sensor_quality_gain_per_kg must be >= 0"
            )
        return v

    @field_validator("power_drive_base_w")
    @classmethod
    def _power_drive_base_positive(cls, v: float) -> float:
        if not v > 0:
            raise ValueError(f"power_drive_base_w must be > 0, got {v}")
        return v

    @field_validator(
        "power_drive_payload_w_per_kg",
        "power_drive_speed_w_per_m2s2",
        "power_settle_w",
        "power_record_w",
        "power_idle_w",
    )
    @classmethod
    def _power_coeffs_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError(
                "power_drive_payload_w_per_kg, power_drive_speed_w_per_m2s2, "
                "power_settle_w, power_record_w, and power_idle_w must all be >= 0"
            )
        return v

    @field_validator("settling_time_s")
    @classmethod
    def _settling_time_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"settling_time_s must be >= 0, got {v}")
        return v

    @field_validator("dwell_s")
    @classmethod
    def _dwell_positive(cls, v: float) -> float:
        if not v > 0:
            raise ValueError(f"dwell_s must be > 0, got {v}")
        return v

    @field_validator("mast_height_m")
    @classmethod
    def _mast_height_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"mast_height_m must be >= 0, got {v}")
        return v

    @field_validator("n_waypoints")
    @classmethod
    def _n_waypoints_at_least_one(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"n_waypoints must be >= 1, got {v}")
        return v

    @field_validator("turnaround_time_s")
    @classmethod
    def _turnaround_nonnegative(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"turnaround_time_s must be >= 0, got {v}")
        return v

    @field_validator("max_sorties")
    @classmethod
    def _max_sorties_at_least_one(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"max_sorties must be >= 1, got {v}")
        return v

    @classmethod
    def from_yaml(cls, path: str | Path) -> UGVCfg:
        """Load and validate a UGV configuration from a YAML file."""
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if data is None:
            data = {}
        return cls.model_validate(data)


# ---------------------------------------------------------------------------
# Milestone 5: experiment manifest / scenario-matrix schema.
#
# An `ExperimentManifest` describes a factor grid over a base `RunConfig`:
# each named factor lists an ordered set of level names, and `levels` maps
# each (factor, level) pair to a nested-dict of config overrides. See
# `forest_acoustics.experiments.matrix.generate_scenarios` for how the
# Cartesian product of factor levels is expanded into one resolved,
# validated `RunConfig` per scenario cell (each level's override dict is
# deep-merged, in factor order, onto a copy of the base config dict; later
# factors win on a shared key).
# ---------------------------------------------------------------------------


class ExperimentManifest(StrictModel):
    """A scenario-matrix manifest: a base config plus named factors/levels.

    Loaded from its own standalone YAML file via :meth:`from_yaml` (see
    ``configs/experiments/priority1_pilot.yaml``). ``base_config`` is a path
    to a base :class:`RunConfig` YAML fragment, resolved the same way as
    other config-path fields in this module (relative to the caller's
    working directory, by convention the repository root).
    """

    name: str
    base_config: str
    output_dir: str
    #: Overrides the base config's `simulation.replications` for every cell.
    replications: int
    #: If set, overrides the base config's `simulation.master_seed` for every
    #: cell; if `None`, each cell keeps whatever the merged config resolves to.
    master_seed: int | None = None
    #: factor name -> ordered list of level names selected for this manifest.
    factors: dict[str, list[str]]
    #: factor name -> level name -> nested config-override dict, merged onto
    #: the base config dict for any cell that selects that level.
    levels: dict[str, dict[str, dict[str, Any]]]

    @field_validator("replications")
    @classmethod
    def _replications_at_least_one(cls, v: int) -> int:
        if v < 1:
            raise ValueError("replications must be >= 1")
        return v

    @model_validator(mode="after")
    def _factors_and_levels_consistent(self) -> ExperimentManifest:
        if not self.factors:
            raise ValueError("factors must be non-empty")
        for factor_name, level_names in self.factors.items():
            if factor_name not in self.levels:
                raise ValueError(
                    f"factor {factor_name!r} is listed in `factors` but has no entry in `levels`"
                )
            if not level_names:
                raise ValueError(f"factor {factor_name!r} must list at least one level")
            available = self.levels[factor_name]
            for level_name in level_names:
                if level_name not in available:
                    raise ValueError(
                        f"factor {factor_name!r} lists level {level_name!r}, which "
                        f"has no entry in levels[{factor_name!r}]"
                    )
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentManifest:
        """Load and validate an experiment manifest from a YAML file."""
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if data is None:
            data = {}
        return cls.model_validate(data)

# Configuration

`forest_acoustics` runs are configured entirely through YAML files validated
against a pydantic v2 schema (`forest_acoustics.config.models.RunConfig`).
This document describes the current schema (through Milestone 5), its
defaults, the merge and validation rules, and the unit-suffix convention
used throughout.

Milestone 2 adds three *standalone* schemas — species/guild community,
sensor, and static-station — that are not nested inside `RunConfig` but
referenced from it by file path (`community.species_config`,
`platforms.static.config`) and loaded independently via a `from_yaml`
classmethod on each model. See "Milestone-2 standalone schemas" below.
Milestone 3 adds a fourth standalone schema, `UAVCfg` (referenced by
`platforms.uav.config`), and extends `DisturbanceCfg` with numeric
behavioral-suppression parameters. See "Milestone-3 additions" below.
Milestone 4 adds a fifth standalone schema, `UGVCfg` (referenced by
`platforms.ugv.config`), plus `TraversabilityCfg`, an optional nested block
of `EnvironmentCfg` (`environment.traversability_params`). See
"Milestone-4 additions" below. Milestone 5 adds a sixth, wholly separate
top-level schema, `ExperimentManifest` — not a `RunConfig` at all, but a
factor/level matrix that expands into many `RunConfig`s (see "Milestone-5
additions: the experiment manifest" below and `docs/experiment_execution.md`
for how it is used). Milestone 6 adds two more `DisturbanceCfg` fields
(`habituation_rate`, `approach_radius_m`) and the bundled
`configs/experiments/priority2_disturbance.yaml` disturbance-study manifest
— see "Milestone-6 additions" below. Milestone 7 adds no new `RunConfig` or
`ExperimentManifest` fields at all — it is a pure analysis layer over
existing config/output schemas — but adds a bundled
`configs/experiments/priority3_ablation.yaml` manifest (an ordinary
`ExperimentManifest`, same schema as Priority 1/2) and a new optional
`matplotlib` dependency (the `viz` extra) for the phase-diagram/Pareto-front
plotting functions — see "Milestone-7 additions" below. Milestone 8 adds one
new `RunConfig` field, `acoustics.classifier` (a `ClassifierCfg | None`
block, the classifier-error structural alternative), plus a bundled
`configs/experiments/priority5_robustness.yaml` manifest (again an ordinary
`ExperimentManifest`, no schema change) — see "Milestone-8 additions" below.

## Unit-suffix convention

All quantities are represented in SI units internally, and every scalar
field name carries an explicit unit suffix so that units are unambiguous
just by reading a config file or a piece of code:

- `_s` — seconds
- `_m` — meters
- `_hz` — hertz
- `_db` — decibels

No implicit unit conversion is performed anywhere in the config layer: a
value written under a `_s` field is assumed to already be in seconds, a
value under a `_m` field is assumed to already be in meters, and so on.
There is no units library (e.g. `pint`) in use; correctness is enforced by
naming convention plus validation at the config boundary
(`forest_acoustics.config.validation.validate_config` and the pydantic field
validators in `forest_acoustics.config.models`), not by a runtime unit type.

## How configuration is resolved

Configuration resolution (`forest_acoustics.config.loading.load_config`)
happens in three steps:

1. `configs/defaults/base.yaml` is loaded and supplies the default value for
   every field.
2. The user-supplied YAML file is **deep-merged over** those defaults:
   nested mappings are merged key-by-key recursively; any other value
   (scalar or list) supplied by the user replaces the corresponding default
   outright. The user's values always win.
3. The merged mapping is validated by constructing a `RunConfig` (this runs
   the pydantic field validators below) and then passed through
   `validate_config` for the cross-field checks listed further down.

A user config file therefore only needs to list the keys it wants to
override — everything else falls back to `configs/defaults/base.yaml`. The
`configs/experiments/smoke.yaml` scenario (used by `forest-acoustics verify`
and the installation-verification script) is a working example of this: it
overrides only `simulation`, part of `environment`, `platforms.*.enabled`,
and `experiment`, and inherits `community`, `acoustics`, and `disturbance`
unchanged from the defaults.

`configs/defaults/base.yaml` is located relative to the `forest_acoustics`
source tree (four parents up from
`src/forest_acoustics/config/loading.py`), which works for an editable
install (`pip install -e .`) but is not guaranteed to work for a
non-editable/wheel install that lacks the `configs/` directory — that
packaging case is out of scope for Milestone 1.

## Schema reference

Every section below rejects unknown fields (`extra="forbid"`): a typo in a
YAML key raises a validation error instead of being silently ignored. All
sections are required in `RunConfig`, though every field has a default
supplied via `configs/defaults/base.yaml`.

### `simulation` (`SimulationCfg`)

| Field | Type | Default | Constraint |
|---|---|---|---|
| `duration_s` | float | `604800` | `> 0` |
| `timestep_s` | float | `1` | `> 0` |
| `master_seed` | int | `20260726` | `>= 0` |
| `replications` | int | `50` | `>= 1` |

### `environment` (`EnvironmentCfg`)

| Field | Type | Default | Constraint |
|---|---|---|---|
| `map_type` | str | `synthetic` | — |
| `width_m` | float | `2000` | `> 0`; must be (near-)evenly divisible by `resolution_m` |
| `height_m` | float | `2000` | `> 0`; must be (near-)evenly divisible by `resolution_m` |
| `resolution_m` | float | `10` | `> 0` |
| `traversability` | str | `medium` | — |
| `canopy.mean_height_m` | float | `25` | `>= 0` |
| `canopy.std_height_m` | float | `5` | `>= 0` |
| `traversability_params` | `TraversabilityCfg` \| null | `null` | optional; `null` means `environment.traversability.traversability_field`/`build_traversability_graph` fall back to `TraversabilityCfg`'s own documented defaults (see "Milestone-4 additions" below) |

`map_type` and `traversability` (the free-form string field) are
uninterpreted at Milestone 1/2/3 (no enum/model reads them — that logic
belongs to the `environment` module). `traversability_params` is a distinct
field, added in Milestone 4: it does **not** repurpose or replace the
`traversability` string; it is the actual tunable-coefficient block consumed
by the real traversability model.

### `community` (`CommunityCfg`)

| Field | Type | Default | Constraint |
|---|---|---|---|
| `composition` | str | `balanced` | — |
| `species_config` | str \| null | `null` | optional path to a `SpeciesConfig` YAML file (see below) |

`species_config` must be set (together with `platforms.static.config`) for
`run_simulation` to take the Milestone-2 static-survey path instead of the
Milestone-1 stub path; see `docs/architecture.md`'s "Engine dispatch".

### `acoustics` (`AcousticsCfg`)

| Field | Type | Default | Constraint |
|---|---|---|---|
| `propagation_model` | str | `band_attenuation` | — |
| `stochastic_sd_db` | float | `2` | `>= 0` |
| `ambient_noise_model` | str | `diel_habitat` | — |
| `spreading_exponent_db` | float | `20.0` | — (dB per decade of distance; `20.0` = spherical, `10.0` = cylindrical) |
| `air_absorption_db_per_m` | float | `0.0` | `>= 0` |
| `veg_attenuation_db_per_m` | float | `0.0` | `>= 0` |
| `detection_beta0` | float | `-5.0` | logistic detection-model intercept |
| `detection_beta1` | float | `0.5` | logistic detection-model SNR slope |
| `ambient_noise` | `AmbientNoiseCfg` \| null | `null` | optional structured ambient-noise parameters (see below) |
| `classifier` | `ClassifierCfg` \| null | `null` | Milestone-8 addition; optional config-gated automated-classification stage (see "Milestone-8 additions" below). `null` means a perfect classifier: every detected call keeps its true species label, identical to pre-Milestone-8 behavior, and no RNG draw is made for classification |

`propagation_model` and `ambient_noise_model` remain free-form,
uninterpreted strings — the Milestone-2 propagation/detection model
(`forest_acoustics.acoustics`) is a fixed pipeline (see
`docs/architecture.md`), not yet dispatched on these string values. The
`spreading_exponent_db` onward fields all carry defaults so that
Milestone-1-era configs that omit them continue to load unchanged.

#### `acoustics.ambient_noise` (`AmbientNoiseCfg`)

| Field | Type | Default | Constraint |
|---|---|---|---|
| `base_db` | float | *(required if block present)* | — |
| `diel_amplitude_db` | float | `0.0` | `>= 0` |
| `stochastic_sd_db` | float | `0.0` | `>= 0` |

If `acoustics.ambient_noise` is omitted entirely (as in
`configs/defaults/base.yaml` and `configs/experiments/m2_static.yaml`),
`forest_acoustics.environment.build_environment` falls back to documented
defaults: `base_db=35.0`, `diel_amplitude_db=0.0`, `stochastic_sd_db=0.0`.

### `disturbance` (`DisturbanceCfg`)

| Field | Type | Default | Constraint |
|---|---|---|---|
| `enabled` | bool | `true` | — |
| `behavioral_suppression` | bool | `true` | — |
| `masking` | bool | `true` | — |
| `suppression_amplitude` | float | `0.0` | in `[0, 1]`; max fractional call-rate suppression at zero distance (`A` in math-model doc §7). `0.0` = no suppression regardless of the toggles above |
| `radius_m` | float | `50.0` | `> 0`; horizontal disturbance spatial-decay scale (`R` in §7) |
| `recovery_time_s` | float | `300.0` | `> 0`; post-arrival exponential recovery time constant (`tau` in §7.5) |
| `vertical_scale_m` | float | `20.0` | `> 0`; vertical decay length for guild-dependent disturbance sensitivity |
| `habituation_rate` | float | `0.0` | `>= 0`; habituation decay rate `eta` in `A^(n) = A0 * exp(-eta * n)` (§7.6, eq. 51). `0.0` disables habituation. See "Milestone-6 additions" below for its (currently analysis-only) scope |
| `approach_radius_m` | float \| null | `null` | `> 0` if set; radius at which a mobile platform begins disturbing callers during its *approach*, before it reaches its recording waypoint. `null` (the default) means "no override" — the UAV/UGV surveys fall back to using `radius_m` as the approach radius too |

`enabled`/`behavioral_suppression`/`masking` are the Milestone-1/2 toggles;
`suppression_amplitude` through `vertical_scale_m` are Milestone-3 additions;
`habituation_rate` and `approach_radius_m` are Milestone-6 additions. All the
numeric fields carry defaults so that pre-M3/pre-M6 configs that omit them
continue to load unchanged. The mechanism they parametrize
(`forest_acoustics.disturbance`) is consumed by both the UAV- and UGV-survey
paths (`forest_acoustics.disturbance.apply_suppression`, called once per
visited waypoint): it thins the pre-generated call set by an independent
Bernoulli draw per call, with drop probability
`suppression_amplitude * exposure_factor(...) * exp(-elapsed_s / recovery_time_s)`,
clipped to `[0, 1]`. `enabled=False`, `behavioral_suppression=False`, or
`suppression_amplitude=0.0` are each independently a no-op (identity on the
call set, no random draws consumed). The static-survey path does not call
`apply_suppression` at all (a stationary platform is deployed once, not
routed past callers repeatedly), so these fields currently only affect
UAV/UGV scenarios.

**`masking` is an active, independently-gated toggle as of Milestone 6**
(superseding the Milestone-3-era placeholder behavior): when `True`, the
platform's mode-dependent self-noise is passed to `observe_calls` as
`platform_noise_db`, as before; when `False`, `platform_noise_db=float("-inf")`
is passed instead (an acoustically silent platform for detection purposes).
This is independent of `behavioral_suppression`'s own gate inside
`apply_suppression`, so all four `(masking, behavioral_suppression)`
combinations are distinct, reachable survey conditions — see
`docs/architecture.md`'s "Milestone 6 status".

### `platforms` (`PlatformsCfg`)

Three required sub-sections, each a `PlatformCfg`:

| Field | Type | Default |
|---|---|---|
| `platforms.static.enabled` | bool | `true` |
| `platforms.static.config` | str \| null | `null` |
| `platforms.uav.enabled` | bool | `true` |
| `platforms.uav.config` | str \| null | `null` |
| `platforms.ugv.enabled` | bool | `true` |
| `platforms.ugv.config` | str \| null | `null` |

`config` is an optional path to a platform-specific configuration file.
`platforms.static.config` is consumed by the Milestone-2 static-survey path
(loaded as a `StaticStationCfg`, see below); `platforms.uav.config` is
consumed by the Milestone-3 UAV-survey path (loaded as a `UAVCfg`, see
"Milestone-3 additions" below); `platforms.ugv.config` is consumed by the
Milestone-4 UGV-survey path (loaded as a `UGVCfg`, see "Milestone-4
additions" below). `enabled` is consulted by the engine dispatch
(`_uses_static_survey`, `_uses_uav_survey`, `_uses_ugv_survey`) — at least
one of the three platforms must be `true`.

### `experiment` (`ExperimentCfg`)

| Field | Type | Default | Constraint |
|---|---|---|---|
| `priority` | int | `1` | `>= 0` |
| `budget_type` | enum `BudgetType` | `equal_cost` | one of the values below |
| `output_dir` | str | `results/priority1_equal_cost` | — |

`BudgetType` values (`forest_acoustics.config.models.BudgetType`):

- `equal_cost`
- `equal_operating_cost`
- `equal_time`
- `equal_energy`
- `equal_labor`
- `equal_audio`
- `equal_sensor_hours`

Per `CLAUDE.md`, these budget types must never be combined into a single
unspecified notion of "fairness"; every result must state which one was
used. `budget_type` is recorded verbatim into every output row's
`budget_type` provenance column. It does not automatically change how a
run executes: a budget-matched *static* network is expressed simply as a
second `StaticStationCfg` with a different `n_stations` (see
`platforms.energy.match_budget_n_stations` for deriving a matched count
from a reference sensor-hours budget, and `StaticStationCfg.budget_matched`
below for labeling one). Richer, automatic cost-based matching (equal
acquisition/operating cost, equal labor, ...) is Milestone-5+ experiment-
layer scope.

## Milestone-2 standalone schemas

These three models (`forest_acoustics.config.models`) are loaded from their
own YAML files rather than nested inside `RunConfig`; each has a
`from_yaml(path)` classmethod. All reject unknown fields
(`extra="forbid"`), like every other config section.

### Species/guild community (`SpeciesConfig`, referenced by `community.species_config`)

A `SpeciesConfig` is `{guilds: list[GuildCfg]}`; guild `id`s must be unique
and there must be at least one guild. Each `GuildCfg`:

| Field | Type | Default | Constraint |
|---|---|---|---|
| `id` | str | *(required)* | must be unique within the community |
| `rare` | bool | `false` | flags the guild for the rare-species-detection metric |
| `occupancy` | `OccupancyCfg` | *(required)* | — |
| `vertical` | `VerticalCfg` | *(required)* | — |
| `calling` | `CallingCfg` | *(required)* | — |
| `source` | `SourceCfg` | *(required)* | — |

**`OccupancyCfg`** — `logit(psi) = intercept_logit + habitat_coef * habitat_covariate`:

| Field | Type | Default |
|---|---|---|
| `intercept_logit` | float | *(required)* |
| `habitat_coef` | float | `0.0` |

**`VerticalCfg`** — truncated-normal height above local ground, capped by local canopy:

| Field | Type | Default | Constraint |
|---|---|---|---|
| `z_min_m` | float | *(required)* | `>= 0` |
| `z_max_m` | float | *(required)* | `> z_min_m` |
| `mean_m` | float | *(required)* | — |
| `sd_m` | float | *(required)* | `>= 0` |

**`CallingCfg`** — inhomogeneous-Poisson call rate:

| Field | Type | Default | Constraint |
|---|---|---|---|
| `base_rate_per_hour` | float | *(required)* | `>= 0`; the *peak-hour* rate for `diel="gaussian"`, not a 24 h average |
| `diel` | `"uniform"` \| `"gaussian"` | `"uniform"` | — |
| `diel_peak_hour` | float | `6.0` | in `[0, 24)` |
| `diel_width_hour` | float | `3.0` | `> 0` |

**`SourceCfg`** — per-call attribute distributions:

| Field | Type | Default | Constraint |
|---|---|---|---|
| `level_db_mean` | float | *(required)* | — |
| `level_db_sd` | float | `0.0` | `>= 0` |
| `center_frequency_hz` | float | *(required)* | `> 0` |
| `center_frequency_sd_hz` | float | `0.0` | `>= 0` |
| `bandwidth_hz` | float | *(required)* | `> 0` |
| `duration_s_mean` | float | *(required)* | `> 0` |
| `duration_s_sd` | float | `0.0` | `>= 0` |

The bundled community is `configs/species/default_guilds.yaml`: four guilds
spanning vertical strata and calling rarity (`ground_frog`,
`understory_bird`, `canopy_bird`, `rare_canopy`; the latter flagged
`rare: true` with `intercept_logit: -2.5`, i.e. `psi ≈ 0.076` at zero
habitat covariate).

### Sensor (`SensorCfg`, referenced from a platform config's `sensor:` block or standalone)

| Field | Type | Default | Constraint |
|---|---|---|---|
| `id` | str | `"default"` | — |
| `self_noise_db` | float | *(required)* | — |
| `sensitivity_db` | float | `0.0` | — |
| `passband_low_hz` | float | *(required)* | `> 0` |
| `passband_high_hz` | float | *(required)* | `> passband_low_hz` |
| `mounting_height_m` | float | *(required)* | `>= 0` |
| `directivity` | `"omni"` | `"omni"` | only value currently supported |
| `array_size` | int | `1` | `>= 1` |
| `array_gain_db` | float | `0.0` | applied only when `array_size > 1` (see `sensors.microphone.array_gain_db`) |

The bundled default is `configs/sensors/default.yaml` (also inlined as the
`sensor:` block of `configs/platforms/static_default.yaml`).

### Static-station network (`StaticStationCfg`, referenced by `platforms.static.config`)

| Field | Type | Default | Constraint |
|---|---|---|---|
| `n_stations` | int | *(required)* | `>= 1` |
| `placement` | `"random"` \| `"grid"` \| `"habitat_stratified"` \| `"maximin"` | `"grid"` | — |
| `recording` | `"continuous"` \| `"scheduled"` | `"continuous"` | continuous forces `duty_cycle=1.0` regardless of the configured value |
| `duty_cycle` | float | `1.0` | in `(0, 1]` |
| `occasions` | int | `1` | `>= 1` |
| `occasion_length_s` | float | *(required)* | `> 0` |
| `deploy_disturbance_db` | float | `0.0` | amplitude only — no behavioral effect is implemented yet (Milestone 6) |
| `sensor` | `SensorCfg` | *(required)* | — |
| `battery_wh` | float \| null | `null` | `null` = unconstrained |
| `storage_gb` | float \| null | `null` | `null` = unconstrained |
| `record_power_w` | float \| null | `null` | `null` = zero energy cost |
| `data_rate_mb_s` | float \| null | `null` | `null` = zero data volume |
| `budget_matched` | bool | `false` | a provenance/labeling flag only — setting it does **not** itself recompute `n_stations`; see `platforms.energy.match_budget_n_stations` |

The bundled default is `configs/platforms/static_default.yaml`: 16 stations,
grid placement, continuous recording, 6 occasions of 1 hour each (spaced
evenly across the survey duration).

## Milestone-3 additions

### UAV platform (`UAVCfg`, referenced by `platforms.uav.config`)

Loaded from its own standalone YAML file via `UAVCfg.from_yaml(path)`, like
`StaticStationCfg`. Rejects unknown fields (`extra="forbid"`). In-flight
power follows the quadratic payload-power model of math-model doc §11.3
(eq. 85): `P_flight = power_flight_base_w + power_flight_payload_w_per_kg *
payload_mass_kg + power_flight_payload_w_per_kg2 * payload_mass_kg**2`.

| Field | Type | Default | Constraint |
|---|---|---|---|
| `base_x_m` | float \| null | `null` | `null` = engine resolves to the domain center at survey time |
| `base_y_m` | float \| null | `null` | `null` = engine resolves to the domain center at survey time |
| `cruise_speed_ms` | float | *(required)* | `> 0`; horizontal transit (cruise) speed between waypoints |
| `recording_altitude_m` | float | *(required)* | `> 0`; hover/recording altitude above local ground or canopy |
| `battery_wh` | float | *(required)* | `> 0`; total usable battery energy |
| `reserve_fraction` | float | `0.2` | in `[0, 1)`; fraction of `battery_wh` reserved for the return-to-base leg — the mission must terminate before dipping into this reserve |
| `payload_mass_kg` | float | `0.5` | `>= 0`; carried sensor/array payload mass |
| `power_flight_base_w` | float | *(required)* | `> 0`; in-flight power coefficient `P0` |
| `power_flight_payload_w_per_kg` | float | `0.0` | `>= 0`; in-flight power coefficient `a1` |
| `power_flight_payload_w_per_kg2` | float | `0.0` | `>= 0`; in-flight power coefficient `a2` |
| `power_hover_w` | float | *(required)* | `> 0`; electrical power draw while hovering |
| `power_landed_w` | float | `0.0` | `>= 0`; electrical power draw while landed/perched |
| `power_idle_w` | float | `0.0` | `>= 0`; electrical power draw while idle |
| `takeoff_time_s` | float | `0.0` | `>= 0`; fixed takeoff maneuver time, costed at flight power |
| `landing_time_s` | float | `0.0` | `>= 0`; fixed landing maneuver time, costed at flight power |
| `recording_mode` | `"hover"` \| `"landed"` | `"hover"` | whether recording happens while hovering or after landing/perching |
| `dwell_s` | float | *(required)* | `> 0`; recording duration per waypoint |
| `launch_time_s` | float | `21600.0` | in `[0, 86400)`; time of day (seconds since midnight) the mission launches — default `21600.0` = 06:00 (dawn chorus). A single-pass mission samples a narrow diel slice anchored at this offset, not the full 24 h cycle |
| `self_noise_hover_db` | float | *(required)* | mode-dependent platform self-noise at the sensor while hovering |
| `self_noise_transit_db` | float | *(required)* | mode-dependent platform self-noise while in transit |
| `self_noise_landed_db` | float | *(required)* | mode-dependent platform self-noise while landed/perched |
| `route_policy` | `"coverage"` \| `"nearest"` \| `"random"` \| `"stratified"` | `"coverage"` | waypoint-ordering policy name, passed to `forest_acoustics.routing.make_policy` (`"nearest"` is an alias for `"coverage"`) |
| `n_waypoints` | int | *(required)* | `>= 1`; maximum number of candidate waypoints considered per mission |
| `landing_canopy_cover_max` | float | `0.3` | in `[0, 1]`; landing is feasible only where local canopy cover is at or below this fraction (used when `recording_mode == "landed"`) |
| `sensor` | `SensorCfg` | *(required)* | — |

The bundled default is `configs/platforms/uav_default.yaml`: cruise speed
10 m/s, 15 m recording altitude, 200 Wh battery, 0.2 reserve fraction,
0.5 kg payload, flight power `150 + 20 * payload_mass_kg` W, hover recording
at 600 s (10 min) dwell per waypoint, launch at 06:00, self-noise
55/45/25 dB (transit/hover/landed), 12 candidate waypoints, greedy
nearest-neighbor (`"coverage"`) routing.

### `DisturbanceCfg` numeric fields

See the updated `disturbance` (`DisturbanceCfg`) table above — Milestone 3
adds `suppression_amplitude`, `radius_m`, `recovery_time_s`, and
`vertical_scale_m` to the existing `enabled`/`behavioral_suppression`/
`masking` toggles.

### Example: `configs/platforms/uav_default.yaml`

```yaml
cruise_speed_ms: 10.0
recording_altitude_m: 15.0

battery_wh: 200.0
reserve_fraction: 0.2
payload_mass_kg: 0.5

power_flight_base_w: 150.0
power_flight_payload_w_per_kg: 20.0

power_hover_w: 180.0
power_landed_w: 5.0

recording_mode: hover
dwell_s: 600.0
launch_time_s: 21600.0

self_noise_hover_db: 45.0
self_noise_transit_db: 55.0
self_noise_landed_db: 25.0

route_policy: coverage
n_waypoints: 12
landing_canopy_cover_max: 0.3

sensor:
  id: uav_default
  self_noise_db: 20.0
  passband_low_hz: 100.0
  passband_high_hz: 15000.0
  mounting_height_m: 1.5
```

(abridged — see the full file for `base_x_m`/`base_y_m`, `takeoff_time_s`/
`landing_time_s`, `power_idle_w`, and the full `sensor:` block.)

### Example: `configs/experiments/m3_uav.yaml`

The Milestone-3 end-to-end scenario: a small, fast UAV-only survey with
behavioral disturbance enabled, over the same 400 m x 400 m environment as
`m2_static.yaml`:

```yaml
simulation:
  duration_s: 86400       # one day
  master_seed: 20260727
  replications: 2

environment:
  width_m: 400
  height_m: 400
  resolution_m: 20

community:
  species_config: configs/species/default_guilds.yaml

disturbance:
  enabled: true
  behavioral_suppression: true
  masking: true
  suppression_amplitude: 0.6
  radius_m: 40.0
  recovery_time_s: 300.0

platforms:
  static:
    enabled: false
  uav:
    enabled: true
    config: configs/platforms/uav_default.yaml
  ugv:
    enabled: false

experiment:
  budget_type: equal_time
  output_dir: results/m3_uav
```

Run it:

```bash
forest-acoustics run configs/experiments/m3_uav.yaml
```

See `docs/architecture.md`'s "Milestone 3 status" for the resulting data
flow and `docs/reproducibility.md` for the UAV-survey RNG stream usage.

## Milestone-4 additions

### Traversability model (`TraversabilityCfg`, referenced by `environment.traversability_params`)

Not a standalone file — `TraversabilityCfg` is a nested block inside
`RunConfig.environment` (see the `environment` table above), unlike
`UGVCfg`/`UAVCfg`/`StaticStationCfg`, which are separate files. It carries
documented defaults for every field, so omitting the whole
`traversability_params` block (as every Milestone-1/2/3 config does) falls
back to those defaults exactly (`environment.traversability.traversability_field`
and `build_traversability_graph` construct a bare `TraversabilityCfg()` when
`traversability_params is None`).

The per-cell traversability score (math-model doc §4.4):

```text
tau = sigmoid(intercept
              - slope_coef * slope_penalty
              - roughness_coef * roughness_penalty
              - vegetation_coef * vegetation_penalty
              - obstacle_coef * obstacle_indicator)
```

A cell is passable when `tau >= passable_threshold` and it is not an
explicit obstacle. The `edge_*` weights instead parametrize the *graph* edge
cost between two adjacent passable cells (§12.2):

```text
cost(u, v) = edge_distance_weight * step_dist_m
           + edge_slope_weight * |elev_v - elev_u|
           + edge_roughness_weight * roughness_avg
           + edge_obstacle_weight * obstacle_proximity
```

| Field | Type | Default | Constraint |
|---|---|---|---|
| `slope_coef` | float | `5.0` | `>= 0`; sigmoid weight on the per-cell slope penalty |
| `roughness_coef` | float | `3.0` | `>= 0`; sigmoid weight on the per-cell terrain-roughness penalty |
| `vegetation_coef` | float | `2.0` | `>= 0`; sigmoid weight on the per-cell vegetation-obstruction penalty (`env.canopy_cover` directly) |
| `obstacle_coef` | float | `8.0` | `>= 0`; sigmoid weight on the per-cell explicit-obstacle indicator |
| `intercept` | float | `2.0` | baseline traversability logit before penalties |
| `passable_threshold` | float | `0.5` | in `(0, 1)`; minimum `tau` for a cell to be passable |
| `obstacle_density` | float | `0.15` | in `[0, 1]`; fraction of grid cells drawn as synthetic (impassable) obstacles |
| `edge_distance_weight` | float | `1.0` | `>= 0`; graph edge-cost weight on raw travel distance |
| `edge_slope_weight` | float | `1.0` | `>= 0`; graph edge-cost weight on raw elevation difference along an edge |
| `edge_roughness_weight` | float | `1.0` | `>= 0`; graph edge-cost weight on average terrain roughness along an edge |
| `edge_obstacle_weight` | float | `1.0` | `>= 0`; graph edge-cost weight on average obstacle proximity along an edge |

The slope penalty comes from the clipped gradient magnitude of
`env.ground_elevation_m` (`[0, 1]`, 0 on flat terrain); the roughness
penalty comes from the local (8-neighbor) variation of `env.canopy_height_m`,
normalized by its own scenario-relative maximum. Both are documented,
data-relative MVP proxies (see `forest_acoustics.environment.traversability`
module docstring), not hidden corrections. The obstacle mask itself is drawn
uniformly at random (without replacement) to match `obstacle_density`
exactly; when no generator is injected, a fixed default-seeded generator
(seed `0`) is used so the field is still deterministic.

### UGV platform (`UGVCfg`, referenced by `platforms.ugv.config`)

Loaded from its own standalone YAML file via `UGVCfg.from_yaml(path)`, like
`UAVCfg`/`StaticStationCfg`. Rejects unknown fields (`extra="forbid"`).
Unlike the UAV, the UGV is slow but long-endurance and carries a larger
payload; payload mass trades off against speed but *improves* sensor
quality, and driving power depends on both payload and speed (math-model
doc §12.4):

```text
v_max(m)      = max_speed_ms * exp(-speed_payload_decay_per_kg * m)   # eq. 98
Q_sensor(m)   = sensor_quality_gain_per_kg * m                        # eq. 97 (Q0 = 0)
P_drive(m, v) = power_drive_base_w
                + power_drive_payload_w_per_kg * m
                + power_drive_speed_w_per_m2s2 * v**2                # eq. 96, 99
```

A UGV mission has three per-waypoint stages (§13): transit (graph-routed at
`v_max(m)`), settling (mechanical/vibration settle-down after arrival,
before recording), and recording (stationary dwell).

| Field | Type | Default | Constraint |
|---|---|---|---|
| `base_x_m` | float \| null | `null` | `null` = engine resolves to the environment grid's geometric center at survey time |
| `base_y_m` | float \| null | `null` | `null` = engine resolves to the environment grid's geometric center at survey time |
| `max_speed_ms` | float | *(required)* | `> 0`; unladen top speed on the traversability graph, `v0` |
| `battery_wh` | float | *(required)* | `> 0`; total usable battery energy |
| `reserve_fraction` | float | `0.15` | in `[0, 1)`; fraction of `battery_wh` reserved for the return-to-base leg |
| `payload_mass_kg` | float | `5.0` | `>= 0`; carried sensor/array payload mass |
| `speed_payload_decay_per_kg` | float | `0.02` | `>= 0`; payload-dependent speed decay rate, `alpha_v` (eq. 98) |
| `sensor_quality_gain_per_kg` | float | `0.5` | `>= 0`; payload-dependent sensor-quality gain, `alpha_Q` (eq. 97); `0.0` is the equal-sensor ablation |
| `power_drive_base_w` | float | *(required)* | `> 0`; driving power coefficient `P0` |
| `power_drive_payload_w_per_kg` | float | `0.0` | `>= 0`; driving power coefficient `alpha_P` |
| `power_drive_speed_w_per_m2s2` | float | `0.0` | `>= 0`; driving power coefficient `av` |
| `power_settle_w` | float | `0.0` | `>= 0`; electrical power draw while settling |
| `power_record_w` | float | `0.0` | `>= 0`; electrical power draw while recording |
| `power_idle_w` | float | `0.0` | `>= 0`; electrical power draw while idle |
| `settling_time_s` | float | *(required)* | `>= 0`; time to mechanically settle after arrival, before recording begins |
| `dwell_s` | float | *(required)* | `> 0`; recording duration per waypoint |
| `self_noise_transit_db` | float | *(required)* | mode-dependent platform self-noise while driving |
| `self_noise_settling_db` | float | *(required)* | mode-dependent platform self-noise while settling |
| `self_noise_recording_db` | float | *(required)* | mode-dependent platform self-noise while stationary and recording (expected quietest) |
| `mast_height_m` | float | `2.0` | `>= 0`; mast-mounted microphone height above local ground |
| `route_policy` | `"coverage"` \| `"nearest"` \| `"random"` \| `"stratified"` | `"coverage"` | recorded into output provenance (`policy` column); **not yet consumed** by `plan_ugv_mission`, which always performs its own deterministic greedy nearest-neighbor tour over graph cost (see `docs/architecture.md`'s "Milestone 4 status") |
| `n_waypoints` | int | *(required)* | `>= 1`; maximum number of candidate waypoints considered per mission |
| `sensor` | `SensorCfg` | *(required)* | — |

The bundled default is `configs/platforms/ugv_default.yaml`: 1.0 m/s unladen
top speed, 2000 Wh battery, 0.15 reserve fraction, 5 kg payload, driving
power `40 + 2*payload_mass_kg + 5*v**2` W, 120 s settling, 1800 s (30 min)
recording dwell per waypoint, self-noise 50/35/22 dB
(transit/settling/recording), 2 m mast height, 9 candidate waypoints,
`"coverage"` route policy, single-microphone sensor (`array_size: 1`).

### Example: `configs/platforms/ugv_default.yaml`

```yaml
max_speed_ms: 1.0

battery_wh: 2000.0
reserve_fraction: 0.15

payload_mass_kg: 5.0
speed_payload_decay_per_kg: 0.02
sensor_quality_gain_per_kg: 0.5

power_drive_base_w: 40.0
power_drive_payload_w_per_kg: 2.0
power_drive_speed_w_per_m2s2: 5.0
power_settle_w: 3.0
power_record_w: 8.0
power_idle_w: 2.0

settling_time_s: 120.0
dwell_s: 1800.0

self_noise_transit_db: 50.0
self_noise_settling_db: 35.0
self_noise_recording_db: 22.0

mast_height_m: 2.0

route_policy: coverage
n_waypoints: 9

sensor:
  id: ugv_default
  self_noise_db: 18.0
  sensitivity_db: 0.0
  passband_low_hz: 50.0
  passband_high_hz: 15000.0
  mounting_height_m: 2.0
  directivity: omni
  array_size: 1
  array_gain_db: 0.0
```

(abridged — see the full file for `base_x_m`/`base_y_m` and the file's own
inline comments.) `array_size: 1` is a single-microphone UGV payload;
setting `array_size > 1` (with a corresponding `array_gain_db`) enables an
array-equipped payload variant for equal-sensor vs. enhanced-payload
ablation experiments — `array_size`/`array_gain_db` feed into
`observe_calls` independently of the `sensor_quality_gain_per_kg` bonus
described above (see `docs/architecture.md`'s note on `sensor_gain_db`).

### Example: `configs/experiments/m4_ugv.yaml`

The Milestone-4 end-to-end scenario: a small, slow, long-endurance UGV-only
survey with behavioral disturbance enabled and an explicit
`traversability_params` override, over the same 400 m x 400 m environment as
`m2_static.yaml`/`m3_uav.yaml`:

```yaml
simulation:
  duration_s: 86400       # one day
  master_seed: 20260727
  replications: 2

environment:
  width_m: 400
  height_m: 400
  resolution_m: 20
  traversability_params:
    intercept: 2.5
    passable_threshold: 0.5
    obstacle_density: 0.05

community:
  species_config: configs/species/default_guilds.yaml

disturbance:
  enabled: true
  behavioral_suppression: true
  masking: true
  suppression_amplitude: 0.6
  radius_m: 40.0
  recovery_time_s: 300.0

platforms:
  static:
    enabled: false
  uav:
    enabled: false
  ugv:
    enabled: true
    config: configs/platforms/ugv_default.yaml

experiment:
  budget_type: equal_time
  output_dir: results/m4_ugv
```

Run it:

```bash
forest-acoustics run configs/experiments/m4_ugv.yaml
```

The scenario's `traversability_params` (`intercept=2.5`,
`obstacle_density=0.05`) is deliberately more traversable than the module
default (`intercept=2.0`, `obstacle_density=0.15`), per the config file's
own comment: "most candidate sites are reachable ... but sparse obstacles
occasionally isolate a target". See `docs/architecture.md`'s "Milestone 4
status" for the resulting data flow and demonstrated outcome, and
`docs/reproducibility.md` for the UGV-survey RNG stream usage.

## Milestone-5 additions: the experiment manifest

`ExperimentManifest` (`forest_acoustics.config.models.ExperimentManifest`) is
a **separate top-level schema, not nested inside `RunConfig`**. It describes
a scenario matrix: a base `RunConfig` YAML file crossed with named factors,
each factor an ordered list of level names, each level a config-override
fragment to deep-merge onto the base config for any cell that selects it.
Loaded from its own standalone YAML file via `ExperimentManifest.from_yaml(path)`
(also exposed as `forest_acoustics.experiments.load_experiment_manifest`).
Rejects unknown fields (`extra="forbid"`), like every other config section.

| Field | Type | Constraint |
|---|---|---|
| `name` | str | — |
| `base_config` | str | path to a base `RunConfig` YAML fragment, resolved the same way as other config-path fields (relative to the caller's working directory, by convention the repository root) |
| `output_dir` | str | destination directory for the experiment batch's outputs (see `docs/output_schema.md`) |
| `replications` | int | `>= 1`; overrides the merged config's `simulation.replications` for **every** cell |
| `master_seed` | int \| null | if set, overrides the merged config's `simulation.master_seed` for every cell; if `null`, each cell keeps whatever its own merge resolves to |
| `factors` | `dict[str, list[str]]` | factor name -> ordered list of level names selected for this manifest; must be non-empty, and every factor must list at least one level |
| `levels` | `dict[str, dict[str, dict]]` | factor name -> level name -> nested config-override dict, merged onto the base config dict for any cell that selects that level |

Validation (`ExperimentManifest`'s own `model_validator`, raised as a
pydantic `ValidationError` — the same clean `ERROR: <message>` CLI contract
as any other config error):

- `factors` must be non-empty.
- Every factor named in `factors` must have a corresponding entry in
  `levels`.
- Every factor must list at least one level name.
- Every level name listed under a factor in `factors` must have a
  corresponding entry under that factor in `levels`.

### The factors/levels override mechanism and deep-merge precedence

`forest_acoustics.experiments.matrix.generate_scenarios` expands a manifest
into one `ScenarioCell` per combination in the Cartesian product of
`factors`' levels (see `docs/architecture.md`'s "Milestone 5 status" and
`docs/experiment_execution.md`). For each combination:

1. Start from the base config dict: `base_config`'s YAML deep-merged over
   `configs/defaults/base.yaml`, exactly as `config.loading.load_config`
   resolves a single config.
2. For each factor, **in the order the factor names appear in the
   manifest's `factors` mapping**, deep-merge that combination's selected
   level's override dict onto the running config dict. Deep-merge follows
   the same recursive-dict-merge / scalar-and-list-replace semantics as
   `load_config`'s own merge (see "How configuration is resolved" above).
3. **A later-listed factor's override wins over an earlier-listed factor's
   override on any key both happen to set.** For example, in
   `configs/experiments/priority1_pilot.yaml` (`factors: {platform: [...],
   traversability: [...], budget: [...]}`), `budget`'s level overrides would
   win over `traversability`'s on any shared key, since `budget` is listed
   last — in the bundled pilot, no two factors actually touch the same key,
   so this precedence rule is not exercised by the pilot itself, but it is
   exercised (and tested) directly: see `tests/unit/test_experiment_matrix.py::test_later_factor_overrides_earlier_on_shared_key`.
4. Apply `replications`/`master_seed` (if set) onto the merged
   `simulation` block.
5. Construct and validate a `RunConfig` from the fully merged dict; a cell
   that fails to construct/validate raises `ValueError` naming the
   offending `factor_levels`, rather than silently being dropped from the
   matrix.

Each cell's `scenario_id` is the first 12 hex characters of the SHA-256
digest of its `factor_levels` dict, JSON-serialized with sorted keys — stable
regardless of Python dict iteration/insertion order, and identical across
repeated calls to `generate_scenarios` for the same manifest.

### The Priority-1 pilot manifest and base config

`configs/experiments/priority1_pilot.yaml` is the bundled example: a 3
(`platform`: static/uav/ugv) x 2 (`traversability`: high/low) x 2 (`budget`:
equal_time/equal_cost) = 12-cell matrix over
`configs/experiments/pilot_base.yaml`:

```yaml
name: priority1_pilot
base_config: configs/experiments/pilot_base.yaml
output_dir: results/priority1_pilot
replications: 2
master_seed: 20260727

factors:
  platform: [static, uav, ugv]
  traversability: [high, low]
  budget: [equal_time, equal_cost]

levels:
  platform:
    static:
      platforms:
        static: {enabled: true, config: configs/platforms/static_default.yaml}
        uav: {enabled: false}
        ugv: {enabled: false}
    uav:
      platforms:
        static: {enabled: false}
        uav: {enabled: true, config: configs/platforms/uav_default.yaml}
        ugv: {enabled: false}
    ugv:
      platforms:
        static: {enabled: false}
        uav: {enabled: false}
        ugv: {enabled: true, config: configs/platforms/ugv_default.yaml}

  traversability:
    high:
      environment:
        traversability_params: {intercept: 3.0, passable_threshold: 0.4}
    low:
      environment:
        traversability_params: {intercept: 1.8, passable_threshold: 0.55}

  budget:
    equal_time:
      experiment: {budget_type: equal_time}
    equal_cost:
      experiment: {budget_type: equal_cost}
```

(abridged — see the full file for its explanatory header comments.)
`pilot_base.yaml` is a small/fast base scenario (400 m x 400 m, 20 m
resolution, one day duration, the bundled `default_guilds.yaml` community)
with **all three platforms disabled**: each cell's `platform` factor level
is what re-enables exactly one of them, so a misconfigured cell that failed
to re-enable any platform would be caught immediately by
`validate_config`'s "at least one platform enabled" check rather than
silently running all three at once.

The `platform` factor is what makes this a **cross-platform** comparison
matrix — a manifest is not required to vary platform at all (it could
instead vary only, say, `traversability` for a UGV-only sensitivity sweep),
but the Priority-1 pilot's whole purpose is to compare `static`/`uav`/`ugv`
head-to-head, so each of the twelve cells enables exactly one platform.

The `budget` factor here is a **reported label only**: it sets each cell's
`experiment.budget_type` provenance column but does not itself constrain any
cell's resource use (mission duration, replication count, fleet size, ...)
to be equal across platforms. Real, automatic budget matching across
cost/time/energy/labor/audio budgets (CLAUDE.md's "Budget matching") is a
later milestone — treat `budget` as documentation of *intent*, not an
enforced constraint, until that milestone lands.

See `docs/experiment_execution.md` for how to run this manifest, and
`docs/architecture.md`'s "Milestone 5 status" for the platform-comparison
outcome it produces.

## Milestone-6 additions

### `DisturbanceCfg`: `habituation_rate` and `approach_radius_m`

See the updated `disturbance` (`DisturbanceCfg`) table above. Both fields
carry defaults (`0.0` and `null` respectively) that reproduce pre-Milestone-6
behavior exactly: `habituation_rate=0.0` disables habituation (the amplitude
used by `apply_suppression` is unaffected), and `approach_radius_m=null`
makes the UAV/UGV surveys use `radius_m` as the approach radius, which is
also the pre-Milestone-6 behavior (disturbance onset at the recording
waypoint's arrival instant, using the same spatial radius that already
governed the exposure kernel).

`approach_radius_m` is consumed directly by `run_uav_survey`/`run_ugv_survey`
(see `docs/architecture.md`'s "Approach disturbance"). `habituation_rate` is
**not** currently consumed by either survey pipeline: it parametrizes the
standalone `forest_acoustics.disturbance.habituated_amplitude` function
(§7.6, eq. 51), which is unit- and verification-tested directly
(`tests/unit/test_repeated_exposure.py`,
`tests/verification/test_disturbance_study_limits.py`) but not yet wired
into a multi-visit survey's per-caller exposure tracking. Setting it in a
`RunConfig` validates and loads correctly but currently has no effect on
`run_uav_survey`/`run_ugv_survey` output — a documented current limitation
(see `docs/assumptions.md`).

### UGV settling-time config-path variants

`configs/platforms/ugv_settle_short.yaml`, `ugv_settle_medium.yaml`, and
`ugv_settle_long.yaml` are byte-identical to `configs/platforms/ugv_default.yaml`
except for `settling_time_s` (`0.0` / `300.0` / `1200.0` s respectively).
They exist because `settling_time_s` lives inside the UGV platform config
*file* referenced by `platforms.ugv.config`, not a `RunConfig`-level key an
`ExperimentManifest` factor's deep-merge can override directly — the merge
only ever sees the path string, never the referenced file's contents (the
same config-path-variant pattern already used for factors that must vary a
platform-config field; see `docs/experiment_execution.md`'s Priority-2
worked example). A factor level that needs a different `settling_time_s`
therefore points `platforms.ugv.config` at one of these three files instead.

### The Priority-2 disturbance-study manifest (`configs/experiments/priority2_disturbance.yaml`)

An 18-cell scenario matrix — 3 `settling` levels (`short`/`medium`/`long`,
via the config-path variants above) x 3 `amplitude` levels (`none`/`moderate`/
`strong`, setting `disturbance.suppression_amplitude` to `0.0`/`0.5`/`0.9`)
x 2 `recovery` levels (`fast`/`slow`, setting `disturbance.recovery_time_s`
to `300.0`/`1200.0`) — over `configs/experiments/pilot_base.yaml`, restricted
to the UGV platform only (every `settling` level's override disables
`static`/`uav` and enables `ugv`). It is an ordinary `ExperimentManifest`,
validated and expanded by the unchanged Milestone-5
`generate_scenarios`/`run_experiment` machinery — no manifest-schema or
runner change was needed for Milestone 6. See `docs/experiment_execution.md`
for how to run it and read its recovery curve.

## Milestone-7 additions

Milestone 7 (causal ablations, global sensitivity analysis, Pareto/ranking-
uncertainty analysis, phase-diagram plotting) adds **no new fields** to
`RunConfig`, `ExperimentManifest`, or any standalone schema — every M7
function reads an already-produced output table (`aggregated_metrics.parquet`,
`replication_metrics.parquet`, `platform_comparison.parquet`) or a
caller-supplied function, not a new config section. It adds one bundled
manifest and one new optional package dependency.

### The Priority-3 ablation manifest (`configs/experiments/priority3_ablation.yaml`)

An ordinary `ExperimentManifest` — same schema, same
`generate_scenarios`/`run_experiment` machinery as Priority 1/2, no manifest-
schema or runner change was needed for Milestone 7 either. It is a 2
(`platform`: uav/ugv) x 2 (`disturbance`: on/off) x 2 (`masking`: on/off) =
8-cell matrix over `configs/experiments/pilot_base.yaml`, restricted to the
two mobile platforms (the static platform never moves, so it has no approach
disturbance or transit self-noise to ablate against):

```yaml
name: priority3_ablation
base_config: configs/experiments/pilot_base.yaml
output_dir: results/priority3_ablation
replications: 3
master_seed: 20260728

factors:
  platform: [uav, ugv]
  disturbance: ["on", "off"]
  masking: ["on", "off"]

levels:
  platform:
    uav:
      platforms: {static: {enabled: false}, uav: {enabled: true, config: configs/platforms/uav_default.yaml}, ugv: {enabled: false}}
    ugv:
      platforms: {static: {enabled: false}, uav: {enabled: false}, ugv: {enabled: true, config: configs/platforms/ugv_default.yaml}}

  disturbance:
    "on":
      disturbance: {enabled: true, behavioral_suppression: true, suppression_amplitude: 0.7}
    "off":
      disturbance: {enabled: false, behavioral_suppression: false}

  masking:
    "on":
      disturbance: {masking: true}
    "off":
      disturbance: {masking: false}
```

(abridged — see the full file for its explanatory header comments.) Two
points specific to this manifest's factor design:

- **`"on"`/`"off"` are quoted.** Bare `on`/`off` are YAML 1.1 boolean
  literals (parsed as `true`/`false`), not the level-name strings
  `generate_scenarios` and `experiments.ablation.factorial_effects` expect —
  quoting keeps them as strings.
- **Factor order matters for the shared `disturbance:` config block.**
  `disturbance` and `masking` both write into the config's `disturbance:`
  block; `masking` is listed last in `factors` (and its levels deliberately
  never set `enabled`/`behavioral_suppression`, and the `disturbance`
  factor's levels never set `masking`) so the two remain fully orthogonal —
  every one of the 2x2 (`disturbance`, `masking`) combinations is reachable
  regardless of merge order, matching the general later-factor-wins
  precedence rule described under "Milestone-5 additions" above.

Running it produces `aggregated_metrics.parquet`, the direct input to
`forest_acoustics.experiments.ablation.ablation_summary` — see
`docs/experiment_execution.md` for the worked example.

### New optional dependency: matplotlib (the `viz` extra)

`forest_acoustics.visualization.phase_diagrams` (`plot_phase_diagram`,
`plot_pareto_front`) imports `matplotlib` lazily, inside each plotting
function, forcing the non-interactive `Agg` backend before `pyplot` is
imported. The package — and `forest_acoustics` generally — imports without
matplotlib installed; only calling a plotting function (or the
`plot-phase-diagram` CLI command) requires it. Install it with either
optional-dependency group:

```bash
pip install -e ".[viz]"   # matplotlib only
pip install -e ".[dev]"   # matplotlib plus the full test/lint/type-check toolchain
```

## Milestone-8 additions

### Classifier-error structural alternative (`ClassifierCfg`, referenced by `acoustics.classifier`)

`ClassifierCfg` (`forest_acoustics.config.models.ClassifierCfg`) is a nested
block inside `RunConfig.acoustics` (like `AmbientNoiseCfg`, not a standalone
file). It parametrizes the config-gated automated-classification stage
(`forest_acoustics.sensors.classifier.apply_classifier`) that all three
survey pipelines apply to already acoustically-*detected* calls — a
separate, optional stage from acoustic detection itself, per CLAUDE.md's
"Classification must be a separate optional stage."

| Field | Type | Default | Constraint |
|---|---|---|---|
| `mode` | `"perfect"` \| `"imperfect"` | `"perfect"` | — |
| `recall` | float | `1.0` | in `[0, 1]`; probability a correctly-detected call is retained (only consulted when `mode == "imperfect"`) |
| `confusion` | float | `0.0` | in `[0, 1]`; probability a retained call is relabeled to a uniformly-random *different* species (only consulted when `mode == "imperfect"`) |

`acoustics.classifier: null` (the `AcousticsCfg` default) and
`acoustics.classifier: {mode: perfect}` are behaviorally identical: every
detected call keeps its true species label, and — critically for
Milestone-8 backward compatibility — **no draw is made on the `"classifier"`
RNG stream in this path**, so every pre-Milestone-8 config (which has no
`classifier` block at all) continues to produce byte-identical output.
`mode: imperfect` applies, per detected call, a **recall** draw (drop with
probability `1 - recall`) then, on retained calls only, a **confusion**
draw (relabel to a uniformly-random different species with probability
`confusion`). See `forest_acoustics.sensors.classifier.apply_classifier`'s
docstring for the exact draw order.

Example — an imperfect classifier with 60% recall and 10% cross-species
confusion:

```yaml
acoustics:
  classifier:
    mode: imperfect
    recall: 0.6
    confusion: 0.1
```

### The Priority-5 robustness manifest (`configs/experiments/priority5_robustness.yaml`)

An ordinary `ExperimentManifest` — same schema, same
`generate_scenarios`/`run_experiment` machinery as every earlier priority
manifest, no manifest-schema or runner change was needed for Milestone 8
either. It is a 3 (`platform`: static/uav/ugv) x 2 (`propagation`:
nominal/misspecified) x 2 (`classifier`: perfect/imperfect) = 12-cell matrix
over `configs/experiments/pilot_base.yaml`:

```yaml
name: priority5_robustness
base_config: configs/experiments/pilot_base.yaml
output_dir: results/priority5_robustness
replications: 3
master_seed: 20260728

factors:
  platform: [static, uav, ugv]
  propagation: [nominal, misspecified]
  classifier: [perfect, imperfect]

levels:
  propagation:
    nominal:
      acoustics: {veg_attenuation_db_per_m: 0.02, stochastic_sd_db: 2.0}
    misspecified:
      acoustics: {veg_attenuation_db_per_m: 0.1, stochastic_sd_db: 6.0}

  classifier:
    perfect:
      acoustics: {classifier: {mode: perfect}}
    imperfect:
      acoustics: {classifier: {mode: imperfect, recall: 0.6, confusion: 0.1}}
```

(abridged — see the full file for the `platform` factor's levels, identical
in form to every earlier manifest's `platform` factor, and its explanatory
header comments.) `propagation` perturbs two existing `AcousticsCfg` fields
(a parameter-misspecification probe: "what if the forest attenuates and
scatters sound more than the nominal model assumes"), not a second
propagation-model *implementation* — `AcousticsCfg.propagation_model`
remains an uninterpreted string (see the `acoustics` table above).
`classifier` perturbs the new `acoustics.classifier` block between the two
Milestone-8 structural alternatives described above. Its
`aggregated_metrics.parquet` is the direct input to
`forest_acoustics.experiments.robustness.robustness_summary`/
`ranking_stability` (see `docs/architecture.md`'s "Milestone 8 status" and
`docs/experiment_execution.md` for a worked example).

## Cross-field validation

`forest_acoustics.config.validation.validate_config` runs after schema
validation and checks invariants that span more than one field:

- `environment.resolution_m`, `environment.width_m`, `environment.height_m`
  are all `> 0`.
- `environment.width_m` and `environment.height_m` must each be evenly
  divisible by `environment.resolution_m` (grid-divisibility check, with a
  small floating-point tolerance).
- `simulation.timestep_s > 0`, `simulation.duration_s > 0`.
- `simulation.replications >= 1`.
- `simulation.master_seed >= 0`.
- `environment.canopy.std_height_m >= 0`.
- At least one of `platforms.static.enabled`, `platforms.uav.enabled`,
  `platforms.ugv.enabled` must be `true`.

Violations raise `forest_acoustics.config.validation.ConfigError`. Most of
these checks are already enforced earlier by pydantic field validators in
`forest_acoustics.config.models` (single-field checks); `validate_config`
re-checks them defensively so a `RunConfig` constructed directly in Python
(bypassing `load_config`) is still validated, and additionally performs the
genuinely cross-field checks (grid divisibility, "at least one platform
enabled") that field-level validators cannot express.

The CLI surfaces both pydantic `ValidationError`s and `ConfigError`s as a
single `ERROR: <message>` line (no traceback).

## Minimal example: the smoke configuration

`configs/experiments/smoke.yaml` is the Priority-0 smoke scenario used by
`forest-acoustics verify` and `scripts/verify_installation.py`. It lists
only the keys that differ from `configs/defaults/base.yaml`:

```yaml
simulation:
  duration_s: 3600
  timestep_s: 1
  master_seed: 20260726
  replications: 3

environment:
  width_m: 40
  height_m: 40
  resolution_m: 10

platforms:
  static:
    enabled: true
  uav:
    enabled: true
  ugv:
    enabled: true

experiment:
  priority: 0
  budget_type: equal_time
  output_dir: results/smoke
```

Everything else (`community`, `acoustics`, `disturbance`, and the
`platforms.*.config` paths) is inherited unchanged from
`configs/defaults/base.yaml`.

Validate it without running anything:

```bash
forest-acoustics validate-config configs/experiments/smoke.yaml
```

Run it:

```bash
forest-acoustics run configs/experiments/smoke.yaml
```

See `docs/reproducibility.md` for what gets written to disk and the
reproducibility guarantees that apply to the resulting output.

## Milestone-2 example: the static-survey scenario

`configs/experiments/m2_static.yaml` runs the real end-to-end static-station
survey (see `docs/architecture.md`'s "Milestone 2 status"). Unlike the
smoke scenario, it sets `community.species_config` and
`platforms.static.config`, and disables `uav`/`ugv`:

```yaml
simulation:
  duration_s: 86400       # one day
  timestep_s: 1
  master_seed: 20260727
  replications: 2

environment:
  width_m: 400
  height_m: 400
  resolution_m: 20

community:
  composition: balanced
  species_config: configs/species/default_guilds.yaml

acoustics:
  propagation_model: band_attenuation
  stochastic_sd_db: 2
  ambient_noise_model: diel_habitat

platforms:
  static:
    enabled: true
    config: configs/platforms/static_default.yaml
  uav:
    enabled: false
  ugv:
    enabled: false

experiment:
  priority: 1
  budget_type: equal_time
  output_dir: results/m2_static
```

Run it:

```bash
forest-acoustics run configs/experiments/m2_static.yaml
```

This writes the standard output tree plus `observations.parquet`, and
populates real ecological/operational metric columns in
`replication_metrics.parquet`/`aggregated_metrics.parquet` instead of the
Milestone-1 `stub_*` placeholders. With the bundled 16-station
`static_default.yaml`, this scenario produces 16 sites x 6 one-hour
occasions = 96 sensor-hours per replication. A budget-matched network with
the same per-station schedule but `n_stations=6` (e.g. via
`platforms.energy.match_budget_n_stations(cfg, "equal_sensor_hours",
reference_sensor_hours=36.0)`) produces 36 sensor-hours instead — see
`docs/architecture.md` and `docs/reproducibility.md` for how full vs.
budget-matched networks are expected to be compared.

## Platform-comparison program additions

New config knobs added for the platform-comparison study
(`docs/platform_comparison_program.md`). All are optional with defaults that
reproduce prior behavior.

### `experiment` (`ExperimentCfg`) additions

- `sensor_regime: "equal" | "payload"` (default `"payload"`) — `"equal"`
  substitutes a common reference microphone for every platform and disables the
  UGV payload sensor-quality/array advantage (isolates mobility from payload).
- `area_ref_width_m: float | null` (default `null`) — reference landscape width
  for the survey-area factor; when set, a mobile platform's `n_waypoints` scales
  by `environment.width_m / area_ref_width_m` (static hardware count unaffected).
- `static_attrition_rate_per_day: float | null` (default `null`) — experiment-
  level override of `StaticStationCfg.attrition_rate_per_day`, so attrition can
  be a scenario-matrix factor.
- `budget_type` now supports `equal_labor` (field-labour-limited static
  deployment) in addition to `equal_cost` and `equal_time`.

### `community` (`CommunityCfg`) additions

- `temporal_regime: "common" | "rare"` (default `"common"`) — `"rare"` makes
  calling rarer and more temporally concentrated.
- `movement_speed_m_per_day: float` (default `0.0`) — animal movement speed;
  `> 0` drifts sources and re-attributes calls to the nearest recording site.

### `StaticStationCfg` addition

- `attrition_rate_per_day: float` (default `0.0`) — mean per-station loss rate
  (theft/failure); stations lost mid-campaign record nothing thereafter. New
  operational output: `stations_lost`.

### `UAVCfg` / `UGVCfg` additions

- `turnaround_time_s: float` (UAV default 900, UGV default 1800) — ground
  servicing between coverage-pass sorties.
- `max_sorties: int` (default 60) — compute/interpretability cap on sorties per
  calendar window.

### New reference configs

- `configs/species/{balanced,ground_dominated,canopy_dominated}.yaml` — richer
  12-guild communities (four vertical strata) differing only in per-stratum
  occupancy; `configs/species/cryptic.yaml` — four guilds too quiet for a cheap
  mono recorder (premium-sensor-only detection).
- `configs/platforms/static_attrition.yaml` — static network with attrition on.
- `configs/platforms/ugv_array.yaml` — UGV with a premium 4-mic array payload.

### New output metric columns

`occupancy_map_rmse` (landscape-scale, breadth-rewarding occupancy prediction
error), `localization_error_m` (array-aware source-localization error),
`stations_lost`, `n_sorties`, `n_passes`, `sorties_per_pass`.

# Configuration

`forest_acoustics` runs are configured entirely through YAML files validated
against a pydantic v2 schema (`forest_acoustics.config.models.RunConfig`).
This document describes the current (Milestone 1) schema, its defaults, the
merge and validation rules, and the unit-suffix convention used throughout.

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

`map_type` and `traversability` are free-form strings at Milestone 1 (no
enum/model yet interprets them — that logic belongs to the `environment`
module, not yet implemented).

### `community` (`CommunityCfg`)

| Field | Type | Default | Constraint |
|---|---|---|---|
| `composition` | str | `balanced` | — |
| `species_config` | str \| null | `null` | optional path to a species/guild config (not yet consumed by any implemented module) |

### `acoustics` (`AcousticsCfg`)

| Field | Type | Default | Constraint |
|---|---|---|---|
| `propagation_model` | str | `band_attenuation` | — |
| `stochastic_sd_db` | float | `2` | `>= 0` |
| `ambient_noise_model` | str | `diel_habitat` | — |

Both model-name fields are free-form strings; no propagation or noise model
is implemented yet (see `docs/architecture.md`).

### `disturbance` (`DisturbanceCfg`)

| Field | Type | Default |
|---|---|---|
| `enabled` | bool | `true` |
| `behavioral_suppression` | bool | `true` |
| `masking` | bool | `true` |

These are plain toggles; no disturbance behavior is implemented yet, so
they currently have no effect on `run_simulation`.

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

`config` is an optional path to a platform-specific configuration file; no
implemented module consumes it yet. `enabled` is consulted by the engine
today (see below) — at least one of the three must be `true`.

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
used. At Milestone 1, `budget_type` is recorded verbatim into every output
row's `budget_type` provenance column but does not yet change how the
(stub) simulation runs.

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

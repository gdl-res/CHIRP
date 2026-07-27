# Architecture

This document describes the software architecture of `forest_acoustics` as
it exists today (through Milestone 2: static-station reference pipeline)
and the design target it is being built toward.

## Design target: the coupled generative process

The simulator is designed around a coupled generative process linking
forest environment, animal behavior, acoustics, and platform observation:

```text
forest environment
  -> animal occurrence
  -> call emission
  -> propagation
  -> platform observation
  -> ecological inference
```

Mobile-platform routes are intended to affect both observation opportunities
(where and when a platform can hear a call) and animal calling behavior
(via platform-induced disturbance). This feedback loop is a first-class
design requirement (see `CLAUDE.md`), not an incidental detail — it is what
distinguishes this simulator from a simple detection-radius model.

**As of Milestone 2, the chain is real end-to-end for the `static` platform
only.** A static-station survey now runs the full
`environment -> occupancy/sources/calls -> acoustic detection -> ecological
inference` pipeline. The mobile-platform legs of the chain (UAV/UGV motion,
routing, and platform-induced disturbance feeding back into the calling
process) are not implemented yet; the disturbance module remains an empty
package. See "Milestone 2 status" below for exactly what runs today.

## Package layout

The installable package is `forest_acoustics` (src-layout, under `src/`).
Its subpackages mirror the generative process and the supporting
infrastructure:

| Subpackage | Intended responsibility | State |
|---|---|---|
| `forest_acoustics.config` | Config schema (pydantic v2), YAML loading/merging, cross-field validation | **Implemented**, extended in M2 with species/sensor/static-station schemas |
| `forest_acoustics.simulation` | Seed management, run state, the run engine, the M2 survey orchestrator | **Implemented** (M1 stub engine + M2 real static-survey path) |
| `forest_acoustics.io` | Output-tree layout, parquet result writers (incl. `observations.parquet`), manifest/software-environment provenance | **Implemented** |
| `forest_acoustics.cli` | `forest-acoustics` command-line entry point | **Implemented (3 commands)** |
| `forest_acoustics.environment` | Terrain, canopy, habitat, ambient noise | **Implemented** (flat terrain only; traversability is Milestone 4) |
| `forest_acoustics.ecology` | Occupancy, vertical distribution, calling; one caller per occupied site | **Implemented** (abundance beyond "one caller" and movement are later extensions) |
| `forest_acoustics.acoustics` | Source-sensor distance, propagation/attenuation, masking, detection | **Implemented** (minimum-viable model; directivity is a later extension) |
| `forest_acoustics.disturbance` | Behavioral suppression, recovery, displacement | Empty package (docstring only) — Milestone 6 |
| `forest_acoustics.sensors` | Microphone response, platform self-noise table, classifiers | **Implemented** for the static pipeline; UAV/UGV self-noise entries are provisional placeholders |
| `forest_acoustics.platforms` | Static/UAV/UGV models, energy, payload | **Implemented for `static`**; UAV (M3) and UGV (M4) not yet implemented |
| `forest_acoustics.routing` | Routing graph, site-selection/scheduling policies | Empty package (docstring only) — static placement lives in `platforms.static` instead |
| `forest_acoustics.metrics` | Ecological, operational, efficiency, disturbance, Pareto metrics | **Implemented**: ecological + operational; efficiency/disturbance/Pareto are later milestones |
| `forest_acoustics.experiments` | Scenario matrices, replication, aggregation | Empty package (docstring only) — Milestone 5 |
| `forest_acoustics.inference` | Detection-history summaries, single-season occupancy MLE, richness | **Implemented**; community-level inference is a later extension |
| `forest_acoustics.visualization` | Maps, trajectories, diagnostics, phase diagrams | Empty package (docstring only) |

Each "empty" package currently contains only an `__init__.py` with a
one-line docstring describing its future scope.

## Milestone 1 status (unchanged, still present)

The Milestone-1 skeleton — configuration, seed management, provenance/result
I/O, the CLI, and `RunState` — is unchanged by Milestone 2 and remains fully
described by the "What is real today" content below. The Milestone-1 *stub*
simulation path (placeholder landscape grid, `stub_*` metrics) still exists
and still runs, but only as a fallback: see "Engine dispatch" below for when
it is used instead of the real static survey.

- **Configuration** (`forest_acoustics.config`): a pydantic v2 schema
  (`RunConfig` and its nested section models), YAML loading with
  defaults-then-user deep-merge (`load_config`), and cross-field validation
  (`validate_config` / `ConfigError`). See `docs/configuration.md`.
- **Seed management** (`forest_acoustics.simulation.seeds.SeedManager`): a
  master seed deterministically derives 8 named, independent RNG streams and
  per-replication child managers, built on `numpy.random.SeedSequence`. See
  `docs/reproducibility.md`.
- **Provenance and result I/O** (`forest_acoustics.io`): standard output-tree
  creation, deterministic parquet writers for the result tables (now
  including `observations.parquet`, see below), a `manifest.json` writer,
  and a `software_environment.txt` writer.
- **CLI** (`forest_acoustics.cli`): `validate-config`, `run`, and `verify`
  subcommands, plus `--version`. See the root `README.md` for usage.
- **Minimal run state** (`forest_acoustics.simulation.state.RunState`): a
  plain dataclass carrying `run_id`, `output_dir`, the resolved `config`,
  `scenario_id`, and `enabled_platforms`.

## Milestone 2 status: the static-station reference pipeline

### Engine dispatch

`forest_acoustics.simulation.engine.run_simulation` now dispatches between
two paths, decided by `_uses_static_survey(cfg)`:

- **Real static survey**, when the static platform is enabled *and*
  `community.species_config` *and* `platforms.static.config` are both set
  to valid YAML paths. This is the Milestone-2 path, exercised by
  `configs/experiments/m2_static.yaml`.
- **Milestone-1 stub path**, otherwise (e.g. `configs/experiments/smoke.yaml`,
  which enables all three platforms but sets neither config path). This
  preserves Milestone-1 behavior unchanged for configs that predate the
  species/static-station schemas.

Both paths write the same provenance artifacts and the four standard result
tables; only the static-survey path additionally writes `observations.parquet`
and populates real (non-stub) metric columns.

### The static-survey data flow

For one Monte Carlo replication, `forest_acoustics.simulation.survey.run_static_survey`
threads a per-replication `SeedManager` through the following modules, in
this fixed order (see `docs/reproducibility.md` for the exact stream usage):

1. **Environment** (`forest_acoustics.environment.build_environment`) —
   builds a `Grid`, flat ground elevation, a spatially correlated canopy
   height field, a spatially correlated canopy-cover field (the primary
   habitat covariate), a derived discrete `habitat_class`, and an
   `AmbientNoiseModel`. Exposes vectorized `*_at(x, y)` query methods used by
   every downstream stage.
2. **Static-station placement** (`forest_acoustics.platforms.static.StaticNetwork.build`)
   — places `n_stations` sites (random / grid / habitat-stratified /
   maximin), builds a `RecordingSchedule` (continuous or scheduled
   occasions), and reads each site's habitat covariate and sensor height
   (`ground_elevation_m_at + mounting_height_m`).
3. **Occupancy and source placement** (`forest_acoustics.ecology.assign_occupancy`,
   `place_sources`) — draws a Bernoulli occupancy state per (guild, site)
   from a habitat-dependent logistic model, then places exactly one caller
   per occupied (guild, site) pair within a fixed home-range radius (30 m)
   of the site, with a vertical position drawn from a canopy-truncated
   normal distribution (`sample_source_height`).
4. **Calling process** (`forest_acoustics.ecology.generate_calls`) — an
   inhomogeneous Poisson process per source, with a diel (uniform or
   circular-Gaussian) rate shape, producing a `CallSet` with per-call source
   level, center frequency, bandwidth, and duration drawn from the guild's
   configured distributions.
5. **Acoustic detection** (`forest_acoustics.acoustics.observe_calls`, called
   once per (occasion, site) with eligible calls) — computes 3-D distance,
   received level (spreading + atmospheric + vegetation loss + stochastic
   variation), ambient noise combined (by power, not by dB arithmetic) with
   sensor self-noise, SNR, a logistic detection probability, and a sampled
   Bernoulli detection outcome. Calls outside the sensor passband are forced
   to zero detection probability.
6. **Aggregation** — per-(occasion, site) detections are folded into a
   `DetectionHistory` (`species x site x occasion` array plus covariates).
7. **Ecological inference and metrics** — `forest_acoustics.inference.estimate_occupancy_all`
   fits a single-season MacKenzie occupancy model (constant detection
   probability, habitat-dependent occupancy logit) per guild via a
   hand-rolled Nelder–Mead MLE; `forest_acoustics.metrics.compute_ecological_metrics`
   compares the fitted/true occupancy and habitat coefficients and computes
   richness, rare-species-detection, false-absence, and vertical-guild
   metrics. `forest_acoustics.metrics.operational` supplies coverage/effort
   metrics from the same run.

`build_observation_rows` flattens the resulting `DetectionHistory` into
occasion-level rows (one per `species x site x occasion` triple, not one per
raw call) written to `observations.parquet` — see `docs/reproducibility.md`.

### Assumptions and simplifications recorded in code

These are explicit, documented MVP choices (per CLAUDE.md's "Transparent
assumptions" requirement), not hidden corrections:

- **Flat terrain / shared vertical datum**: `build_environment` always uses
  `flat_terrain` (ground elevation ≡ 0), so a station's `z_m`
  (`ground_elevation_m_at + mounting_height_m`) and a source's `z_m` (height
  above local ground) share the same absolute vertical datum without a
  separate elevation correction. `correlated_terrain` exists in
  `forest_acoustics.environment.terrain` for later robustness experiments
  but is not wired into `build_environment` by default.
- **One caller per occupied site**: abundance beyond "occupied or not" is
  not modeled; `place_sources` documents this as a placeholder for a later
  Poisson/negative-binomial abundance extension.
- **Site-bound call attribution**: a call is only ever "offered" to the one
  station whose home range its source belongs to, not to every station
  within acoustic range — a documented simplification given the small
  (30 m) home-range radius relative to typical station spacing.
- **Path-midpoint canopy cover**: vegetation attenuation uses the canopy
  cover sampled at the source-sensor path midpoint rather than a full
  path integral.
- **Deterministic ambient noise inside `observe_calls`**: the mean (diel)
  ambient level is used, not a per-call stochastic draw; propagation-level
  stochastic variation is still applied separately.
- **UAV/UGV self-noise placeholders**: `sensors.platform_noise.PLATFORM_NOISE_DB`
  reserves keys for `uav_hover`, `uav_transit`, `uav_landed`, `ugv_transit`,
  `ugv_stationary`, but only the `static` mode (`-inf`, i.e. zero recurrent
  self-noise) is currently exercised by any pipeline; the other values are
  provisional placeholders pending Milestones 3–4.

### Implementation note: the `simulation` <-> `acoustics` import cycle

`forest_acoustics.acoustics` imports `forest_acoustics.simulation.records`
(for `CallSet`/`DetectionResult`), and the real Milestone-2 engine/survey
code imports `forest_acoustics.acoustics`. Importing `engine`/`survey`
eagerly from `forest_acoustics.simulation.__init__` would therefore create a
circular import whenever `acoustics` happens to be the first module a
process imports. `forest_acoustics/simulation/__init__.py` resolves this by
importing the lightweight `records`/`seeds`/`state` submodules eagerly and
exposing `engine`/`survey` symbols (`make_run_id`, `run_simulation`,
`SurveyResult`, `build_observation_rows`, `run_static_survey`) lazily via a
module-level `__getattr__` (PEP 562). Code that does
`from forest_acoustics.simulation import run_simulation` is unaffected; this
is purely an internal import-ordering fix, not a public API change.

### What is still not implemented

- Any UAV or UGV model (motion, endurance, energy, payload, routing).
- Traversability graphs and routing/scheduling policies
  (`forest_acoustics.routing` is still an empty package; static-station
  placement is not "routing" in the CLAUDE.md sense).
- The behavioral-disturbance module (`forest_acoustics.disturbance`):
  suppression, recovery, repeated-exposure, and displacement are not
  implemented. `StaticStationCfg.deploy_disturbance_db` and
  `StaticNetwork.deploy_disturbance_db` carry a disturbance *amplitude*
  only; nothing yet consumes it to change calling behavior.
  `DisturbanceCfg`'s toggles remain inert.
- The discrete-event simulation engine described in `CLAUDE.md` (event
  classes such as departure, disturbance-radius entry, arrival, recording,
  classification, etc.). `run_static_survey` is a single coupled function
  call per replication, not an event loop.
- Checkpointing/resumability, experiment scenario matrices spanning multiple
  configurations, community-level inference beyond richness/occupancy, and
  Pareto/sensitivity analysis.
- Non-flat terrain, imported DEM/canopy rasters, and barriers/edge
  structure.

Any documentation elsewhere in this repository describing the above as
already implemented refers to the target design, not current behavior.

## Roadmap (subsequent milestones)

The following is the milestone order from `CLAUDE.md`; Milestones 3 and
onward are not built yet:

- **Milestone 3** — UAV model: waypoint motion, endurance, energy, payload,
  hover/landed recording, self-noise, disturbance.
- **Milestone 4** — UGV model: traversability graph, route execution,
  payload, long endurance, settling/recording, disturbance, inaccessible-
  target handling.
- **Milestone 5** — common experiment runner: scenario matrix, replications,
  checkpoints, aggregation, standard output schema at experiment-batch
  scale.
- **Milestone 6** — disturbance study: suppression, recovery, repeated
  exposure, approach disturbance, effective recording-time calculations.
- **Milestone 7** — ablations and sensitivity: causal platform ablations,
  global sensitivity analysis, phase-diagram generation, Pareto analysis.
- **Milestone 8** — robustness and release: structural alternatives,
  documentation, example configs, reproducibility scripts, performance
  profile, tagged release (human-owned, only when explicitly requested by
  the project owner).

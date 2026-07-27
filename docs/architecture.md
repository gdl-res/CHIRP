# Architecture

This document describes the software architecture of `forest_acoustics` as
it exists today (through Milestone 3: UAV mission, routing, and behavioral
disturbance) and the design target it is being built toward.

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

**As of Milestone 3, the chain is real end-to-end for both the `static` and
`uav` platforms.** A static-station survey runs the full
`environment -> occupancy/sources/calls -> acoustic detection -> ecological
inference` pipeline (Milestone 2). A UAV survey runs the same chain plus the
mobile-platform legs: waypoint routing, energy-feasible mission planning,
and platform-induced behavioral disturbance feeding back into the calling
process before detection (Milestone 3). The UGV model, combined
multi-platform runs (static + UAV + UGV in one scenario), and the
systematic disturbance *study* (sweeps, habituation, displacement) are not
implemented yet. See "Milestone 2 status" and "Milestone 3 status" below
for exactly what runs today.

## Package layout

The installable package is `forest_acoustics` (src-layout, under `src/`).
Its subpackages mirror the generative process and the supporting
infrastructure:

| Subpackage | Intended responsibility | State |
|---|---|---|
| `forest_acoustics.config` | Config schema (pydantic v2), YAML loading/merging, cross-field validation | **Implemented**, extended in M2 with species/sensor/static-station schemas |
| `forest_acoustics.simulation` | Seed management, run state, the run engine, the M2/M3 survey orchestrators | **Implemented** (M1 stub engine + M2 static-survey path + M3 UAV-survey path) |
| `forest_acoustics.io` | Output-tree layout, parquet result writers (incl. `observations.parquet`), manifest/software-environment provenance | **Implemented** |
| `forest_acoustics.cli` | `forest-acoustics` command-line entry point | **Implemented (3 commands)** |
| `forest_acoustics.environment` | Terrain, canopy, habitat, ambient noise | **Implemented** (flat terrain only; traversability is Milestone 4) |
| `forest_acoustics.ecology` | Occupancy, vertical distribution, calling; one caller per occupied site | **Implemented** (abundance beyond "one caller" and movement are later extensions) |
| `forest_acoustics.acoustics` | Source-sensor distance, propagation/attenuation, masking, detection | **Implemented** (minimum-viable model; directivity is a later extension). `observe_calls` now accepts an optional `platform_noise_db`, power-combined into the noise floor, for mode-dependent UAV self-noise |
| `forest_acoustics.disturbance` | Behavioral suppression, recovery, displacement | **Implemented (M3 mechanism)**: spatial exposure kernel (`exposure.py`), elapsed-time recovery shape (`recovery.py`), and call-set thinning (`suppression.py`). Displacement and the systematic disturbance *study* (sweeps, habituation, repeated-exposure analysis) remain Milestone 6 |
| `forest_acoustics.sensors` | Microphone response, platform self-noise table, classifiers | **Implemented** for the static pipeline; the UAV path instead reads its self-noise directly from `UAVCfg`/`platforms.uav.self_noise_db` (see below), so `sensors.platform_noise.PLATFORM_NOISE_DB`'s UAV/UGV entries remain provisional placeholders, unused by the real UAV pipeline |
| `forest_acoustics.platforms` | Static/UAV/UGV models, energy, payload | **Implemented for `static` and `uav`**: `platforms.uav` (3-D waypoint kinematics, `plan_mission`), `platforms.payload` (payload-dependent flight power/endurance), `platforms.energy` (mode power, transit energy). UGV (M4) not yet implemented |
| `forest_acoustics.routing` | Routing graph, site-selection/scheduling policies | **Implemented**: `RoutePolicy` protocol plus `RandomRoutePolicy`, `CoveragePolicy` (greedy nearest-neighbor, aliased `NearestPolicy`), `StratifiedPolicy`, `make_policy(name)`, `euclidean_distance_matrix`, `route_length_m`. Straight-line Euclidean distance only — the traversability-graph (non-Euclidean travel cost) extension is Milestone 4 (UGV). Static-station placement still lives in `platforms.static`, not here |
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

As of Milestone 2, `forest_acoustics.simulation.engine.run_simulation`
dispatched between two paths, decided by `_uses_static_survey(cfg)`: the
real static survey (when the static platform is enabled and both
`community.species_config` and `platforms.static.config` are set), else the
Milestone-1 stub path. Milestone 3 adds a third path in between; see
"Engine dispatch (updated)" under "Milestone 3 status" below for the current
three-way dispatch order (static takes precedence, unchanged from M2).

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
- **UAV/UGV self-noise table vs. real UAV path**: `sensors.platform_noise.PLATFORM_NOISE_DB`
  still reserves keys for `uav_hover`, `uav_transit`, `uav_landed`,
  `ugv_transit`, `ugv_stationary`, but the real Milestone-3 UAV pipeline does
  not read from that table — it reads mode-dependent self-noise directly
  from `UAVCfg` via `platforms.uav.self_noise_db(cfg, mode)` (see "Milestone
  3 status" below). `PLATFORM_NOISE_DB`'s `ugv_*` entries remain provisional
  placeholders pending Milestone 4.

## Milestone 3 status: UAV mission, routing, and disturbance

### Engine dispatch (updated)

`forest_acoustics.simulation.engine.run_simulation` now dispatches between
three paths, decided by `_uses_static_survey(cfg)` then
`_uses_uav_survey(cfg)`, in that precedence order:

1. **Real static survey** (Milestone 2), when the static platform is enabled
   and `community.species_config` / `platforms.static.config` are both set.
2. **Real UAV survey** (Milestone 3, `_uses_uav_survey`), when the static
   path does not apply, the UAV platform is enabled, and
   `community.species_config` / `platforms.uav.config` are both set —
   exercised by `configs/experiments/m3_uav.yaml`.
3. **Milestone-1 stub path**, otherwise (e.g. `configs/experiments/smoke.yaml`).

Static takes precedence over UAV: a config with both platforms fully wired
still resolves unambiguously to the static path. Combined multi-platform
dispatch — running static, UAV, and (later) UGV pipelines together and
merging their outputs into one set of result tables — is not implemented;
it is Milestone 5+ scope. All three paths write the same provenance
artifacts and the four standard result tables; the static and UAV paths
additionally write `observations.parquet` and populate real (non-stub)
metric columns.

### The UAV-survey data flow

For one Monte Carlo replication,
`forest_acoustics.simulation.uav_survey.run_uav_survey` threads a
per-replication `SeedManager` through the following modules (see
`docs/reproducibility.md` for the exact stream usage):

1. **Environment** — same `build_environment` call as the static path.
2. **Candidate-waypoint grid** — since no `StaticStationCfg`-style siting
   helper exists for the UAV, `_build_candidate_waypoint_grid` builds a
   near-square lattice of `cfg_uav.n_waypoints` interior points spanning the
   environment's extent (mirroring the static grid-placement construction).
   Every candidate site's habitat covariate is `env.canopy_cover_at(x, y)`.
3. **Occupancy and source placement** — `assign_occupancy` / `place_sources`,
   realized over the *full* candidate grid (every candidate site, not only
   ones the UAV happens to visit), matching CLAUDE.md's requirement that
   latent ecological truth not depend on where a platform looks.
4. **Calling process** — `generate_calls`, same inhomogeneous-Poisson model
   as the static path, over the full simulation duration.
5. **Routing** (`forest_acoustics.routing.make_policy(cfg_uav.route_policy)`)
   — orders the candidate waypoints into a `Route` (default policy:
   `"coverage"`, greedy nearest-neighbor from the launch/base point).
6. **Mission planning** (`forest_acoustics.platforms.plan_mission`) —
   walks the ordered route, truncating it at the first waypoint that would
   leave insufficient energy to fly straight back to base within the
   configured reserve (`reserve_fraction * battery_wh`); always performs one
   real return-to-base leg. `"landed"`-mode waypoints whose local canopy
   cover exceeds `landing_canopy_cover_max` are skipped (not visited, no
   energy/time spent).
7. **Arrival-time reconstruction** — since `plan_mission` returns only
   mission-level totals, `_reconstruct_arrival_times_s` replays the same
   per-leg transit/landing/dwell timing to recover each visited waypoint's
   real recording-start time, seeded from `UAVCfg.launch_time_s` (time of
   day, seconds since midnight; default `21600.0` = 06:00 dawn). Because the
   UAV flies one short pass, the whole mission samples a narrow diel
   calling-activity window anchored at this launch offset, not the full
   diel cycle a continuously recording static station would sample.
8. **Behavioral disturbance** (`forest_acoustics.disturbance.apply_suppression`)
   — for each visited waypoint, calls whose emission time falls inside that
   waypoint's `[arrival_time_s, arrival_time_s + dwell_s)` recording window
   are thinned by the platform's own arrival position/time before being
   passed to detection. Disabled or zero-amplitude configurations are a
   no-op (identity), consuming no random draws.
9. **Acoustic detection** (`forest_acoustics.acoustics.observe_calls`) —
   identical pipeline to the static path, but now passed
   `platform_noise_db=self_noise_db(cfg_uav, wp.mode)`: the UAV's
   mode-dependent self-noise (`transit` >= `hover` >= `landed`, by
   configuration) is power-combined into the noise floor alongside ambient
   noise and sensor self-noise.
10. **Aggregation and metrics** — one `DetectionHistory` occasion per
    visited site (see "K=1 occupancy caveat" below), fed through the same
    `estimate_occupancy_all` / `compute_ecological_metrics` machinery as the
    static path, plus UAV-specific operational metrics
    (`distance_m`, `flight_time_s`, `energy_wh`, `waypoints_visited`,
    `waypoints_planned`, `returned_to_base`, ...) from the mission log.

### K=1 occupancy caveat

Unlike the static network's typically-many-occasion history, each visited
UAV waypoint is recorded exactly once per replication (`K = 1` sampling
occasion, one itinerant "pass" per site). The constant-detection-probability
MacKenzie MLE used by `estimate_occupancy_all` is at its most weakly
identified with only one occasion per site: the fit still runs and returns a
value, but its sampling variance is high. This is a deliberate, documented
Milestone-3 scope choice — not a hidden limitation — and is expected to
produce noisier occupancy estimates (and lower recovered richness) than the
static path under comparable conditions.

### Demonstrated M3 outcome (`configs/experiments/m3_uav.yaml`)

Running the bundled 12-waypoint / 200 Wh-battery / 0.2-reserve UAV scenario
(replication 0, master seed `20260727`) visits only 5 of the 12 candidate
waypoints before the energy-feasibility check truncates the route and the
mission returns to base (`waypoints_visited=5`, `waypoints_planned=12`,
`returned_to_base=True`, `reserve_violated=False`) — an endurance-limited
mission, the expected consequence of `dwell_s=600` (10 min hover per site)
against a 200 Wh battery. This is the short-endurance-undersampling outcome
Milestone 3 is meant to demonstrate: a fast platform that samples fewer
sites, fewer occasions, and a narrower diel window than a persistent static
network over the same area.

### What is still not implemented (updated)

- Any UGV model (traversability-graph routing, endurance, payload, dwell,
  energy) — Milestone 4.
- Combined multi-platform dispatch: running static + UAV (+ future UGV)
  pipelines together in one scenario and merging their outputs into one set
  of result tables — Milestone 5+.
- Non-Euclidean (traversability-graph) travel cost in `forest_acoustics.routing`
  — the current policies only order candidates by straight-line distance;
  graph-based cost is Milestone 4 (UGV) scope.
- The systematic behavioral-disturbance *study*: parameter sweeps,
  habituation, persistent displacement, and effective-recording-time
  calculations across repeated exposures — Milestone 6. The M3 mechanism
  (spatial exposure kernel, exponential recovery, call-set thinning) is
  implemented and verified; the sweep/study layer that consumes it is not.
- The discrete-event simulation engine described in `CLAUDE.md` (event
  classes such as departure, disturbance-radius entry, arrival, recording,
  classification, etc.). `run_static_survey` and `run_uav_survey` are each a
  single coupled function call per replication, not an event loop.
- Checkpointing/resumability, experiment scenario matrices spanning multiple
  configurations, community-level inference beyond richness/occupancy, and
  Pareto/sensitivity analysis.
- Non-flat terrain, imported DEM/canopy rasters, and barriers/edge
  structure.

Any documentation elsewhere in this repository describing the above as
already implemented refers to the target design, not current behavior.

### Implementation note: the `simulation` <-> `acoustics` import cycle

`forest_acoustics.acoustics` imports `forest_acoustics.simulation.records`
(for `CallSet`/`DetectionResult`), and the real M2/M3 engine/survey code
(`survey.run_static_survey`, `uav_survey.run_uav_survey`) imports
`forest_acoustics.acoustics`. Importing `engine`/`survey`/`uav_survey`
eagerly from `forest_acoustics.simulation.__init__` would therefore create a
circular import whenever `acoustics` happens to be the first module a
process imports. `forest_acoustics/simulation/__init__.py` resolves this by
importing the lightweight `records`/`seeds`/`state` submodules eagerly and
exposing `engine`/`survey`/`uav_survey` symbols (`make_run_id`,
`run_simulation`, `SurveyResult`, `build_observation_rows`,
`run_static_survey`) lazily via a module-level `__getattr__` (PEP 562). Code
that does `from forest_acoustics.simulation import run_simulation` is
unaffected; this is purely an internal import-ordering fix, not a public API
change.

## Roadmap (subsequent milestones)

Milestone 3 is complete (see "Milestone 3 status" above). The following is
the milestone order from `CLAUDE.md` for what remains:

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

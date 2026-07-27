# Architecture

This document describes the software architecture of `forest_acoustics` as
it exists today (through Milestone 5: the common experiment-batch runner —
scenario matrices, checkpointed/resumable execution, and aggregation) and
the design target it is being built toward.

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

**As of Milestone 4, the chain is real end-to-end for all three of the
`static`, `uav`, and `ugv` platforms.** A static-station survey runs the
full `environment -> occupancy/sources/calls -> acoustic detection ->
ecological inference` pipeline (Milestone 2). A UAV survey runs the same
chain plus the mobile-platform legs: waypoint routing, energy-feasible
mission planning, and platform-induced behavioral disturbance feeding back
into the calling process before detection (Milestone 3). A UGV survey runs
the same chain again, but constrained to a traversability graph: routing is
graph-cost-ordered rather than straight-line, some candidate sites can be
reported inaccessible, and the long per-site dwell gives disturbed calling a
window to recover before the recording window opens (Milestone 4).

**Milestone 5 adds the experiment-batch layer on top of this**: a single
scenario matrix (a base config crossed with named factors/levels) is expanded
into many independent per-cell `RunConfig`s, each executed through the exact
same single-run pipeline described above, with per-cell failure capture,
checkpointing, resumability, and cross-cell aggregation into a
platform-comparison table. This is orchestration around the existing
single-run pipeline, not a new scientific model — see "Milestone 5 status"
below. Combined multi-platform runs (static + UAV + UGV dispatched together
*within one run*, merging their outputs into one set of result tables) and
sensitivity/Pareto analysis are still not implemented. See "Milestone 2
status", "Milestone 3 status", "Milestone 4 status", and "Milestone 5
status" below for exactly what runs today.

## Package layout

The installable package is `forest_acoustics` (src-layout, under `src/`).
Its subpackages mirror the generative process and the supporting
infrastructure:

| Subpackage | Intended responsibility | State |
|---|---|---|
| `forest_acoustics.config` | Config schema (pydantic v2), YAML loading/merging, cross-field validation | **Implemented**, extended in M2 with species/sensor/static-station schemas |
| `forest_acoustics.simulation` | Seed management, run state, the run engine, the M2/M3/M4 survey orchestrators, M5 checkpointing | **Implemented** (M1 stub engine + M2 static-survey path + M3 UAV-survey path + M4 UGV-survey path; M5 adds `simulation.checkpoint`: `read_completed`/`mark_completed`/`write_checkpoint`/`is_completed` over an atomically-written `checkpoint.json`) |
| `forest_acoustics.io` | Output-tree layout, parquet result writers (incl. `observations.parquet`, `failures.parquet`, `scenario_table.parquet`), manifest/software-environment provenance | **Implemented** |
| `forest_acoustics.cli` | `forest-acoustics` command-line entry point | **Implemented (6 commands)**: `validate-config`, `run`, `verify` (M1), plus M5's `run-experiment`, `resume`, `aggregate` |
| `forest_acoustics.environment` | Terrain, canopy, habitat, ambient noise, traversability | **Implemented** (flat terrain only for ground elevation). Milestone 4 adds `environment.traversability`: `traversability_field`/`passable_mask` (per-cell sigmoid passability score) and `TraversabilityGraph`/`build_traversability_graph` (weighted 8-connected grid graph over passable cells, Dijkstra shortest paths, reachability, connected components) |
| `forest_acoustics.ecology` | Occupancy, vertical distribution, calling; one caller per occupied site | **Implemented** (abundance beyond "one caller" and movement are later extensions) |
| `forest_acoustics.acoustics` | Source-sensor distance, propagation/attenuation, masking, detection | **Implemented** (minimum-viable model; directivity is a later extension). `observe_calls` accepts an optional `platform_noise_db` (mode-dependent UAV/UGV self-noise, power-combined into the noise floor) and an optional `sensor_gain_db` (a continuous SNR bonus, default `0.0`, added M4 for the UGV payload-to-sensor-quality effect) |
| `forest_acoustics.disturbance` | Behavioral suppression, recovery, displacement | **Implemented (M3 mechanism, reused unchanged by the M4 UGV path)**: spatial exposure kernel (`exposure.py`), elapsed-time recovery shape (`recovery.py`), and call-set thinning (`suppression.py`). Displacement and the systematic disturbance *study* (sweeps, habituation, repeated-exposure analysis) remain Milestone 6 |
| `forest_acoustics.sensors` | Microphone response, platform self-noise table, classifiers | **Implemented** for the static pipeline; the UAV and UGV paths instead read self-noise directly from `UAVCfg`/`UGVCfg` (`platforms.uav.self_noise_db` / `platforms.ugv.self_noise_db`, see below), so `sensors.platform_noise.PLATFORM_NOISE_DB`'s UAV/UGV entries remain provisional placeholders, unused by either real pipeline |
| `forest_acoustics.platforms` | Static/UAV/UGV models, energy, payload | **Implemented for `static`, `uav`, and `ugv`**: `platforms.uav` (3-D waypoint kinematics, `plan_mission`); `platforms.ugv` (graph-constrained mission planning, `plan_mission` aliased as `plan_ugv_mission`, `self_noise_db` aliased as `ugv_self_noise_db`, `recording_position` aliased as `ugv_recording_position`); `platforms.payload` (UAV payload-dependent flight power/endurance, plus UGV `ugv_effective_speed_ms`/`ugv_sensor_quality_db`); `platforms.energy` (mode power, transit energy, plus UGV `ugv_drive_power_w`) |
| `forest_acoustics.routing` | Routing graph, site-selection/scheduling policies | **Implemented, UAV-only**: `RoutePolicy` protocol plus `RandomRoutePolicy`, `CoveragePolicy` (greedy nearest-neighbor, aliased `NearestPolicy`), `StratifiedPolicy`, `make_policy(name)`, `euclidean_distance_matrix`, `route_length_m` — straight-line Euclidean distance only, consumed by the UAV-survey path. The UGV path does **not** use this package: `platforms.ugv.plan_mission` performs its own deterministic greedy nearest-neighbor tour directly over `TraversabilityGraph` cost (see "Milestone 4 status" below); `UGVCfg.route_policy` is carried through to output provenance but not yet consumed to choose an ordering. Static-station placement still lives in `platforms.static`, not here |
| `forest_acoustics.metrics` | Ecological, operational, efficiency, disturbance, Pareto metrics | **Implemented**: ecological + operational; efficiency/disturbance/Pareto are later milestones |
| `forest_acoustics.experiments` | Scenario matrices, replication, aggregation | **Implemented (Milestone 5)**: `experiments.manifests` (`load_experiment_manifest`, thin wrapper over `ExperimentManifest.from_yaml`); `experiments.matrix` (`generate_scenarios`, `ScenarioCell`, `scenario_factor_columns`); `experiments.runner` (`run_experiment`, `experiment_platform`); `experiments.aggregation` (`collect_replication_metrics`, `aggregate_metrics`, `platform_comparison`, `aggregate_experiment`, `ECOLOGICAL_METRICS`) |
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
- **UAV/UGV self-noise table vs. the real UAV/UGV paths**: `sensors.platform_noise.PLATFORM_NOISE_DB`
  still reserves keys for `uav_hover`, `uav_transit`, `uav_landed`,
  `ugv_transit`, `ugv_stationary`, but neither the real Milestone-3 UAV
  pipeline nor the real Milestone-4 UGV pipeline reads from that table — each
  reads mode-dependent self-noise directly from its own config
  (`platforms.uav.self_noise_db(cfg, mode)`, `platforms.ugv.self_noise_db(cfg,
  mode)`; see "Milestone 3 status" and "Milestone 4 status" below).
  `PLATFORM_NOISE_DB` remains an unused, provisional placeholder table.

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
dispatch — running static, UAV, and (later) UGV pipelines together *within
one run* and merging their outputs into one set of result tables — is still
not implemented (see "Milestone 5 status" below for how the experiment
matrix instead runs one platform per scenario cell). All three paths write
the same provenance artifacts and the four standard result tables; the
static and UAV paths additionally write `observations.parquet` and populate
real (non-stub) metric columns.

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

### What was still not implemented as of Milestone 3

- Any UGV model (traversability-graph routing, endurance, payload, dwell,
  energy). **Implemented in Milestone 4** — see "Milestone 4 status" below.
- Non-Euclidean (traversability-graph) travel cost. **Implemented in
  Milestone 4**, but only for UGV routing (`platforms.ugv.plan_mission`
  routes directly over `TraversabilityGraph` cost); `forest_acoustics.routing`
  itself (the UAV's policy package) still only orders candidates by
  straight-line Euclidean distance.

## Milestone 4 status: UGV traversability, graph-constrained routing, and mission planning

### Engine dispatch (updated again)

`forest_acoustics.simulation.engine.run_simulation` now dispatches between
four paths, decided by `_uses_static_survey(cfg)`, then
`_uses_uav_survey(cfg)`, then `_uses_ugv_survey(cfg)`, in that precedence
order:

1. **Real static survey** (Milestone 2), when the static platform is enabled
   and `community.species_config` / `platforms.static.config` are both set.
2. **Real UAV survey** (Milestone 3), when the static path does not apply,
   the UAV platform is enabled, and `community.species_config` /
   `platforms.uav.config` are both set.
3. **Real UGV survey** (Milestone 4, `_uses_ugv_survey`), when neither the
   static nor the UAV path applies, the UGV platform is enabled, and
   `community.species_config` / `platforms.ugv.config` are both set —
   exercised by `configs/experiments/m4_ugv.yaml`.
4. **Milestone-1 stub path**, otherwise (e.g. `configs/experiments/smoke.yaml`).

Static takes precedence over UAV, which takes precedence over UGV: a config
with several platforms fully wired still resolves unambiguously to the
highest-precedence path. **Combined multi-platform dispatch — running
static, UAV, and UGV pipelines together *within one run* and merging their
outputs into one set of result tables — is still not implemented** (see
"Milestone 5 status" below for how the experiment matrix instead runs one
platform per scenario cell, and defers sensitivity/Pareto analysis to a
later milestone). All four paths write the same provenance artifacts and the
four standard result tables; the static, UAV, and UGV paths additionally
write `observations.parquet` and populate real (non-stub) metric columns.

### The UGV-survey data flow

For one Monte Carlo replication,
`forest_acoustics.simulation.ugv_survey.run_ugv_survey` threads a
per-replication `SeedManager` through the following modules (see
`docs/reproducibility.md` for the exact stream usage):

1. **Environment** — same `build_environment` call as the static/UAV paths.
2. **Traversability graph** (`forest_acoustics.environment.build_traversability_graph`)
   — computes the per-cell traversability score `tau` (a sigmoid of
   slope/roughness/vegetation-cover/obstacle penalty terms, `EnvironmentCfg.
   traversability_params`, falling back to `TraversabilityCfg`'s documented
   defaults when unset), thresholds it into a passable mask, draws a
   synthetic obstacle mask, and builds a weighted 8-connected grid graph over
   the passable cells only (edge cost combining distance, slope, roughness,
   and obstacle proximity). Impassable cells are never graph nodes.
3. **Candidate-waypoint grid** — a near-square lattice of `cfg_ugv.n_waypoints`
   interior points spanning the environment's extent (the same construction
   as the UAV path's own candidate grid, reimplemented locally). Every
   candidate site's habitat covariate is `env.canopy_cover_at(x, y)`.
4. **Occupancy and source placement** — `assign_occupancy` / `place_sources`,
   realized over the *full* candidate grid (every candidate site, not only
   ones the UGV happens to visit), matching CLAUDE.md's requirement that
   latent ecological truth not depend on where a platform looks.
5. **Calling process** — `generate_calls`, same inhomogeneous-Poisson model
   as the static/UAV paths, over the full simulation duration.
6. **Graph-constrained mission planning** (`forest_acoustics.platforms.plan_ugv_mission`,
   aliased from `platforms.ugv.plan_mission`) — snaps the base position and
   every candidate site to the nearest passable graph node; a site with no
   nearby passable node, or with one but no graph path from the base
   (`TraversabilityGraph.is_reachable`), is reported **inaccessible**
   (`waypoints_inaccessible`, `inaccessible_site_ids`) and never attempted.
   Reachable sites are ordered by a deterministic greedy nearest-neighbor
   tour over *graph* cost (not straight-line distance — see "Routing" in the
   module map above), then walked at the payload-reduced effective speed
   (`ugv_effective_speed_ms`, eq. 98); a site is visited only if enough
   energy remains, after its transit + settling + recording cost, to also
   drive straight back to base within the configured reserve
   (`reserve_fraction * battery_wh`). The mission always performs one real
   return-to-base leg, so `returned_to_base` is always `True` by
   construction.
7. **Settling and disturbance recovery** — each visited site has three
   sequential stages after transit completes: arrival, settling
   (`cfg_ugv.settling_time_s`, mechanical/vibration settle-down), then
   recording (`cfg_ugv.dwell_s`). Behavioral disturbance
   (`forest_acoustics.disturbance.apply_suppression`) is evaluated at the
   arrival time, but the recording window offered to calls only opens after
   settling completes — i.e. `[t_arrival + settling_time_s, t_arrival +
   settling_time_s + dwell_s)`. The settling stage is therefore a head start
   on the disturbance model's exponential recovery before any call is ever
   offered to the sensor: this is the mechanism by which the UGV's long dwell
   can compensate for its approach disturbance (CLAUDE.md Priority 2), not
   an incidental delay.
8. **Acoustic detection** (`forest_acoustics.acoustics.observe_calls`) —
   identical pipeline to the static/UAV paths, but passed
   `platform_noise_db=ugv_self_noise_db(cfg_ugv, "recording")` (the
   quietest UGV mode, since the platform is stationary and settled while
   recording) and `sensor_gain_db=mission.sensor_quality_db` (the
   payload-dependent sensor-quality bonus, `ugv_sensor_quality_db`, eq. 97 —
   an additive SNR bonus, `0.0` when `sensor_quality_gain_per_kg=0`, the
   equal-sensor ablation).
9. **Aggregation and metrics** — one `DetectionHistory` occasion per visited
   site (see "K=1 occupancy caveat" below, which applies identically here),
   fed through the same `estimate_occupancy_all` / `compute_ecological_metrics`
   machinery as the static/UAV paths, plus UGV-specific operational metrics
   (`distance_m`, `travel_time_s`, `settling_time_s`, `recording_time_s`,
   `energy_wh`, `waypoints_visited`, `waypoints_planned`,
   `waypoints_inaccessible`, `effective_speed_ms`, `sensor_quality`,
   `returned_to_base`, ...) from the mission log.

A visited waypoint's reported `(x_m, y_m, z_m)` is the UGV's actual
mast-mounted recording position (`recording_position` = local ground
elevation + `cfg.mast_height_m`), snapped to the nearest passable
traversability-graph node's cell center — unlike the UAV path, this is *not*
identical to the candidate's raw continuous coordinates, since the UGV can
only physically occupy a passable graph node. Its habitat covariate,
however, is still read from the full candidate layout by `site_id`, since
latent ecological truth was generated relative to the candidate site, not
the graph-snapped position.

The K=1 occupancy caveat documented under "Milestone 3 status" above applies
identically to the UGV path: each visited site is recorded exactly once per
replication, so the single-season occupancy MLE is weakly identified — a
deliberate, documented scope choice.

### Demonstrated M4 outcome (`configs/experiments/m4_ugv.yaml`)

Running the bundled 9-candidate-waypoint / 2000 Wh-battery / 0.15-reserve
UGV scenario (400 m x 400 m environment, 20 m resolution, `master_seed
20260727`) with its scenario-level `traversability_params` override
(`intercept=2.5`, `passable_threshold=0.5`, `obstacle_density=0.05` — a
"moderately traversable forest", per the config file's own comment)
produces, per replication:

- replication 0: `waypoints_planned=9`, `waypoints_inaccessible=1`,
  `waypoints_visited=8`, `distance_m≈1302`, `energy_wh≈54`,
  `returned_to_base=True`;
- replication 1: `waypoints_planned=9`, `waypoints_inaccessible=0`,
  `waypoints_visited=9`, `distance_m≈1735`, `energy_wh≈66`,
  `returned_to_base=True`.

Both replications' missions complete without violating the energy reserve,
visiting nearly all (or all) candidate sites on this deliberately
higher-traversability configuration — the 2000 Wh battery is large enough
that endurance is not the binding constraint here, unlike the UAV's
200 Wh scenario. The `obstacle_density=0.15` module-level default (rather
than this scenario's `0.05` override) produces a much higher inaccessible
fraction on the same small map (observed in ad hoc testing during this
documentation pass: 1-7 of 9 candidates inaccessible, varying by
replication since the synthetic obstacle mask is redrawn per replication —
see `docs/reproducibility.md`), which is a more direct exercise of the
inaccessible-target-reporting path; both behaviors are the same mechanism
at different `TraversabilityCfg` settings (see `docs/configuration.md`).

### What is still not implemented (updated again)

- Combined multi-platform dispatch: running static + UAV + UGV pipelines
  together *within one run* and merging their outputs into one set of result
  tables. (The Milestone-5 experiment matrix runs static, UAV, and UGV
  cells side by side as separate scenario cells within one experiment batch
  — see "Milestone 5 status" below — which is different from a single run
  dispatching more than one platform pipeline at once.)
- `UGVCfg.route_policy` is recorded into output provenance (the `policy`
  column) but not yet consumed to choose a waypoint ordering:
  `plan_ugv_mission` always performs its own deterministic greedy
  nearest-neighbor tour over graph cost, regardless of the configured value.
- The systematic behavioral-disturbance *study*: parameter sweeps,
  habituation, persistent displacement, and effective-recording-time
  calculations across repeated exposures — Milestone 6. The M3 disturbance
  mechanism (spatial exposure kernel, exponential recovery, call-set
  thinning), reused unchanged by the M4 UGV path, is implemented and
  verified; the sweep/study layer that consumes it is not.
- The discrete-event simulation engine described in `CLAUDE.md` (event
  classes such as departure, disturbance-radius entry, arrival, recording,
  classification, etc.). `run_static_survey`, `run_uav_survey`, and
  `run_ugv_survey` are each a single coupled function call per replication,
  not an event loop.
- Community-level inference beyond richness/occupancy, and
  Pareto/sensitivity analysis (Sobol or equivalent) — Milestone 7.
- Automatic, enforced budget matching (equal cost/energy/labor/audio actually
  constraining a cell's resource use across platforms). Milestone 5's
  `budget` factor is a reported label only — see "Milestone 5 status" below.
- Non-flat terrain, imported DEM/canopy rasters, and barriers/edge structure
  (the traversability model's slope/roughness penalties are computed from
  the same flat-ground-elevation and synthetic-canopy fields the static/UAV
  paths already use).

Any documentation elsewhere in this repository describing the above as
already implemented refers to the target design, not current behavior.

## Milestone 5 status: the experiment-batch runner

Milestone 5 adds the scenario-matrix / replication / checkpoint /
aggregation layer described in `CLAUDE.md`'s "Experiment orchestration" and
"Common experiment runner" sections. It is a pure orchestration layer around
the existing per-run pipeline (`forest_acoustics.simulation.engine.run_simulation`,
Milestones 1-4) — no new environment/ecology/acoustics/disturbance model was
added.

### Data flow: manifest -> scenario matrix -> per-cell run -> aggregation

```text
ExperimentManifest (YAML)
  -> generate_scenarios(manifest)          # experiments.matrix
       Cartesian product of factors x levels, deep-merged onto base_config
       -> list[ScenarioCell(scenario_id, factor_levels, config: RunConfig)]
  -> run_experiment(manifest, output_dir)  # experiments.runner
       for each cell:
         run_simulation(cell.config, output_dir/"cells"/<scenario_id>)
         success -> mark_completed(output_dir, scenario_id)   # simulation.checkpoint
         failure -> append to failures.parquet, cell stays unmarked
       writes scenario_table.parquet, resolved_manifest.yaml, manifest.json
  -> aggregate_experiment(output_dir)      # experiments.aggregation
       collect_replication_metrics -> replication_metrics.parquet
       aggregate_metrics            -> aggregated_metrics.parquet
       platform_comparison          -> platform_comparison.parquet
```

- **`forest_acoustics.experiments.matrix.generate_scenarios`** takes the
  Cartesian product of a manifest's `factors` (one level per factor per
  cell), deep-merges each selected level's override dict onto a copy of the
  manifest's base config dict (`base_config` YAML deep-merged over
  `configs/defaults/base.yaml`, exactly as `config.loading.load_config`
  resolves a single config), in `factors`-dict order — a later-listed factor
  wins over an earlier one on a shared key — then applies
  `manifest.replications`/`manifest.master_seed` and constructs+validates a
  `RunConfig` per cell. Each cell's `scenario_id` is the first 12 hex
  characters of the SHA-256 digest of its sorted `factor_levels` dict, so it
  is stable across repeated calls and independent of Python dict iteration
  order.
- **`forest_acoustics.experiments.runner.run_experiment`** executes each
  cell's `RunConfig` through the *unmodified* single-run `run_simulation`,
  writing its output into `<output_dir>/cells/<scenario_id>/` — i.e. every
  cell reuses the exact per-run output tree and provenance machinery
  described under Milestones 1-4 (`docs/reproducibility.md`), rather than a
  parallel implementation. A cell that raises is caught, recorded as a
  `failures.parquet` row (with a short traceback), and does **not** abort
  the batch or get marked completed in `checkpoint.json`; a later
  `resume=True` call retries exactly the cells missing from the checkpoint.
  A fresh (non-resume) call resets the checkpoint before running so a batch
  re-run into the same `output_dir` never inherits stale completions from
  an earlier, unrelated run.
- **Two distinct notions of "scenario id"** exist by design and must not be
  confused: `run_simulation`'s own internal `scenario_id` (a hash of that
  cell's fully resolved `RunConfig`, used e.g. for its own `manifest.json`)
  versus the experiment runner's `scenario_id` (a hash of the cell's
  `factor_levels`, used as the `cells/<id>` directory name and the
  authoritative id in `scenario_table.parquet`). `experiments.aggregation.collect_replication_metrics`
  explicitly relabels each cell's replication rows from the internal id to
  the directory (experiment) id before joining in the `factor_<name>`
  columns, so downstream aggregation groups by the experiment matrix's
  cells, not by incidental config-hash collisions.
- **`forest_acoustics.experiments.aggregation`** unions every
  `cells/*/replication_metrics.parquet` (different platforms emit different
  operational columns; missing values become `NaN` rather than raising),
  computes per-`(scenario_id, platform, factor_<name>...)` group means and
  standard errors (`aggregate_metrics`), then pivots the platforms'
  `<primary_metric>_mean` per non-platform factor combination into a
  winner-take-all `platform_comparison.parquet` — the platform-selection /
  phase-diagram input CLAUDE.md's Priority-1 experiments call for. Ties are
  broken by choosing the alphabetically-first tied platform.
- **Budget matching remains a label, not an enforced constraint.** The
  bundled pilot's `budget` factor (`equal_time`/`equal_cost`) only sets the
  reported `experiment.budget_type` provenance column for each cell; it does
  not yet constrain any cell's actual resource use (mission duration,
  replication count, fleet size, ...) to be equal across platforms. Real,
  automatic budget matching across cost/time/energy/labor/audio budgets
  (CLAUDE.md's "Budget matching") is Milestone 6+ scope.

### CLI

`forest-acoustics run-experiment MANIFEST [-o DIR] [--no-aggregate]
[--primary-metric NAME] [--lower-is-better]` runs `run_experiment` then (by
default) `aggregate_experiment`. `forest-acoustics resume DIR` reloads
`<DIR>/resolved_manifest.yaml` and re-invokes `run_experiment(..., resume=True)`
followed by aggregation. `forest-acoustics aggregate DIR [--primary-metric
NAME] [--lower-is-better]` re-runs only the aggregation stage over an
existing `<DIR>/scenario_table.parquet` + `<DIR>/cells/`. All three follow
the same `ERROR: <message>` / non-zero-exit contract as the Milestone-1
commands.

### The Priority-1 pilot (`configs/experiments/priority1_pilot.yaml`)

A 3 (`platform`: static/uav/ugv) x 2 (`traversability`: high/low) x 2
(`budget`: equal_time/equal_cost) = 12-cell matrix over
`configs/experiments/pilot_base.yaml`, 2 replications per cell, `master_seed:
20260727`. Running it end-to-end (verified during this documentation pass,
into a scratch output directory) produces the expected Priority-1 outcome:
the static network and the UGV both reach `richness_recall_mean = 1.0` in
high-traversability terrain, the UGV's recall drops to `0.667` in
low-traversability terrain (some candidate sites become unreachable), the
UAV recovers only `0.708` recall in every cell (short-endurance
undersampling, independent of terrain), and `platform_comparison.parquet`
picks `static` as `best_platform` for all four non-platform factor
combinations (its tie with the UGV in high-traversability cells is broken
alphabetically). This is exactly the platform-selection pattern CLAUDE.md's
Priority-1 research questions ask the simulator to expose — see
`docs/experiment_execution.md` for how to reproduce it.

### Implementation note: the `simulation` <-> `acoustics` import cycle

`forest_acoustics.acoustics` imports `forest_acoustics.simulation.records`
(for `CallSet`/`DetectionResult`), and the real M2/M3/M4 engine/survey code
(`survey.run_static_survey`, `uav_survey.run_uav_survey`,
`ugv_survey.run_ugv_survey`) imports `forest_acoustics.acoustics`. Importing
`engine`/`survey`/`uav_survey`/`ugv_survey` eagerly from
`forest_acoustics.simulation.__init__` would therefore create a circular
import whenever `acoustics` happens to be the first module a process
imports. `forest_acoustics/simulation/__init__.py` resolves this by
importing the lightweight `records`/`seeds`/`state` submodules eagerly and
exposing `engine`/`survey`/`uav_survey`/`ugv_survey` symbols (`make_run_id`,
`run_simulation`, `SurveyResult`, `build_observation_rows`,
`run_static_survey`, `UAVSurveyResult`, `run_uav_survey`,
`build_uav_observation_rows`, `UGVSurveyResult`, `run_ugv_survey`,
`build_ugv_observation_rows`) lazily via a module-level `__getattr__`
(PEP 562). Code that does `from forest_acoustics.simulation import
run_simulation` is unaffected; this is purely an internal import-ordering
fix, not a public API change.

## Roadmap (subsequent milestones)

Milestone 5 is complete (see "Milestone 5 status" above). The following is
the milestone order from `CLAUDE.md` for what remains:

- **Milestone 6** — disturbance study: suppression, recovery, repeated
  exposure, approach disturbance, effective recording-time calculations.
- **Milestone 7** — ablations and sensitivity: causal platform ablations,
  global sensitivity analysis, phase-diagram generation, Pareto analysis.
- **Milestone 8** — robustness and release: structural alternatives,
  documentation, example configs, reproducibility scripts, performance
  profile, tagged release (human-owned, only when explicitly requested by
  the project owner).

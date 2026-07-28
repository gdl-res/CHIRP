# Architecture

This document describes the software architecture of `forest_acoustics` as
it exists today (**Milestone 8, DONE: robustness and release** — a
config-gated classifier-error structural alternative wired into all three
surveys, a Priority-5 structural-robustness manifest plus ranking-stability
analysis, reproducibility scripts, and a performance profile — layered on
top of Milestone 7's causal platform ablations, global [Sobol] sensitivity
analysis, composite-loss/Pareto-front analysis, bootstrap ranking
uncertainty, and phase-diagram/Pareto-front plotting, which was itself
layered on Milestone 6's disturbance study: effective-recording-time/
settling analytics, repeated-exposure/habituation analysis, independently
toggleable behavioral suppression and acoustic masking, and approach
disturbance) and the design target it is being built toward. See
"Definition-of-Done status" near the end of this document for an honest,
CLAUDE.md-checklist-by-checklist statement of what a new researcher can do
today.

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
below.

**Milestone 6 adds the disturbance-STUDY layer**: the UAV/UGV surveys already
threaded behavioral suppression (call-set thinning) through the calling
process; Milestone 6 (a) makes acoustic masking (platform self-noise raised
into the detection floor) an independently toggleable mechanism alongside
behavioral suppression rather than an always-on side effect, (b) starts the
disturbance-recovery clock when a mobile platform enters an approach radius
during transit rather than only at its recording waypoint, (c) adds
closed-form effective-recording-time/minimum-settling-time analytics and
repeated-exposure/habituation analysis (`forest_acoustics.disturbance`,
`forest_acoustics.metrics.disturbance`), and (d) records six new per-survey
disturbance diagnostics into `replication_metrics.parquet`. It is analytics
and wiring layered on the existing Milestone-3 disturbance mechanism, not a
new spatial/temporal disturbance model — see "Milestone 6 status" below.

**Milestone 7 adds the ablation/sensitivity/Pareto ANALYSIS layer**: a causal
2-level factorial decomposition of a mobile platform's ecological error into
independently switchable factors (`experiments.ablation`), variance-based
global sensitivity indices for continuous/multi-level parameters
(`experiments.sensitivity`), a composite ecological loss plus multi-objective
Pareto-front analysis and bootstrap platform-ranking-uncertainty
(`metrics.pareto`), and phase-diagram/Pareto-front PNG plotting plus a new
`plot-phase-diagram` CLI command (`visualization.phase_diagrams`). Like
Milestones 5 and 6, this is pure analysis over the tables the Milestone-5
runner/aggregation layer already produces (`aggregated_metrics.parquet`,
`replication_metrics.parquet`, `platform_comparison.parquet`) — no new
environment/ecology/acoustics/disturbance model, and no change to how a
single scenario cell is simulated. See "Milestone 7 status" below.

Combined multi-platform runs (static + UAV + UGV dispatched together *within
one run*, merging their outputs into one set of result tables) are still not
implemented. See "Milestone 2 status", "Milestone 3 status", "Milestone 4
status", "Milestone 5 status", "Milestone 6 status", and "Milestone 7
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
| `forest_acoustics.cli` | `forest-acoustics` command-line entry point | **Implemented (7 commands)**: `validate-config`, `run`, `verify` (M1), M5's `run-experiment`, `resume`, `aggregate`, plus M7's `plot-phase-diagram` |
| `forest_acoustics.environment` | Terrain, canopy, habitat, ambient noise, traversability | **Implemented** (flat terrain only for ground elevation). Milestone 4 adds `environment.traversability`: `traversability_field`/`passable_mask` (per-cell sigmoid passability score) and `TraversabilityGraph`/`build_traversability_graph` (weighted 8-connected grid graph over passable cells, Dijkstra shortest paths, reachability, connected components) |
| `forest_acoustics.ecology` | Occupancy, vertical distribution, calling; one caller per occupied site | **Implemented** (abundance beyond "one caller" and movement are later extensions) |
| `forest_acoustics.acoustics` | Source-sensor distance, propagation/attenuation, masking, detection | **Implemented** (minimum-viable model; directivity is a later extension). `observe_calls` accepts an optional `platform_noise_db` (mode-dependent UAV/UGV self-noise, power-combined into the noise floor) and an optional `sensor_gain_db` (a continuous SNR bonus, default `0.0`, added M4 for the UGV payload-to-sensor-quality effect) |
| `forest_acoustics.disturbance` | Behavioral suppression, recovery, displacement, disturbance-study analytics | **Implemented (M3 mechanism + M6 study layer)**: spatial exposure kernel (`exposure.py`), elapsed-time recovery shape (`recovery.py`), call-set thinning (`suppression.py`); M6 adds `effective_recording.py` (`effective_recording_time_s`/`effective_recording_fraction`/`min_settling_time_s`/`recovery_curve`, §13 eq. 103) and `repeated.py` (`habituated_amplitude`, `cumulative_suppression`, §7.6). Persistent displacement remains a later extension |
| `forest_acoustics.sensors` | Microphone response, platform self-noise table, classifiers | **Implemented** for the static pipeline; the UAV and UGV paths instead read self-noise directly from `UAVCfg`/`UGVCfg` (`platforms.uav.self_noise_db` / `platforms.ugv.self_noise_db`, see below), so `sensors.platform_noise.PLATFORM_NOISE_DB`'s UAV/UGV entries remain provisional placeholders, unused by either real pipeline. Milestone 8 adds `sensors.classifier` (`PerfectClassifier`, `ConfusionMatrixClassifier`, `apply_classifier`): a config-gated (`AcousticsCfg.classifier: ClassifierCfg | None`) automated-classification stage applied to already-*detected* calls, wired into all three surveys as the `"classifier"` RNG stream — see "Milestone 8 status" below |
| `forest_acoustics.platforms` | Static/UAV/UGV models, energy, payload | **Implemented for `static`, `uav`, and `ugv`**: `platforms.uav` (3-D waypoint kinematics, `plan_mission`); `platforms.ugv` (graph-constrained mission planning, `plan_mission` aliased as `plan_ugv_mission`, `self_noise_db` aliased as `ugv_self_noise_db`, `recording_position` aliased as `ugv_recording_position`); `platforms.payload` (UAV payload-dependent flight power/endurance, plus UGV `ugv_effective_speed_ms`/`ugv_sensor_quality_db`); `platforms.energy` (mode power, transit energy, plus UGV `ugv_drive_power_w`) |
| `forest_acoustics.routing` | Routing graph, site-selection/scheduling policies | **Implemented, UAV-only**: `RoutePolicy` protocol plus `RandomRoutePolicy`, `CoveragePolicy` (greedy nearest-neighbor, aliased `NearestPolicy`), `StratifiedPolicy`, `make_policy(name)`, `euclidean_distance_matrix`, `route_length_m` — straight-line Euclidean distance only, consumed by the UAV-survey path. The UGV path does **not** use this package: `platforms.ugv.plan_mission` performs its own deterministic greedy nearest-neighbor tour directly over `TraversabilityGraph` cost (see "Milestone 4 status" below); `UGVCfg.route_policy` is carried through to output provenance but not yet consumed to choose an ordering. Static-station placement still lives in `platforms.static`, not here |
| `forest_acoustics.metrics` | Ecological, operational, efficiency, disturbance, Pareto metrics | **Implemented**: ecological + operational (M2-M4); `metrics.disturbance` (M6) adds `analytic_recovery_curve`, `recovery_curve_from_experiment`, `min_settling_report`, `ignoring_disturbance_bias`; `metrics.pareto` (M7) adds `composite_ecological_loss`/`add_composite_loss`, `is_dominated`/`pareto_front`, `ranking_uncertainty`. Efficiency metrics (per-joule/per-dollar) are a later extension |
| `forest_acoustics.experiments` | Scenario matrices, replication, aggregation, ablation, sensitivity, robustness | **Implemented (Milestone 5 + Milestone 7 + Milestone 8)**: `experiments.manifests` (`load_experiment_manifest`, thin wrapper over `ExperimentManifest.from_yaml`); `experiments.matrix` (`generate_scenarios`, `ScenarioCell`, `scenario_factor_columns`); `experiments.runner` (`run_experiment`, `experiment_platform`); `experiments.aggregation` (`collect_replication_metrics`, `aggregate_metrics`, `platform_comparison`, `aggregate_experiment`, `ECOLOGICAL_METRICS`); M7 adds `experiments.ablation` (`factorial_effects`, `ablation_summary` — 2-level factorial main effects/interactions) and `experiments.sensitivity` (`sobol_sample`, `sobol_indices`, `analyze_sobol`, `SobolResult` — Saltelli-sampled, Jansen-estimated Sobol indices, numpy-only); M8 adds `experiments.robustness` (`ranking_stability`, `robustness_summary`, `stability_fraction` — per-group winning-platform stability across a structural/parameter perturbation, read directly off an `aggregated_metrics.parquet` table) |
| `forest_acoustics.inference` | Detection-history summaries, single-season occupancy MLE, richness | **Implemented**; community-level inference is a later extension |
| `forest_acoustics.visualization` | Maps, trajectories, diagnostics, phase diagrams | **Implemented (Milestone 7, phase diagrams only)**: `visualization.phase_diagrams` (`plot_phase_diagram`, `plot_pareto_front`, `PLATFORM_COLORS`) renders PNGs from a `platform_comparison`-shaped table or a `pareto_front`-shaped table; matplotlib is imported lazily (Agg backend) inside each plotting function so the package — and `forest_acoustics` generally — imports without matplotlib installed. Maps, trajectories, and diagnostics remain unimplemented (docstring-only) |

Each package listed above as not yet implemented for a given sub-area
currently contains only an `__init__.py` with a docstring describing its
future scope for that sub-area.

### `scripts/` (outside the installable package)

Milestone 8 adds four reproducibility/profiling entry points under
`scripts/`, each a thin, importable, directly-runnable wrapper around
`forest_acoustics` public functions (no new scientific logic lives in
`scripts/` itself):

| Script | Wraps | Purpose |
|---|---|---|
| `scripts/run_experiment.py` | `experiments.load_experiment_manifest`, `experiments.run_experiment`, `experiments.aggregate_experiment` | run one manifest end to end from a plain `python` invocation, without the installed console script |
| `scripts/aggregate_results.py` | `experiments.aggregate_experiment` | re-aggregate an existing experiment output directory (e.g. under a different `--primary-metric`) without re-running any simulation |
| `scripts/profile_simulation.py` | `simulation.engine.run_simulation` | time the four bundled single-run scenarios (`smoke`/`static`/`uav`/`ugv`), each into its own `tempfile.TemporaryDirectory`; see `docs/performance.md` |
| `scripts/reproduce_pilots.sh` | the installed `forest-acoustics run-experiment`/`aggregate` commands | reproduce the Priority-1/2/3 pilot manifests end to end into a chosen output root |
| `scripts/verify_installation.py` | `cli`/`simulation.engine.run_simulation` (Milestone 1, unchanged) | stricter installation self-check: runs the smoke scenario twice and confirms byte-identical output tables |

See `docs/experiment_execution.md` for usage and `docs/performance.md` for
the profiler's methodology and measured figures.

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
- The systematic behavioral-disturbance *study*: effective-recording-time/
  minimum-settling-time analytics, repeated-exposure/habituation analysis,
  independently toggleable masking, and approach disturbance. **Implemented
  in Milestone 6** — see "Milestone 6 status" below. Persistent displacement
  remains a later extension.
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
  (CLAUDE.md's "Budget matching") remains unimplemented; Milestone 6 did not
  add it (its scope was the disturbance study, see "Milestone 6 status"
  below), so it stays open for Milestone 7+.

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

## Milestone 6 status: the disturbance study

Milestone 6 is analytics and wiring layered on the Milestone-3 behavioral-
disturbance mechanism (`forest_acoustics.disturbance.exposure`/`recovery`/
`suppression`, reused unchanged) and the Milestone-4/5 survey/runner
infrastructure — no new spatial or temporal disturbance model was
introduced, and the pure-orchestration character of Milestone 5 continues:
the Priority-2 disturbance study is expressed as an ordinary
`ExperimentManifest` executed by the same `run_experiment` used for
Priority 1.

### Two independent mechanisms, two independent toggles

CLAUDE.md distinguishes **behavioral disturbance** (changes the latent
calling process) from **acoustic masking** (changes the observation
process); Milestone 3 implemented the former as call-set thinning but always
tied a platform's self-noise into `observe_calls` unconditionally. Milestone
6 makes both independently gateable in the UAV- and UGV-survey pipelines
(`forest_acoustics.simulation.uav_survey.run_uav_survey`,
`forest_acoustics.simulation.ugv_survey.run_ugv_survey`):

- **Behavioral suppression** — already gated inside
  `forest_acoustics.disturbance.apply_suppression` on
  `cfg.disturbance.enabled and cfg.disturbance.behavioral_suppression`
  (identity/no-op otherwise); unchanged by Milestone 6.
- **Acoustic masking** — newly gated in both survey modules: when
  `cfg.disturbance.masking` is `True`, the platform's mode-dependent
  self-noise is passed to `observe_calls` as `platform_noise_db` (as
  before); when `False`, `platform_noise_db=float("-inf")` is passed instead
  (an acoustically silent platform for detection purposes).

Because the two gates live at different pipeline stages (pre-detection call
thinning vs. the sensor's noise floor) and are now independently
configurable, all four combinations of (`masking` x `behavioral_suppression`)
are distinct, reachable survey conditions — the Milestone-6 acceptance
criterion "disturbance and masking can be toggled independently"
(`tests/integration/test_disturbance_wiring.py`,
`tests/verification/test_disturbance_study_limits.py`).

### Approach disturbance

Previously, `apply_suppression`'s `arrival_time_s` was always the moment a
mobile platform reached its recording waypoint. Milestone 6 computes a
disturbance-onset time from when the platform crosses an approach radius
*during transit*:

```text
t_enter_s = max(0, t_arrival - approach_radius_m / speed_ms)
```

where `approach_radius_m = cfg.disturbance.approach_radius_m` if set, else
`cfg.disturbance.radius_m`, and `speed_ms` is the same constant transit speed
the mission planner used for that leg (`UAVCfg.cruise_speed_ms` for the UAV;
the UGV's payload-adjusted `mission.log.effective_speed_ms` for the UGV).
`t_enter_s` replaces `t_arrival` as the `arrival_time_s` passed to
`apply_suppression`, so less recovery has elapsed by the time recording
starts — a stronger, more realistic suppression effect than treating arrival
as the sole trigger. Applied only when behavioral suppression is active;
otherwise `t_enter_s == t_arrival` and behavior is unchanged.

### Effective recording time and the settling/recovery tradeoff

`forest_acoustics.disturbance.effective_recording_time_s` (math-model doc
§13, eq. 103) closes the integral of the recovery multiplier
`R(t) = 1 - A*exp(-t/tau)` over a recording window of length `T_rec` that
opens `W` (the settling time) after disturbance onset:

```text
T_eff = T_rec - A * tau * (exp(-W / tau) - exp(-(W + T_rec) / tau))
```

`effective_recording_fraction = T_eff / T_rec` is the "how much of this
recording window was captured at effectively full baseline activity"
diagnostic; `min_settling_time_s(target, A, tau)` inverts the *instantaneous*
criterion `R(W) >= target` to answer "how much settling is needed to recover
80%/95% of baseline before recording even starts" — a related but distinct
question from the integrated `effective_recording_fraction` (see
`forest_acoustics.disturbance.effective_recording` module docstring for the
instantaneous-vs-integrated distinction). Both survey pipelines compute
`nominal_recording_time_s`, `effective_recording_time_s`, and
`effective_recording_fraction` per replication, alongside the *measured*
`suppressed_call_fraction` (the actual fraction of in-window calls thinned
by `apply_suppression`) — an analytic prediction and an empirical
measurement of the same underlying effect, both written to
`replication_metrics.parquet`.

### Repeated exposure and habituation

`forest_acoustics.disturbance.repeated` adds `habituated_amplitude` (a
caller's suppression amplitude decays geometrically with prior-exposure
count, §7.6 eq. 51 — `DisturbanceCfg.habituation_rate`, default `0.0`
disables it) and `cumulative_suppression` (several overlapping disturbance
passes' instantaneous suppression terms summed and clamped to `[0, 1]`, so a
retained-calling fraction `1 - total` is never negative even under many
strong, near-simultaneous passes). Both are pure analytic functions
exercised by unit and verification tests
(`tests/unit/test_repeated_exposure.py`,
`tests/verification/test_disturbance_study_limits.py`); neither is currently
invoked automatically inside `run_uav_survey`/`run_ugv_survey` — a survey
does not yet track a per-caller exposure count across repeated platform
visits, so habituation is available for direct analysis/scripting but not
yet a wired-in behavior of a multi-visit mission. This is a documented
current limitation, not a hidden one.

### New `DisturbanceCfg` fields

`habituation_rate` (`eta` in eq. 51, default `0.0`) and `approach_radius_m`
(default `None`, meaning "fall back to `radius_m`") — see
`docs/configuration.md`'s "Milestone-6 additions".

### The Priority-2 disturbance study (`configs/experiments/priority2_disturbance.yaml`)

An 18-cell (3 `settling` x 3 `amplitude` x 2 `recovery`) UGV-only scenario
matrix over `configs/experiments/pilot_base.yaml`, run through the unmodified
Milestone-5 `run_experiment`/`aggregate_experiment` machinery — no new
runner code was needed. `settling` varies `UGVCfg.settling_time_s`
(`0`/`300`/`1200` s via `configs/platforms/ugv_settle_{short,medium,long}.yaml`);
because `settling_time_s` is a field of the platform config *file* referenced
by `platforms.ugv.config`, not a `RunConfig`-level key the manifest's
deep-merge could override directly (the same config-path-variant pattern
already noted for Milestone 5's own factors), varying it requires one UGV
config file per level rather than an inline override. `amplitude` sets
`disturbance.suppression_amplitude` (`0.0`/`0.5`/`0.9`); `recovery` sets
`disturbance.recovery_time_s` (`300`/`1200` s).

Running it (verified during this documentation pass, into a scratch output
directory) produces an interpretable recovery curve via
`forest_acoustics.metrics.disturbance.recovery_curve_from_experiment`: for
the strong-amplitude/slow-recovery combination, `effective_recording_fraction`
rises with settling time — `short (0 s) ≈ 0.53`, `medium (300 s) ≈ 0.64`,
`long (1200 s) ≈ 0.83` — while the independently *measured*
`suppressed_call_fraction` falls correspondingly (`≈0.34 → 0.30 → 0.15`); the
`none`-amplitude cells report `effective_recording_fraction == 1.0` and
`suppressed_call_fraction == 0.0` at every settling level (the zero-
disturbance limiting case). These `effective_recording_fraction` values
match `forest_acoustics.disturbance.effective_recording_fraction` computed
directly from the scenario's `(dwell_s=1800, A=0.9, tau=1200)` — the
diagnostic is an analytic function of the resolved config, not a quantity
estimated from the random draws, so it is exactly reproducible from the
config alone (the `suppressed_call_fraction` companion column *is* a random-
draw-dependent empirical measurement).

### Disturbance-study analysis helpers (`forest_acoustics.metrics.disturbance`)

- `analytic_recovery_curve(A, tau, settling_times_s)` — a tidy table of the
  closed-form `R(W)` for plotting/reporting.
- `recovery_curve_from_experiment(output_dir, settling_factor=..., metric=...)`
  — the measured counterpart: reads an experiment batch's
  `aggregated_metrics.parquet` and tabulates a chosen metric (e.g.
  `effective_recording_fraction_mean`) against the varied settling factor
  (and any other varied factors).
- `min_settling_report(A, tau, targets=(0.8, 0.95))` — the "minimum settling
  to recover 80%/95% of baseline" study output.
- `ignoring_disturbance_bias(aggregated, factor=..., on_level=..., off_level=...,
  metric=...)` — the error an analyst who ignored disturbance entirely (only
  ever ran the `off` condition) would incur on a chosen metric, pivoted over
  every other varied factor combination.

See `docs/experiment_execution.md` for a worked example producing and
reading these outputs.

### What Milestone 6 does not add

- No new spatial/temporal disturbance model: the exposure kernel, recovery
  shape, and thinning mechanism are exactly the Milestone-3 ones.
- No automatic habituation/repeated-exposure tracking inside a survey (see
  "Repeated exposure and habituation" above).
- No persistent displacement model.
- No causal platform ablations or sensitivity analysis — added in Milestone 7,
  see "Milestone 7 status" below.

## Milestone 7 status: ablations, sensitivity, Pareto, and phase diagrams

Milestone 7 is an **analysis layer**, not a new simulation model: every
function it adds consumes tables the Milestone-5 runner/aggregation layer
(`experiments.runner.run_experiment`, `experiments.aggregation.aggregate_experiment`)
already produces — `aggregated_metrics.parquet`, `replication_metrics.parquet`,
`platform_comparison.parquet` — or, for Sobol sensitivity, an arbitrary
caller-supplied scalar function. No environment/ecology/acoustics/disturbance
module changed, and no survey pipeline (`run_static_survey`/`run_uav_survey`/
`run_ugv_survey`) changed.

### Data flow: run a manifest -> analyze

```text
ExperimentManifest (YAML)                         arbitrary scalar function
  -> run_experiment / aggregate_experiment              (or an aggregated
       (Milestone 5, unchanged)                          metric column)
       -> aggregated_metrics.parquet                          |
       -> replication_metrics.parquet                         v
       -> platform_comparison.parquet              experiments.sensitivity.analyze_sobol
              |              |                            -> SobolResult
              v              v                        (.first_order, .total_order)
  experiments.ablation    metrics.pareto
   .factorial_effects      .add_composite_loss
   .ablation_summary       .pareto_front
       -> per-platform      .ranking_uncertainty
          main effects /        -> non-dominated scenarios,
          2-way interactions       per-group prob_best per platform
              |                        |
              v                        v
                visualization.phase_diagrams
              .plot_phase_diagram / .plot_pareto_front
                    -> figures/*.png
```

### Causal ablation (`experiments.ablation`)

Implements CLAUDE.md's "Priority 3: causal platform ablations" as an
ordinary 2-level (2^k) factorial design over the `factor_<name>` columns an
aggregated-metrics table already carries (one column per manifest factor,
per `experiments.matrix.scenario_factor_columns`): every included factor's
two level strings are coded to `{-1, +1}` (lexicographic default, or an
explicit `level_map` override), and the classic Yates main-effect /
interaction-effect contrasts (`mean(metric | code=+1) - mean(metric |
code=-1)`, generalized to the elementwise code product for pairwise
interactions) are computed per `platform` (and any extra `group_cols`).

- **`factorial_effects(aggregated, factors, metric, *, level_map=None,
  group_cols=None)`** — the general-purpose function: one main effect per
  factor plus one interaction effect per factor pair, returned as a tidy
  `(platform, [group_cols...], term, effect)` DataFrame.
- **`ablation_summary(experiment_dir, *, factors=("disturbance", "masking"),
  metric="occupancy_rmse_mean", group_cols=None)`** — a thin convenience
  wrapper that reads `<experiment_dir>/aggregated_metrics.parquet` and calls
  `factorial_effects`.
- **`configs/experiments/priority3_ablation.yaml`** — the bundled manifest:
  2 (`platform`: uav/ugv) x 2 (`disturbance`: on/off) x 2 (`masking`: on/off)
  = 8 cells over `pilot_base.yaml`, restricted to the two mobile platforms
  (static never moves, so it has no approach disturbance or transit
  self-noise to ablate against). `disturbance` gates
  `DisturbanceCfg.enabled`/`behavioral_suppression` only; `masking` gates
  `DisturbanceCfg.masking` only — the two mechanisms are already independent
  in the UAV-/UGV-survey pipelines (Milestone 6), so `ablation_summary` on
  this manifest's `aggregated_metrics.parquet` decomposes a platform's
  ecological error into a behavioral-suppression main effect, an
  acoustic-masking main effect, and their interaction.
- Only `RunConfig`-level toggles (reachable by the matrix's deep-merge) are
  ablatable this way today. Extending the same machinery to speed/endurance/
  payload ablations is documented future work in the module's own docstring:
  it requires those knobs to become `RunConfig`-level fields (they currently
  live inside a referenced platform-config file, the same config-path-variant
  limitation already noted for `configs/experiments/priority2_disturbance.yaml`'s
  `settling` factor).

### Global sensitivity analysis (`experiments.sensitivity`)

A dependency-free (numpy-only), Saltelli-sampled, Jansen-estimator
implementation of variance-based (Sobol) first- and total-order sensitivity
indices, generic over any scalar function of a parameter vector — not
specific to `forest_acoustics`'s own model:

- **`sobol_sample(bounds, n_base, *, seed=0)`** — draws independent `(A, B)`
  base matrices plus `D` "radial" `AB_i` matrices (`A` with column `i`
  replaced by `B`'s column `i`); evaluating a model on all three costs
  `n_base * (D + 2)` calls (the standard Saltelli sampling cost).
- **`sobol_indices(y_a, y_b, y_ab)`** — the Jansen (1999) mean-squared-
  difference estimators for `S_i` (first-order) and `S_Ti` (total-order),
  clipped to `[0.0, 1.5]` (wide enough to show genuine estimator noise while
  guarding against divide-by-near-zero outliers).
- **`analyze_sobol(func, bounds, param_names, *, n_base=1024, seed=0) ->
  SobolResult`** — the convenience entry point: samples, evaluates `func`
  once per row, and returns a `SobolResult` (`.first_order`, `.total_order`,
  `.as_dataframe()`).
- Recovers the analytic Ishigami-function indices within tolerance
  (`tests/unit/test_sensitivity.py`), the standard correctness check for a
  Sobol implementation. Continuous or multi-level parameter studies (e.g. a
  UGV's `payload_mass_kg` swept continuously) use this module, as opposed to
  `experiments.ablation`'s strictly 2-level factorial design.

### Composite loss, Pareto front, and ranking uncertainty (`metrics.pareto`)

Answers CLAUDE.md's "which platform, and how sure are we" with three
composable pieces, all pure functions over plain pandas structures:

- **`composite_ecological_loss(row, weights=None)` /
  `add_composite_loss(df, weights=None, out_col="composite_loss")`** — a
  single scalar "how bad" error summarizing five ecological error terms
  (`occupancy_rmse`, `1 - richness_recall`, `abs(vertical_guild_bias)`,
  `abs(habitat_effect_bias)`, `false_absence_rate`), each weighted (default
  `DEFAULT_LOSS_WEIGHTS`, all `1.0` — an explicit, overridable, unweighted
  sum, per CLAUDE.md's "weights must be explicit and sensitivity-tested").
  Works on either the aggregated (`<metric>_mean`-suffixed) or replication
  (bare `<metric>`) table schema; a term whose underlying column is absent
  is skipped rather than raising or contributing a spurious zero-weighted
  value.
- **`is_dominated(point, others, objectives, minimize)` /
  `pareto_front(df, objectives, minimize)`** — standard multi-objective
  Pareto dominance/front computation (CLAUDE.md's "Multi-objective
  comparison: provide Pareto-front analysis. Do not rely only on one
  weighted utility score"), `O(n^2)` pairwise, adequate for the modest
  scenario-cell counts an experiment matrix produces.
- **`ranking_uncertainty(replication_df, *, group_cols, platform_col,
  metric, minimize, n_bootstrap=1000, seed=0)`** — the Milestone-7
  acceptance criterion "uncertainty in rankings is reported": per scenario
  group, bootstraps each platform's per-replication `metric` values and
  reports `prob_best`, the fraction of bootstrap draws in which that
  platform wins — a clear winner has `prob_best` near `1.0`, a near-tie
  spreads probability across platforms.

### Visualization and the `plot-phase-diagram` CLI command (`visualization.phase_diagrams`)

- **`plot_phase_diagram(platform_comparison, factor_x, factor_y, *,
  out_path, title=None)`** — a 2-D grid PNG, one cell per `(factor_x,
  factor_y)` combination, colored by `best_platform` (from a
  `platform_comparison`-shaped DataFrame or its serialized parquet path);
  accepts bare or `factor_`-prefixed factor names; a combination absent from
  the table renders as an explicit "no data" cell rather than being silently
  skipped; ties across duplicate rows for one grid cell are resolved by mode,
  alphabetically broken, matching `experiments.aggregation.platform_comparison`'s
  own tie rule.
- **`plot_pareto_front(df, objectives, minimize, *, out_path, label_col=None,
  title=None)`** — a 2-objective scatter with the non-dominated subset
  (via `metrics.pareto.pareto_front`) highlighted and connected; exactly 2
  objectives are required (a scatter plot has two spatial axes).
- Both lazily `import matplotlib` inside the function body (forcing the
  non-interactive `Agg` backend before `pyplot` is imported), so
  `forest_acoustics` — including `forest_acoustics.visualization` itself —
  remains importable without matplotlib installed; only calling a plotting
  function requires it (`pip install -e ".[viz]"` or `".[dev]"`, see
  `docs/configuration.md`).
- **CLI**: `forest-acoustics plot-phase-diagram OUTPUT_DIR [--factor-x NAME]
  [--factor-y NAME] [-o OUT]` reads `OUTPUT_DIR/platform_comparison.parquet`
  (auto-selecting the first two `factor_*` columns if `--factor-x`/
  `--factor-y` are omitted) and writes `OUTPUT_DIR/figures/phase_diagram.png`
  by default, following the same `ERROR: <message>` / non-zero-exit contract
  as every other command.

### What Milestone 7 does not add

- Combined multi-platform dispatch within one run (still Milestone-4-era
  scope, unchanged).
- Automatic, enforced budget matching (still Milestone-5-era scope,
  unchanged — see "Milestone 5 status" above).
- Speed/endurance/payload ablation via `experiments.ablation`'s factorial
  machinery (documented future work — those knobs are not yet `RunConfig`-
  level fields).
- Automatic per-survey habituation/repeated-exposure tracking (still
  Milestone-6-era scope, unchanged).
- Structural robustness (alternative call-process/propagation/disturbance
  models, classifier error, real vs. synthetic landscapes) and a tagged
  release — **implemented (classifier error only) in Milestone 8**, see
  "Milestone 8 status" below.

## Milestone 8 status: classifier error, structural robustness, and reproducibility

Milestone 8 is, like Milestones 5-7, mostly an **analysis/config layer**
plus one new, narrowly-scoped simulation stage — it does not touch the
environment/ecology/acoustics-propagation/disturbance modules, and it does
not change any existing scenario's output unless that scenario opts in to
the new stage.

### The classifier-error structural alternative (`sensors.classifier`)

CLAUDE.md distinguishes acoustic *detection* (a call is loud enough,
relative to noise, to register at all) from *classification* (an automated
system labels a detected call by species) as separate, optional stages. Prior
to Milestone 8, every survey implicitly assumed a perfect classifier: a
detected call's species label was simply its true species index. Milestone 8
makes that assumption explicit and optional via `ClassifierCfg`
(`forest_acoustics.config.models.ClassifierCfg`, referenced by the new
optional `AcousticsCfg.classifier` field):

- `mode="perfect"` (the default, and the behavior when `classifier` is left
  `None`) — every detected call keeps its true species label. **No RNG draw
  is made in this path** — `apply_classifier` does not touch the injected
  generator at all when the config is `None`/`"perfect"` — so every
  pre-Milestone-8 scenario (which has no `classifier` block) reproduces
  byte-identical output to before this stage existed
  (`tests/integration/test_classifier_survey.py`'s
  `test_*_none_classifier_matches_explicit_perfect` tests confirm this for
  all three surveys).
- `mode="imperfect"` — for each detected call, in order: (1) a **recall**
  draw retains the call with probability `ClassifierCfg.recall`, else drops
  it (label `-1`); (2) a **confusion** draw, on retained calls only,
  relabels to a uniformly-random *different* species with probability
  `ClassifierCfg.confusion`. See
  `forest_acoustics.sensors.classifier.apply_classifier`'s docstring for the
  exact, order-sensitive draw sequence.

`apply_classifier` is wired into all three survey pipelines
(`simulation.survey.run_static_survey`, `simulation.uav_survey.run_uav_survey`,
`simulation.ugv_survey.run_ugv_survey`) as a config-gated stage that runs
once per (site/waypoint, occasion) on that occasion's already-detected
calls, using the dedicated `"classifier"` named RNG stream (the eighth
`SeedManager` stream, previously unused by any real survey pipeline — see
`docs/reproducibility.md`). The detection history fed to ecological
inference and richness/occupancy metrics uses the *classified* (possibly
dropped or relabeled) species index, not the true one — so an imperfect
classifier can both lower apparent richness (dropped calls) and inject
false species records (confused calls), exactly the CLAUDE.md-required
"classification must be a separate optional stage" / "run with a perfect
classifier to isolate physical sampling effects" contract.

### The Priority-5 structural-robustness study (`experiments.robustness`, `configs/experiments/priority5_robustness.yaml`)

CLAUDE.md's "Priority 5: structural robustness" asks whether the platform
ranking survives model simplifications and structural uncertainty.
`configs/experiments/priority5_robustness.yaml` is a 3 (`platform`:
static/uav/ugv) x 2 (`propagation`: nominal/misspecified) x 2 (`classifier`:
perfect/imperfect) = 12-cell manifest over `pilot_base.yaml`, run through the
unmodified Milestone-5 `run_experiment`/`aggregate_experiment` machinery — no
manifest-schema or runner change was needed. `propagation` perturbs
`acoustics.veg_attenuation_db_per_m`/`acoustics.stochastic_sd_db` (a
parameter-misspecification probe, not a second propagation *model*
implementation — no alternate `propagation_model` string is dispatched on
yet); `classifier` perturbs the new `AcousticsCfg.classifier` block between
`perfect` and `imperfect`.

`forest_acoustics.experiments.robustness` is a thin, read-only analysis
layer over an already-aggregated `aggregated_metrics.parquet` (the same
pattern as `experiments.ablation`/`metrics.pareto.ranking_uncertainty` — it
never touches the simulation engine):

- **`ranking_stability(aggregated, *, perturbation_factor, group_cols=None,
  primary_metric="richness_recall_mean", higher_is_better=True)`** — for
  every group (by default, every other `factor_<name>` combination besides
  the perturbed factor and `factor_platform`), finds the winning platform by
  `primary_metric` at each level of `perturbation_factor` and reports
  `winner_<level>` columns, the set of distinct `winners` observed, and a
  `stable` flag (`True` iff the same platform won at every observed level).
- **`robustness_summary(experiment_dir, *, perturbation_factor, ...)`** — a
  disk-reading convenience wrapper: reads
  `<experiment_dir>/aggregated_metrics.parquet` and calls
  `ranking_stability`.
- **`stability_fraction(stability_df) -> float`** — the headline "how
  robust is the ranking" number: the fraction of groups whose `stable` flag
  is `True`, in `[0, 1]`.

### Reproducibility scripts and performance profile

See "`scripts/` (outside the installable package)" above for the four
Milestone-8 scripts, `docs/experiment_execution.md` for usage, and
`docs/performance.md` for the performance-profile methodology and measured
figures (not rewritten here).

### What Milestone 8 does not add

- No second propagation-model *implementation* — `propagation` in the
  Priority-5 manifest perturbs existing `AcousticsCfg` parameters, not a
  dispatchable alternate model class.
- No alternative disturbance kernel, bout/two-state calling process, animal
  movement, real geospatial raster import, trail-enhanced propagation, or
  hybrid multi-platform coordination — these remain documented extension
  points, not implemented structural alternatives. See
  `docs/extension_points.md` for the full, itemized list of what is
  implemented as a toggle/variant versus merely a documented extension
  point, with a pointer to where each would plug in.
- No automatic, enforced budget matching (still Milestone-5-era scope,
  unchanged — see "Milestone 5 status" above).
- No tagged release — CLAUDE.md reserves this for the human project owner,
  requested explicitly, not for an agent to perform unprompted.

## Definition-of-Done status

CLAUDE.md's "Definition of done" lists twelve things a new researcher must
be able to do. This section states, honestly, which are true today and
which have a caveat — cross-referenced to the module/doc that backs each
claim. Per CLAUDE.md, completion of this software confers no authorship or
coauthorship on any AI system; all scholarly ownership remains with the human
project owner and research team.

| # | CLAUDE.md requirement | Status today |
|---|---|---|
| 1 | Install the package in a fresh environment | **Yes.** `pip install -e ".[dev]"` (or `".[viz]"` for plotting only); no compiled extensions, pure Python + numpy/pandas/pydantic (+ optional matplotlib). See `README.md` "Install". |
| 2 | Select or define a forest scenario | **Yes.** Synthetic terrain/canopy/habitat via `RunConfig.environment`; see `docs/configuration.md`. Imported real DEM/canopy rasters are **not implemented** (documented extension point, `docs/extension_points.md`). |
| 3 | Define species or acoustic guilds | **Yes.** `SpeciesConfig`/`GuildCfg` (occupancy, vertical distribution, calling, source attributes); bundled `configs/species/default_guilds.yaml`. Abundance beyond one-caller-per-occupied-site and animal movement are **not implemented** (`docs/assumptions.md`, `docs/extension_points.md`). |
| 4 | Configure static, UAV, and UGV systems | **Yes**, independently, each with its own validated schema (`StaticStationCfg`, `UAVCfg`, `UGVCfg`) and a real end-to-end survey pipeline. Combined multi-platform dispatch *within one run* is **not implemented** — the experiment matrix instead runs one platform per scenario cell (Milestone 5). |
| 5 | Choose a matched-budget comparison | **Partially.** `ExperimentCfg.budget_type`/a manifest's `budget` factor is recorded as provenance and can be read off every output row, satisfying "every result must state which budget constraint was used." **It is a reported label, not an enforced constraint** — a cell's actual resource use (mission duration, replication count, fleet size, sensor-hours) is not automatically equalized across platforms; a matched network/mission must be constructed by hand today (e.g. `platforms.energy.match_budget_n_stations`). See `docs/assumptions.md` and `docs/configuration.md`. |
| 6 | Execute a seeded Monte Carlo experiment | **Yes.** `forest-acoustics run-experiment MANIFEST` (or `scripts/run_experiment.py`) expands a manifest into a scenario matrix and runs every cell's replications under a `SeedManager`-derived seed tree; identical config + seed reproduces identical output (`docs/reproducibility.md`). |
| 7 | Interrupt and resume the experiment | **Yes.** `forest-acoustics resume DIR` retries only cells missing from `checkpoint.json`; a failed cell is never marked complete, so it is always retried (Milestone 5). |
| 8 | Obtain ecological and operational metrics | **Yes.** `metrics.ecological`/`metrics.operational`/`metrics.disturbance` populate `replication_metrics.parquet`/`aggregated_metrics.parquet` for every real survey path. |
| 9 | Generate platform-selection and Pareto summaries | **Yes.** `experiments.aggregation.platform_comparison`, `metrics.pareto.pareto_front`/`ranking_uncertainty`, `visualization.phase_diagrams.plot_phase_diagram`/`plot_pareto_front` (Milestone 7), plus Milestone 8's `experiments.robustness.ranking_stability`/`stability_fraction` for "is the winner stable under a structural perturbation." |
| 10 | Reproduce the same outputs from the saved manifest | **Yes**, for the four bundled Priority-1/2/3/5 manifests and any user-authored one, via `resolved_manifest.yaml` + `checkpoint.json` + the recorded seeds; `scripts/reproduce_pilots.sh` reproduces the Priority-1/2/3 pilots end to end from a single command. See `docs/reproducibility.md` for the exact determinism guarantees and their scope (e.g. hardware/library-version caveats noted there, not a cross-platform bit-identical guarantee). |
| 11 | Understand every major assumption from the documentation | **Yes, for what is implemented.** `docs/assumptions.md` is the register of deliberate modeling simplifications within implemented models; `docs/extension_points.md` (new, Milestone 8) separately registers what is a documented extension point versus an implemented structural alternative — read both together. |
| 12 | Verify the software through the supplied tests | **Yes.** `pytest` (803 tests as of this documentation pass — see `docs/verification.md` for the current count and the limiting-case-to-requirement map). |

**Honest gaps, summarized** (each detailed above or in the linked doc):
budget matching is a reported label, not an enforced constraint; several
CLAUDE.md Priority-5 "structural alternatives" (alternative disturbance
kernels, bout/two-state calling, real geospatial rasters, trail-enhanced
propagation, a second propagation-model *implementation*) are documented
extension points, not implemented variants — only classifier error and
propagation-parameter misspecification are implemented and manifest-driven;
combined multi-platform dispatch within one run, and hence `hybrid` platform
coordination, is not implemented; per-survey habituation/repeated-exposure
tracking exists only as a standalone analytic function, not wired into a
survey's exposure history.

## Roadmap

Milestones 1-8 are complete (see the per-milestone "status" sections
above). CLAUDE.md's own milestone list ends at Milestone 8 ("robustness and
release"); the only remaining item from that milestone's deliverables is a
**tagged release**, which CLAUDE.md reserves for the human project owner,
made only when explicitly requested — not a task for an agent to perform
unprompted. Beyond that, `docs/extension_points.md` registers the
documented-but-not-yet-implemented structural alternatives (animal
movement, bout/two-state calling, trail-enhanced propagation, real
geospatial raster import, alternate propagation model classes, hybrid
multi-platform coordination, wired-in habituation, enforced budget
matching) as candidate future work, per CLAUDE.md's own "non-goals for the
first implementation" and "later extension" language throughout.

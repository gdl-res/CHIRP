# Reproducibility

This document describes how `forest_acoustics` derives random-number
streams, what a run writes to disk, and exactly which parts of that output
are guaranteed to be byte-identical across repeated runs of an unchanged
configuration.

## Seed derivation model

All randomness in the engine — the Milestone-1 stub path, the Milestone-2
static-survey path, the Milestone-3 UAV-survey path, and the Milestone-4
UGV-survey path — flows through
`forest_acoustics.simulation.seeds.SeedManager`, built on
`numpy.random.SeedSequence`. Nothing in the codebase draws from
`numpy.random`'s global state or the standard-library `random` module.

### Master seed and named streams

A `SeedManager` is constructed from a single integer, `master_seed`
(`config.simulation.master_seed`). From it, 8 independent, named RNG
streams are derived — `STREAM_NAMES`:

```text
landscape, occurrence, movement, calls, propagation, sensor, classifier, routing
```

This is the exact stream list required by `CLAUDE.md`'s "Deterministic
reproducibility" section. Each stream is derived via
`SeedSequence(entropy=master_seed, spawn_key=(0, stream_index))`, where
`stream_index` is the stream's fixed position in `STREAM_NAMES`. Because
`SeedSequence` construction is a pure function of `(entropy, spawn_key)`,
calling `SeedManager.generator(name)` twice — in any order, from any number
of other calls in between — always returns a generator that reproduces the
identical draw sequence.

Only two streams are consumed by the Milestone-1 stub engine path (still
used for configs like `configs/experiments/smoke.yaml` that do not set
`community.species_config`/`platforms.static.config`): `"landscape"` (to
build the placeholder landscape grid) and `"calls"` / `"sensor"` (to build
the stub per-replication metrics).

The Milestone-2 static-survey path
(`forest_acoustics.simulation.survey.run_static_survey`) consumes five of
the eight streams, each exactly once per replication, threaded through a
fixed sequence of consumers so that two runs with an identical config and
`master_seed` are bit-for-bit reproducible:

| Stream | Consumer(s), in order | Notes |
|---|---|---|
| `"landscape"` | `environment.build_environment` (canopy height, then canopy cover) | skipped if the caller passes an already-built `Environment` |
| `"routing"` | `platforms.static.StaticNetwork.build` (station placement) | static siting has no dedicated stream of its own; reusing `"routing"` is a documented MVP choice (station siting is the static-platform analogue of a route-selection policy) |
| `"occurrence"` | `ecology.assign_occupancy`, then `ecology.place_sources` | **one** generator instance obtained via a single `sm.generator("occurrence")` call and passed to both consumers in sequence — calling `sm.generator("occurrence")` twice would return a second generator replaying the identical draw sequence, silently correlating the two stages, so `run_static_survey` deliberately avoids that |
| `"calls"` | `ecology.generate_calls` | draws call counts, emission times, and per-call source attributes |
| `"sensor"` | `acoustics.observe_calls`, once per (occasion, site) pair with eligible calls, in occasion-major/site-minor order | one shared generator instance threaded through every call so the (occasion, site) iteration order fixes the draw sequence |

The Milestone-3 UAV-survey path
(`forest_acoustics.simulation.uav_survey.run_uav_survey`) consumes six of
the eight streams, each exactly once per replication, threaded through a
fixed sequence of consumers:

| Stream | Consumer(s), in order | Notes |
|---|---|---|
| `"landscape"` | `environment.build_environment` | skipped if the caller passes an already-built `Environment`, same as the static path |
| `"occurrence"` | `ecology.assign_occupancy`, then `ecology.place_sources`, over the *full* candidate-waypoint grid | **one** generator instance, reused for both consumers in sequence — same discipline as the static path |
| `"calls"` | `ecology.generate_calls` | over the full simulation duration, same inhomogeneous-Poisson model as the static path |
| `"routing"` | `routing.make_policy(cfg_uav.route_policy).order(...)` | orders the candidate waypoints into a `Route`; `"coverage"`/`"nearest"` are fully deterministic and ignore the generator, `"stratified"` uses it only as a random-permutation fallback when no strata are configured, and `"random"` consumes it fully to draw a permutation |
| `"propagation"` | `disturbance.apply_suppression`, once per visited waypoint, in visitation order | **one** generator instance threaded across every visited waypoint's thinning draw. `"propagation"` was chosen because it is otherwise idle in this pipeline (the *acoustic* propagation stochasticity inside `observe_calls` is still drawn from `"sensor"`, matching the static path's own convention); `"movement"` is reserved for a future animal-movement model and `"classifier"` for a future classifier stage, so neither was repurposed here |
| `"sensor"` | `acoustics.observe_calls`, once per visited waypoint with eligible calls, in visitation order | one shared generator instance, same convention as the static path; receives the UAV's mode-dependent `platform_noise_db` (`self_noise_db(cfg_uav, wp.mode)`) as an additional argument, which does not change stream usage |

`plan_mission` (the mission/route-truncation step) and the arrival-time
reconstruction that follows it are pure functions of `(cfg_uav, env, route)`
and consume no random stream. The mission timeline starts at
`UAVCfg.launch_time_s` (default `21600.0` s = 06:00), so every downstream
disturbance/detection draw for a given replication is additionally a
function of that fixed launch offset, not of wall-clock time.

The Milestone-4 UGV-survey path
(`forest_acoustics.simulation.ugv_survey.run_ugv_survey`) consumes five of
the eight streams, each exactly once per replication (with `"landscape"`
drawn from twice, see below), threaded through a fixed sequence of
consumers:

| Stream | Consumer(s), in order | Notes |
|---|---|---|
| `"landscape"` (1st draw) | `environment.build_environment` | skipped if the caller passes an already-built `Environment`, same as the static/UAV paths |
| `"landscape"` (2nd draw) | `environment.build_traversability_graph` (synthetic obstacle-mask placement) | a **second, independent** `numpy.random.Generator` instance obtained from the same `"landscape"` `SeedSequence` via a fresh `sm.generator("landscape")` call — traversability obstacles are part of the environment's ground truth (the same physical landscape `build_environment` already generated terrain/canopy/habitat for), not a platform- or mission-specific random effect, so this pipeline reuses `"landscape"` rather than drawing from another stream. This generator does not share draw state with whichever generator `build_environment` used internally, but is itself deterministically reproducible given the same `master_seed`/replication |
| `"occurrence"` | `ecology.assign_occupancy`, then `ecology.place_sources`, over the *full* candidate-waypoint grid | **one** generator instance, reused for both consumers in sequence — same discipline as the static/UAV paths |
| `"calls"` | `ecology.generate_calls` | over the full simulation duration, same inhomogeneous-Poisson model as the static/UAV paths |
| `"propagation"` | `disturbance.apply_suppression`, once per visited waypoint, in visitation order | **one** generator instance threaded across every visited waypoint's thinning draw — the same "otherwise idle in this pipeline" rationale as the UAV path (the *acoustic* propagation stochasticity inside `observe_calls` is still drawn from `"sensor"`) |
| `"sensor"` | `acoustics.observe_calls`, once per visited waypoint with eligible calls, in visitation order | one shared generator instance, same convention as the static/UAV paths; receives the UGV's recording-mode `platform_noise_db` (`ugv_self_noise_db(cfg_ugv, "recording")`) and its payload-dependent `sensor_gain_db` (`mission.sensor_quality_db`) as additional arguments, neither of which changes stream usage |

Unlike the UAV path, the UGV-survey path consumes **no `"routing"` stream
draw at all**: `plan_ugv_mission` takes the raw, unordered candidate
`StationLayout` directly and performs its own deterministic (non-random)
greedy nearest-neighbor tour over graph cost internally — there is no `gen`
parameter on that function. `UGVCfg.route_policy` is carried through to
output provenance but does not consume or affect any random stream (see
`docs/architecture.md`'s "Milestone 4 status"). `"movement"` remains
reserved for a future animal-movement model and `"classifier"` for a future
classifier stage, unconsumed by any of the three real survey paths.

Each visited UGV waypoint has three sequential timeline stages after
transit completes: arrival (`mission.arrival_times_s[i]`, mission-clock
seconds from `t=0`), settling (`cfg_ugv.settling_time_s`), then recording
(`cfg_ugv.dwell_s`). Behavioral disturbance (`apply_suppression`) is
evaluated at the arrival time, but the recording window offered to calls is
`[t_arrival + settling_time_s, t_arrival + settling_time_s + dwell_s)` — the
settling stage is a deliberate head start on disturbance recovery before any
call is offered to the sensor (see `docs/architecture.md`).

The remaining stream (`classifier`) is not yet consumed by any implemented
module; it exists in the API so a later milestone can adopt it without
changing the stream-derivation contract or colliding with any other stream.
`movement` is likewise unconsumed by any of the three real survey paths.

### Replications

`SeedManager.replication(rep_id)` returns a new child `SeedManager` whose
streams are derived from `SeedSequence(entropy=master_seed, spawn_key=(1,
rep_id, stream_index))`. This key prefix (`1`, the replication tag) is
disjoint from the master-stream prefix (`0`), so a replication's streams
never collide with the top-level manager's own streams or with any other
replication's streams — derivations are pure functions of
`(master_seed, tag, index)`, independent of call order.

`SeedManager.replication_seed()` returns a single stable `uint32` derived
from the replication's own seed sequence (`spawn_key=(1, rep_id)` with no
stream index), suitable for recording in the `seed` provenance column of an
output row.

### What this buys you

- Two runs with the same `master_seed` and the same code produce the same
  draws from every stream, regardless of which streams happen to be
  consumed in which order.
- Replications are mutually independent Monte Carlo streams, not just
  re-seeded continuations of one stream.
- Adding a new consumer of an existing named stream elsewhere in the engine
  cannot perturb any other stream's output.

## Output and provenance artifacts

Every call to `forest_acoustics.simulation.engine.run_simulation` writes a
standard tree under its output directory (default:
`<experiment.output_dir>/<run_id>/`, see "Run identifier" below):

```text
<output_dir>/
├── manifest.json
├── resolved_config.yaml
├── software_environment.txt
├── replication_metrics.parquet
├── aggregated_metrics.parquet
├── scenario_table.parquet
├── failures.parquet
├── observations.parquet    # static-, UAV-, and UGV-survey runs only
├── logs/
├── checkpoints/
└── figures/
```

`logs/`, `checkpoints/`, and `figures/` are created empty
(`forest_acoustics.io.results.create_output_tree`); nothing is written into
them yet — no persistent log file, checkpoint, or figure is produced by any
of the four engine paths. `observations.parquet` is written by the static-
survey path (Milestone 2), the UAV-survey path (Milestone 3), and the
UGV-survey path (Milestone 4); it is absent for runs that take the
Milestone-1 stub path.

### `manifest.json`

Written by `forest_acoustics.io.metadata.write_manifest`. Fields:

- `run_id` — see below.
- `master_seed`
- `simulator_version` — the installed `forest_acoustics` package version.
- `status`
- `created_utc` — an ISO-8601 UTC timestamp, generated at write time.
- `config` — the full resolved configuration as a JSON-compatible dict.

Keys are written sorted, with indent 2. **This file is intentionally not
byte-stable across runs**: `created_utc` changes on every invocation even
when the configuration is unchanged. This is the one place a wall-clock
value is allowed to appear in provenance output — it exists for human/audit
purposes and must never leak into the parquet metric tables.

### `resolved_config.yaml`

Written by `forest_acoustics.config.loading.dump_resolved_config`: the
fully-resolved `RunConfig` (defaults merged with user overrides) serialized
as YAML with sorted keys and block style. Given an unchanged `RunConfig`,
repeated calls produce byte-identical output.

### `software_environment.txt`

Written by `forest_acoustics.io.metadata.write_software_environment`: one
`key: value` line per entry, sorted by key. Includes the Python version,
platform string, the `forest_acoustics` version, and the installed version
of each of `numpy`, `pandas`, `pyarrow`, `pydantic`, `pyyaml`, `click` (a
package that is not installed is silently omitted rather than raising).

### The parquet tables

Written by `forest_acoustics.io.results`. Every row in
`replication_metrics`, `scenario_table`, and `aggregated_metrics` (and any
row eventually written to `failures`) starts with the same 8 provenance
columns, `PROVENANCE_COLUMNS`:

```text
scenario_id, replication_id, seed, platform, policy, budget_type, simulator_version, status
```

followed by any additional metric-specific columns, added in **sorted
alphabetical order** after the provenance columns. Row order is also
deterministic: `replication_metrics` and `failures` are sorted by
`(scenario_id, replication_id)`; `scenario_table` and `aggregated_metrics`
are sorted by `scenario_id`. This column/row-ordering discipline, not
incidental pandas/pyarrow default behavior, is what makes repeated writes
of the same logical rows produce byte-identical parquet files.

- **`replication_metrics.parquet`** — one row per `(platform, replication)`.
  On the Milestone-1 stub path (one row per enabled platform per
  replication), the metric columns are the stub placeholders
  `mean_landscape`, `stub_detection_rate`, `stub_n_events` (see
  `docs/architecture.md` for why these are explicitly non-scientific). On
  the Milestone-2 static-survey path (`platform="static"` only), the metric
  columns are real: the operational tallies from `SurveyResult.operational`
  (`recording_time_s`, `sensor_hours`, `energy_wh`, `data_gb`, `n_sites`,
  `n_occasions`, `n_calls`, `n_detections`) plus the ecological metrics from
  `forest_acoustics.metrics.compute_ecological_metrics` (`observed_richness`,
  `true_richness`, `richness_recall`, `occupancy_rmse`,
  `rare_species_detection_probability`, `false_absence_rate`,
  `canopy_ground_detection_ratio`, `vertical_guild_bias`,
  `habitat_effect_bias`, `habitat_effect_sign_recovery`). On the Milestone-3
  UAV-survey path (`platform="uav"` only), the same ecological metric
  columns are populated from the same `compute_ecological_metrics` call
  (fit against a `K=1`-occasion `DetectionHistory`, see
  `docs/architecture.md`'s "K=1 occupancy caveat"), and the operational
  columns instead come from `UAVSurveyResult.operational`/`mission.log`:
  `distance_m`, `flight_time_s`, `recording_time_s`, `energy_wh`,
  `sensor_hours`, `waypoints_visited`, `waypoints_planned`, `n_sites`,
  `n_occasions` (always `1`), `n_calls`, `n_detections`,
  `returned_to_base`, `area_m2`. On the Milestone-4 UGV-survey path
  (`platform="ugv"` only), the same ecological metric columns are again
  populated from the same call (same `K=1` caveat), and the operational
  columns come from `UGVSurveyResult.operational`/`mission.log`:
  `distance_m`, `travel_time_s`, `settling_time_s`, `recording_time_s`,
  `energy_wh`, `sensor_hours`, `waypoints_visited`, `waypoints_planned`,
  `waypoints_inaccessible`, `effective_speed_ms`, `sensor_quality`,
  `n_sites`, `n_occasions` (always `1`), `n_calls`, `n_detections`,
  `returned_to_base`.
- **`aggregated_metrics.parquet`** — one row per platform (`("static",)` on
  the static-survey path, `("uav",)` on the UAV-survey path, `("ugv",)` on
  the UGV-survey path, or every enabled platform on the stub path), with the
  same metric columns mean-aggregated across that platform's replications.
  `replication_id` and `seed` are `null` on these rows (they summarize an
  entire platform, not one replication).
- **`scenario_table.parquet`** — one row summarizing the whole run. On the
  stub path: `platform="all"`, plus `priority`, `n_platforms`,
  `replications`, `grid_nx`, `grid_ny` (the placeholder landscape grid's
  cell dimensions). On the static-survey, UAV-survey, and UGV-survey paths:
  `platform="static"`, `"uav"`, or `"ugv"` respectively, `n_platforms=1`,
  plus the same `priority`/`replications`/`grid_nx`/`grid_ny` fields (grid
  dimensions here come from the real `Environment` grid).
- **`observations.parquet`** — written by the static-survey path
  (`forest_acoustics.simulation.survey.build_observation_rows`), the
  UAV-survey path
  (`forest_acoustics.simulation.uav_survey.build_uav_observation_rows`), and
  the UGV-survey path
  (`forest_acoustics.simulation.ugv_survey.build_ugv_observation_rows`), all
  via `forest_acoustics.io.results.write_observations` and all producing the
  identical column schema: one row per `(species_id, site_id,
  occasion_index)` triple (aggregated, not one row per raw call event) with
  columns `species_id`, `site_id`, `occasion_index`, `occasion_time_s`,
  `detected`, `z_true`, `habitat_covariate`. On the UAV and UGV paths,
  `site_id` is restricted to *visited* waypoints only (unvisited candidates
  and, for the UGV path, inaccessible sites are never written), there is
  exactly one `occasion_index` (`0`) per site (`K = 1`, see
  `docs/architecture.md`), and `occasion_time_s` is a fixed placeholder
  (`0.0`) rather than a meaningful wall-clock value (see
  `forest_acoustics.simulation.uav_survey`'s and `ugv_survey`'s module
  docstrings for why: with one occasion per replication and a distinct real
  arrival time per site, no single scalar would be more meaningful). It does
  **not** carry `PROVENANCE_COLUMNS` on any path (it is occasion-level
  ecological observation data, not a scenario/replication-metric/failure
  row; join it to `replication_metrics.parquet`/`manifest.json` via the
  run's output directory if platform-comparison provenance is needed).
  **Only replication 0's rows are written**, even when
  `simulation.replications > 1` — see "Observations are from replication 0
  only" below.
- **`failures.parquet`** — always written, even when empty, with
  `PROVENANCE_COLUMNS` plus an `error` column, so downstream aggregation
  code can rely on the schema being present regardless of whether any run
  failed. None of the four engine paths currently populates this table
  (there is no failure-handling logic yet beyond config validation, which
  raises before any output tree is written).

### Observations are from replication 0 only

`_run_static_survey_replications`, `_run_uav_survey_replications`, and
`_run_ugv_survey_replications` (`forest_acoustics.simulation.engine`) each
call their respective `build_observation_rows` function only when
`replication_id == 0`, and write exactly those rows to
`observations.parquet` regardless of how many replications the run has.
This is a documented Milestone-2 choice (carried forward unchanged for the
Milestone-3 UAV path and the Milestone-4 UGV path), not a silent truncation:
writing every replication's occasion-level table would multiply
`observations.parquet`'s size by `replications`, for data that
`replication_metrics.parquet`'s per-replication columns already summarize.
Replication 0 is itself fully deterministic given the run's `master_seed`
(it is `seed_manager.replication(0)`), so `observations.parquet` is
reproducible like every other artifact here — it just does not represent
every replication.

### Run identifier

`forest_acoustics.simulation.engine.make_run_id(cfg)` computes the run ID as
the first 12 hex characters of the SHA-256 digest of the resolved
configuration, serialized as JSON with sorted keys and no extra whitespace.
Since `master_seed` is itself a field of the resolved config, the run ID is
implicitly a function of both configuration and seed — no timestamp or
other non-deterministic input is used. The same configuration therefore
always yields the same run ID, and (unless `--output-dir`/`output_dir` is
given explicitly) the same default output directory,
`<experiment.output_dir>/<run_id>/`.

## Determinism guarantees

Given an unchanged `forest_acoustics` installation, an unchanged resolved
configuration (including `master_seed`), and repeated invocations of
`run_simulation`:

- **Byte-identical**: `replication_metrics.parquet`, `aggregated_metrics.parquet`
  content (all draws come only from `SeedManager`-derived generators; column
  and row order are deterministically constructed as described above). This
  holds equally for the Milestone-1 stub path, the Milestone-2 static-survey
  path, the Milestone-3 UAV-survey path, and the Milestone-4 UGV-survey
  path.
- **Byte-identical**: `observations.parquet` (static-survey, UAV-survey, and
  UGV-survey paths) — replication 0's draws are a pure function of
  `master_seed` and the resolved config, and row order is fixed (species
  outer, then site, then occasion; see `build_observation_rows` /
  `build_uav_observation_rows` / `build_ugv_observation_rows`).
- **Byte-identical**: `resolved_config.yaml` (pure function of the resolved
  config).
- **Stable but not necessarily row-order-comparable without sorting**:
  `scenario_table.parquet` and `failures.parquet` follow the same
  column-ordering discipline; `scenario_table` in particular is
  deterministic content-wise since it always produces exactly one scenario
  row.
- **Not byte-stable**: `manifest.json`, solely because of its `created_utc`
  timestamp. Every other field in the manifest (`run_id`, `master_seed`,
  `simulator_version`, `status`, `config`) is deterministic.
- **Not tracked for byte-stability**: `software_environment.txt` is
  deterministic for a fixed installed environment, but will naturally
  differ across machines/environments with different installed package
  versions — that is its intended purpose (recording what actually
  produced a given run), not a reproducibility target in itself.

These guarantees are enforced by two executable self-checks that run the
smoke scenario twice into independent temporary directories and compare the
resulting tables after sorting by `["platform", "replication_id"]`:

- `scripts/verify_installation.py` (`run_checks()`), runnable directly:
  ```bash
  python scripts/verify_installation.py
  ```
- `forest-acoustics verify`, the CLI-wrapped version of the same idea (a
  single run into a temporary directory, checking that `manifest.json`,
  `replication_metrics.parquet`, and `resolved_config.yaml` exist).

Both also assert that `make_run_id` is stable across repeated loads of the
same config file.

## Experiment-level reproducibility

Milestone 5's experiment-batch layer (`forest_acoustics.experiments`, see
`docs/architecture.md`'s "Milestone 5 status" and `docs/output_schema.md`)
is built entirely on top of the single-run determinism guarantees above —
each scenario cell is just a `RunConfig`, executed through the unmodified
`run_simulation`. The additional guarantees specific to the batch layer:

- **Deterministic scenario order and ids.** `experiments.matrix.generate_scenarios`
  iterates a manifest's `factors` in Cartesian-product order, always
  producing the same list of cells (same order, same `factor_levels`) for
  an unchanged manifest. Each cell's `scenario_id` is the first 12 hex
  characters of the SHA-256 digest of its `factor_levels` dict, serialized
  with sorted keys — stable regardless of Python dict iteration order, and
  verified stable across repeated calls to `generate_scenarios` for the
  same manifest
  (`tests/unit/test_experiment_matrix.py::test_generate_scenarios_scenario_ids_unique_and_stable`,
  `::test_scenario_id_stable_regardless_of_factor_levels_dict_order`).
- **Per-cell determinism.** Every cell's own randomness follows the same
  `SeedManager` discipline as a standalone run (see "Seed derivation model"
  above): two independent fresh batches of the same manifest into different
  output directories produce byte-identical `scenario_table.parquet` and
  byte-identical per-cell `replication_metrics.parquet` content
  (`tests/integration/test_experiment_runner.py::test_reproducibility_two_fresh_runs_identical`).
- **Checkpoint/resume idempotence.** `checkpoint.json` is written
  atomically (`simulation.checkpoint.write_checkpoint`: temp file +
  `os.replace`), so a process killed mid-write never leaves it corrupt for
  a later `resume` to read. Marking an already-completed `scenario_id`
  completed again is a no-op on content. Resuming a batch in which every
  cell already succeeded re-writes the same `checkpoint.json` content and
  skips every cell (no cell is re-executed); resuming a batch with a failed
  cell retries only that cell, since a failed cell is never added to
  `checkpoint.json` in the first place — see
  `tests/integration/test_experiment_runner.py::test_resume_reruns_only_missing_cell`
  and `::test_failed_cell_recorded_and_recovered_on_resume`.
- **Only `manifest.json`'s `created_utc` is non-deterministic**, exactly as
  for a single run — every other field of the experiment-level
  `manifest.json` (`run_id`, `master_seed`, `simulator_version`, `config`,
  `name`, `n_scenarios`, `n_completed`, `n_failed`) is a pure function of
  the resolved manifest and the batch's outcome, and `status` only depends
  on whether any cell failed, not on wall-clock timing.
- **All experiment-level parquet tables are fully deterministic** in both
  content and column order: `replication_metrics.parquet`,
  `aggregated_metrics.parquet`, and `platform_comparison.parquet` build their
  column order from explicit ordered lists throughout — the provenance columns
  come from a fixed ordered tuple (`experiments.aggregation._NON_METRIC_COLUMNS`,
  matching `io.results.PROVENANCE_COLUMNS`) and the remaining metric/factor
  columns are sorted — so none of them depends on `PYTHONHASHSEED`.

## Implementation note: lazy `engine`/`survey`/`uav_survey`/`ugv_survey` exports

`forest_acoustics.simulation.__init__` imports the lightweight `records`,
`seeds`, and `state` submodules eagerly, but exposes `run_simulation`,
`make_run_id`, `SurveyResult`, `run_static_survey`, `build_observation_rows`,
`UAVSurveyResult`, `run_uav_survey`, `build_uav_observation_rows`,
`UGVSurveyResult`, `run_ugv_survey`, and `build_ugv_observation_rows`
**lazily**, via a module-level `__getattr__` (PEP 562). This is purely an
internal fix for a module-import cycle (`forest_acoustics.acoustics` imports
`forest_acoustics.simulation.records`, and
`forest_acoustics.simulation.engine`/`survey`/`uav_survey`/`ugv_survey`
import `forest_acoustics.acoustics`; importing
`engine`/`survey`/`uav_survey`/`ugv_survey` eagerly from
`simulation.__init__` would make that circular whenever `acoustics` is the
first module a process imports) — it does not change reproducibility
behavior or the public API: `from forest_acoustics.simulation import
run_simulation` (and the other lazily-exported names) still works
identically to a normal eager import.

## Reproducing a run from saved output

Given a completed run's output directory, the exact configuration that
produced it is recoverable from either:

- `resolved_config.yaml` — feed it back in directly as a "user" config to
  `load_config` (it will deep-merge onto `configs/defaults/base.yaml`
  harmlessly, since every field is already fully specified and will simply
  override the corresponding default with itself), or
- `manifest.json`'s `config` field, which contains the same resolved
  configuration as a JSON-compatible dict.

Re-running that configuration with `forest-acoustics run
<resolved_config.yaml>` reproduces the same `run_id` and, per the
determinism guarantees above, byte-identical `replication_metrics.parquet`
and `aggregated_metrics.parquet` content (a new `manifest.json` will be
written with a fresh `created_utc`, but every other field will match).
`software_environment.txt` will only match if run in an environment with
identical package versions.

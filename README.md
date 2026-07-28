# forest-acoustics

A simulation framework for comparing three forest acoustic-monitoring
strategies — persistent static acoustic stations, unmanned aerial vehicles
(UAVs), and unmanned ground vehicles (UGVs) — under a shared, coupled model
of forest environment, animal calling behavior, acoustic propagation, and
platform observation. See `CLAUDE.md` for the full project specification,
scientific scope, and milestone plan.

**Current status: Milestone 6 (the disturbance study).**
Configuration loading/validation, deterministic seed management,
provenance/result I/O, and the CLI (Milestone 1) are implemented and tested.
On top of that, real, end-to-end surveys are implemented for all three
platforms: a **static acoustic station network** (Milestone 2), a mobile
**UAV** survey with waypoint routing, energy-feasible mission planning, and
platform-induced behavioral disturbance (Milestone 3), and a
traversability-graph-constrained **UGV** survey with inaccessible-target
reporting, settling/dwell staging, and payload-coupled speed/energy/sensor
tradeoffs (Milestone 4) — each running the same coupled
environment → occupancy/sources/calls → acoustic detection → ecological
inference pipeline. Milestone 5 adds the **experiment-batch layer** on top:
a scenario matrix (a base config crossed with named factors/levels) expands
into many independent per-cell runs, executed with per-cell failure capture,
checkpointing, and resumability, then aggregated into a platform-comparison
table — the platform-selection / phase-diagram input CLAUDE.md's Priority-1
research questions call for. Milestone 6 adds the **disturbance study**:
behavioral suppression (thinning the calling process) and acoustic masking
(the platform's self-noise raising the detection floor) are now
independently toggleable; a mobile platform's disturbance clock now starts
when it enters an approach radius during transit, not only on arrival;
closed-form effective-recording-time/minimum-settling-time analytics and
repeated-exposure/habituation analysis quantify the settling-vs-recovery
tradeoff; and the bundled `priority2_disturbance.yaml` manifest produces
interpretable recovery curves through the unmodified Milestone-5 runner.
Combined multi-platform dispatch *within one run*, per-survey habituation
tracking, causal ablations, and Pareto/sensitivity analysis are not
implemented yet. See `docs/architecture.md` for exactly what is real today
versus planned, and `docs/assumptions.md` for the modeling simplifications
in what is real.

## Install

Requires Python >= 3.11. From the repository root, in an editable
development install with test/lint/type-check dependencies:

```bash
pip install -e ".[dev]"
```

## Quickstart

The package installs a `forest-acoustics` command-line interface:
`validate-config`, `run`, `verify` (single scenarios), and
`run-experiment`, `resume`, `aggregate` (experiment batches — see
"Experiment quickstart" below).

### Milestone-1 smoke scenario

A tiny, fast, fully deterministic scenario that exercises config → seeds →
I/O → provenance without running any real ecological/acoustic model (its
`community.species_config`/`platforms.static.config` are left unset, so the
engine falls back to the Milestone-1 stub path):

```bash
forest-acoustics validate-config configs/experiments/smoke.yaml
forest-acoustics run configs/experiments/smoke.yaml
```

### Milestone-2 static-station survey

The bundled `configs/experiments/m2_static.yaml` scenario runs the real
static-station survey — a four-guild synthetic community over a 400 m x
400 m forest, sampled by a 16-station grid network:

```bash
forest-acoustics run configs/experiments/m2_static.yaml
```

This validates the configuration, runs the coupled
environment → ecology → acoustics → detection pipeline once per replication
(2 replications by default), and prints the output directory it wrote to.
By default, results go to `<experiment.output_dir>/<run_id>/` as resolved
from the config (for this scenario, under `results/m2_static/`); pass
`-o/--output-dir DIR` to override the destination. In addition to the
standard output tree (see below), this scenario writes
`observations.parquet` (one row per species/site/occasion) and populates
real ecological metrics (richness recall, occupancy RMSE, rare-species
detection probability, vertical-guild bias, ...) and operational metrics
(recording time, sensor-hours, energy, data volume, ...) instead of the
Milestone-1 `stub_*` placeholders.

The same `StaticStationCfg` schema supports a **budget-matched** network
(fewer stations, same per-station schedule) alongside the **full-reference**
network above — e.g. `platforms/energy.match_budget_n_stations` derives
`n_stations=6` (36 sensor-hours) as the equal-sensor-hours match for the
bundled 16-station/96-sensor-hour default. See `docs/configuration.md` for
the static-station schema and `docs/architecture.md` for how full vs.
budget-matched networks are expected to be compared.

### Milestone-3 UAV survey

The bundled `configs/experiments/m3_uav.yaml` scenario runs a mobile UAV
survey over the same kind of forest and community, with behavioral
disturbance enabled:

```bash
forest-acoustics run configs/experiments/m3_uav.yaml
```

The UAV plans an energy-feasible route over a candidate-waypoint grid and
**always returns to base without violating its return reserve**; on the
default 200 Wh / 0.2-reserve battery it is endurance-limited to ~5 of 12
waypoints. At each visited waypoint it records for `dwell_s` at its launch
time of day (default dawn, `launch_time_s`), the surrounding calls are
suppressed by the approaching platform (behavioral disturbance, thinning the
call set), and detection uses the mode-dependent self-noise (hover is noisier
than a landed/perched recording, which enters the SNR via `observe_calls`'s
`platform_noise_db`). Because a single short pass samples far fewer
site-occasions than a persistent static network, the UAV recovers lower
richness — the expected short-endurance-sampling outcome. Outputs add UAV
mission metrics (distance, flight time, energy, waypoints visited/planned,
returned-to-base) alongside the same ecological metrics as the static path.
See `docs/configuration.md` for the `UAVCfg`/`DisturbanceCfg` schemas and
`docs/architecture.md` for the UAV-survey data flow.

### Milestone-4 UGV survey

The bundled `configs/experiments/m4_ugv.yaml` scenario runs a slow,
traversability-constrained ground-robot survey:

```bash
forest-acoustics run configs/experiments/m4_ugv.yaml
```

The environment gains a **traversability graph**: each cell has a
traversability score, obstacles and dense vegetation make some cells
impassable, and the UGV can only travel along a weighted 8-connected graph of
passable cells (shortest paths by Dijkstra). The UGV snaps candidate sites to
graph nodes, **reports as inaccessible** any target it cannot reach from base,
routes over graph distances, and — being slow but long-endurance — settles and
records for a long dwell at each reachable site before returning within its
reserve. Its larger payload trades mobility for sensing: a heavier payload
lowers effective speed and raises drive energy (`ugv_effective_speed_ms`,
`ugv_drive_power_w`) but adds a sensor-quality SNR bonus
(`ugv_sensor_quality_db`), and the long dwell plus quiet stationary recording
lets disturbance-suppressed calling recover during the recording window.
Outputs add UGV mission metrics (distance, travel/settling/recording time,
energy, waypoints visited/planned/**inaccessible**, effective speed, sensor
quality) alongside the same ecological metrics.

Payload and sensor **ablations** are config-driven: set
`sensor_quality_gain_per_kg: 0` for an equal-sensor comparison (vs. a positive
value for a payload-realistic sensor), toggle `sensor.array_size` for an
array-equipped payload, and vary `payload_mass_kg` for the mobility/energy
tradeoff. See `docs/configuration.md` for the `UGVCfg`/`TraversabilityCfg`
schemas.

### Milestone-5 experiment quickstart: the Priority-1 pilot

The bundled `configs/experiments/priority1_pilot.yaml` manifest runs a 3
(`platform`: static/uav/ugv) x 2 (`traversability`: high/low) x 2 (`budget`:
equal_time/equal_cost) = 12-cell scenario matrix, comparing all three
platforms head-to-head on the same small forest and community:

```bash
forest-acoustics run-experiment configs/experiments/priority1_pilot.yaml
```

This expands the manifest into its 12 cells, runs each one through the
same single-run pipeline used above (with per-cell failure capture and
checkpointing), and by default aggregates the results into
`replication_metrics.parquet`, `aggregated_metrics.parquet`, and
`platform_comparison.parquet` under `results/priority1_pilot/` (pass
`-o/--output-dir DIR` to redirect it). If interrupted partway through:

```bash
forest-acoustics resume results/priority1_pilot
```

`resume` skips every cell already recorded complete and retries only the
rest (a cell that previously failed is always retried, never skipped). To
(re-)compute just the aggregation stage, e.g. under a different comparison
metric, without re-running any simulation:

```bash
forest-acoustics aggregate results/priority1_pilot --primary-metric occupancy_rmse --lower-is-better
```

`platform_comparison.parquet` is the platform-selection / phase-diagram
table: for every combination of the non-platform factors
(`traversability` x `budget`), it reports each platform's mean primary
metric and picks a winner. Running the bundled pilot reproduces the
expected Priority-1 pattern: static and the UGV both reach full richness
recall in high-traversability terrain, the UGV degrades where low
traversability isolates sites, and the UAV recovers less recall everywhere
(a single short, endurance-limited pass samples far fewer site-occasions
than a persistent network) — `static` wins every factor combination. The
`budget` factor is a reported `experiment.budget_type` label only in this
pilot, not yet an enforced resource constraint (see `docs/configuration.md`
and `docs/architecture.md`). See `docs/experiment_execution.md` for the
full task-oriented guide (writing a manifest, authoring factor overrides,
choosing a primary metric) and `docs/output_schema.md` for every file's
schema.

### Milestone-6 disturbance-study quickstart

The bundled `configs/experiments/priority2_disturbance.yaml` manifest runs
an 18-cell UGV-only scenario matrix (3 settling levels x 3 disturbance
amplitudes x 2 recovery-time constants) studying how settling time trades
off against disturbance recovery:

```bash
forest-acoustics run-experiment configs/experiments/priority2_disturbance.yaml
```

Read the resulting recovery curve — and overlay the closed-form analytic
curve, without re-running anything — via `forest_acoustics.metrics.disturbance`:

```python
from forest_acoustics.metrics.disturbance import (
    analytic_recovery_curve,
    recovery_curve_from_experiment,
)

measured = recovery_curve_from_experiment("results/priority2_disturbance")
analytic = analytic_recovery_curve(amplitude=0.9, recovery_time_s=1200.0,
                                    settling_times_s=[0, 300, 1200])
```

Three things changed under the hood to make this study meaningful:
**effective recording time** (`effective_recording_time_s`/
`effective_recording_fraction`, math-model §13) closes the integral of
post-arrival recovery over a recording window, quantifying how much of a
disturbed recording was captured at near-baseline activity; **behavioral
suppression and acoustic masking now toggle independently**
(`disturbance.behavioral_suppression` thins the calling process,
`disturbance.masking` gates the platform's self-noise into the detection
floor — all four combinations are reachable); and **disturbance onset now
starts on approach-radius entry**, not only at the recording waypoint, so a
mobile platform's recovery clock reflects the whole transit, not just the
dwell. See `docs/experiment_execution.md`'s Priority-2 worked example and
`docs/configuration.md`'s "Milestone-6 additions" for the full detail.

### Installation self-checks

Run the built-in installation self-check. `forest-acoustics verify` runs the
smoke scenario once into a temporary directory and confirms the expected
provenance artifacts are produced:

```bash
forest-acoustics verify
```

A stricter check, `scripts/verify_installation.py`, runs the smoke scenario
twice into independent temporary directories and additionally confirms the
two runs produce byte-identical result tables:

```bash
python scripts/verify_installation.py
```

General help and versioning:

```bash
forest-acoustics --help
forest-acoustics --version
```

## Where results go

Each single run (`forest-acoustics run`) writes a standard output tree —
`manifest.json`, `resolved_config.yaml`, `software_environment.txt`, the
result tables (`replication_metrics.parquet`, `aggregated_metrics.parquet`,
`scenario_table.parquet`, `failures.parquet`), and empty `logs/`,
`checkpoints/`, `figures/` subdirectories — under the run's output
directory. Static-, UAV-, and UGV-survey runs additionally write
`observations.parquet`. See `docs/reproducibility.md` for the full schema
and the determinism guarantees that apply to it.

An experiment batch (`forest-acoustics run-experiment`) writes one such
tree per scenario cell under `cells/<scenario_id>/`, plus a
batch-level `manifest.json`, `resolved_manifest.yaml`, `scenario_table.parquet`,
`checkpoint.json`, `failures.parquet`, and (after aggregation)
`replication_metrics.parquet`, `aggregated_metrics.parquet`, and
`platform_comparison.parquet` at the top of its own output directory. See
`docs/output_schema.md` for the full experiment-batch schema and
`docs/experiment_execution.md` for how to produce it.

## Tests

```bash
pytest
```

614 tests currently pass across `tests/unit/`, `tests/integration/`,
`tests/regression/`, and `tests/verification/` (limiting-case and
invariant checks — propagation-distance monotonicity, detection-increases-
with-SNR, stations-don't-move, continuous-recording-covers-at-least-as-
much-time, more-stations-improves-richness-recall, occupancy-estimate
recovery, checkpoint/resume idempotence, effective-recording-time matches
its closed form, independent masking/suppression toggles, and more; see
`docs/verification.md`).

## Documentation

- `docs/architecture.md` — module map, the per-platform survey data flows,
  the Milestone-5 experiment-batch data flow, and what is implemented vs.
  planned.
- `docs/configuration.md` — full configuration schema (species/sensor/
  static-station/UAV/UGV/traversability schemas plus the Milestone-5
  `ExperimentManifest` schema), defaults, units, and validation rules.
- `docs/experiment_execution.md` — task-oriented guide to writing an
  experiment manifest and running/resuming/aggregating a scenario matrix.
- `docs/output_schema.md` — the experiment-batch output-directory schema
  (manifest, checkpoint, per-cell trees, aggregated tables).
- `docs/reproducibility.md` — seed derivation, output/provenance schema,
  and determinism guarantees (single-run and experiment-batch).
- `docs/verification.md` — the limiting-case and invariant checks in
  `tests/verification/` and what each one guarantees.
- `docs/assumptions.md` — the register of explicit modeling simplifications
  (behavioral suppression, masking, approach disturbance, effective
  recording time, and the main MVP assumptions carried from earlier
  milestones), per CLAUDE.md's "Transparent assumptions" requirement.
- `CLAUDE.md` — full project specification and milestone plan.

# forest-acoustics

A simulation framework for comparing three forest acoustic-monitoring
strategies — persistent static acoustic stations, unmanned aerial vehicles
(UAVs), and unmanned ground vehicles (UGVs) — under a shared, coupled model
of forest environment, animal calling behavior, acoustic propagation, and
platform observation. See `CLAUDE.md` for the full project specification,
scientific scope, and milestone plan.

**Current status: Milestone 8 (classifier error, structural robustness, and
reproducibility) — feature-complete per the CLAUDE.md milestone plan; the
only remaining Milestone-8 deliverable, a tagged release, is reserved for
the human project owner.**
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
Milestone 7 adds the **ablation/sensitivity/Pareto analysis layer**: a
2-level causal-factorial decomposition of a mobile platform's ecological
error into independently switchable factors (behavioral disturbance,
acoustic masking, and their interaction); a dependency-free, numpy-only
global (Sobol) sensitivity analysis generic over any scalar model output; a
composite ecological loss plus multi-objective Pareto-front analysis and
bootstrap platform-ranking uncertainty (`prob_best`); and phase-diagram /
Pareto-front PNG plotting via a new `plot-phase-diagram` CLI command. All of
this is pure analysis over the tables the Milestone-5 runner/aggregation
layer already produces — no new environment/ecology/acoustics/disturbance
model was added. **Milestone 8 adds classifier error, structural robustness,
and reproducibility infrastructure**: a config-gated, optional automated-
classification stage (`ClassifierCfg`/`apply_classifier`) wired into all
three surveys — perfect by default (byte-identical to every earlier
milestone), imperfect on request (recall loss plus cross-species confusion
on already-detected calls); a bundled Priority-5 structural-robustness
manifest (`configs/experiments/priority5_robustness.yaml`, 12 cells:
platform x propagation-parameterization x classifier) plus
ranking-stability analysis (`experiments.robustness`) asking whether the
winning platform survives a structural/parameter perturbation; four
reproducibility scripts (`scripts/run_experiment.py`,
`scripts/aggregate_results.py`, `scripts/profile_simulation.py`,
`scripts/reproduce_pilots.sh`); and a documented performance profile
(`docs/performance.md`). Combined multi-platform dispatch *within one run*
(and hence `hybrid` platform coordination), per-survey habituation
tracking, and automatic enforced budget matching are still not implemented;
several other Priority-5 structural alternatives (alternative disturbance
kernels, bout/two-state calling, real geospatial rasters, trail-enhanced
propagation, a second propagation-model implementation) remain documented
extension points rather than implemented variants. See
`docs/architecture.md` for exactly what is real today versus planned (its
"Definition-of-Done status" section is the single most direct honest-status
summary), `docs/assumptions.md` for the modeling simplifications in what is
real, and `docs/extension_points.md` for the full implemented-vs-documented
register of structural alternatives.

## Install

Requires Python >= 3.11. From the repository root, in an editable
development install with test/lint/type-check dependencies (this also pulls
in matplotlib, so the phase-diagram/Pareto-front plotting functions and the
`plot-phase-diagram` CLI command work out of the box):

```bash
pip install -e ".[dev]"
```

Matplotlib is otherwise optional: `forest_acoustics` (including
`forest_acoustics.visualization`) imports and runs without it. If you only
need the plotting functions, without the full dev toolchain:

```bash
pip install -e ".[viz]"
```

## Quickstart

The package installs a `forest-acoustics` command-line interface:
`validate-config`, `run`, `verify` (single scenarios),
`run-experiment`, `resume`, `aggregate` (experiment batches — see
"Experiment quickstart" below), and `plot-phase-diagram` (analysis — see
"Analysis (Milestone 7)" below).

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

### Analysis (Milestone 7): ablation, sensitivity, Pareto, and phase diagrams

The bundled `configs/experiments/priority3_ablation.yaml` manifest runs an
8-cell matrix (2 platforms x disturbance on/off x masking on/off) that
isolates how much of a mobile platform's ecological error comes from
behavioral disturbance versus acoustic masking:

```bash
forest-acoustics run-experiment configs/experiments/priority3_ablation.yaml
```

Decompose the resulting `aggregated_metrics.parquet` into per-platform main
effects and their interaction, no simulation re-run required:

```python
from forest_acoustics.experiments import ablation_summary

effects = ablation_summary(
    "results/priority3_ablation", factors=("disturbance", "masking"),
    metric="occupancy_rmse_mean",
)
```

Run a variance-based (Sobol) global sensitivity analysis over any scalar
model output — an analytic function, or a wrapper around `run_simulation`
that reads back a metric:

```python
from forest_acoustics.experiments.sensitivity import analyze_sobol

result = analyze_sobol(my_model_function, bounds=[(0.0, 10.0), (-15.0, 0.0)],
                        param_names=["stochastic_sd_db", "detection_beta0"], n_base=1024)
print(result.as_dataframe())  # columns: param, first_order, total_order
```

Turn any aggregated/replication-metrics table into a composite ecological
loss, a non-dominated Pareto front across chosen objectives, and a bootstrap
estimate of platform-ranking confidence:

```python
from forest_acoustics.io.results import read_parquet
from forest_acoustics.metrics.pareto import add_composite_loss, pareto_front, ranking_uncertainty

aggregated = add_composite_loss(read_parquet("results/priority3_ablation/aggregated_metrics.parquet"))
front = pareto_front(aggregated, objectives=["composite_loss", "energy_wh_mean"], minimize=[True, True])

replication = add_composite_loss(read_parquet("results/priority3_ablation/replication_metrics.parquet"))
uncertainty = ranking_uncertainty(
    replication, group_cols=["factor_disturbance", "factor_masking"], metric="composite_loss",
)  # per-group prob_best per platform
```

Render a platform-selection phase diagram straight from an experiment
batch's `platform_comparison.parquet`, no Python required (requires the
`viz` extra, see "Install" above):

```bash
forest-acoustics plot-phase-diagram results/priority3_ablation
```

writes `results/priority3_ablation/figures/phase_diagram.png` by default.
See `docs/experiment_execution.md`'s Priority-3/Sobol/Pareto worked examples
and `docs/architecture.md`'s "Milestone 7 status" for the full detail.

### Reproduction & robustness (Milestone 8)

The bundled `configs/experiments/priority5_robustness.yaml` manifest runs a
12-cell matrix (3 platforms x 2 propagation-parameterizations x 2
classifiers) asking whether the winning platform survives a structural or
parameter perturbation:

```bash
forest-acoustics run-experiment configs/experiments/priority5_robustness.yaml
```

Read the ranking-stability report — does the winner change under a
misspecified propagation parameterization, or under classifier error?

```python
from forest_acoustics.experiments import robustness_summary, stability_fraction

stability = robustness_summary(
    "results/priority5_robustness", perturbation_factor="propagation",
    primary_metric="richness_recall_mean",
)
print(stability_fraction(stability))   # 1.0 = winner never flips; 0.0 = always flips
```

Reproduce the bundled Priority-1/2/3 pilots end to end in one command:

```bash
bash scripts/reproduce_pilots.sh              # into results/reproduction/
```

Time the four bundled single-run scenarios (smoke/static/uav/ugv) on your
own hardware:

```bash
python scripts/profile_simulation.py --repeat 3
```

`scripts/run_experiment.py`/`scripts/aggregate_results.py` are
directly-runnable `python`-invocation twins of the `run-experiment`/
`aggregate` CLI commands (no installed console script required). See
`docs/experiment_execution.md`'s Priority-5 worked example and
"Reproducibility scripts" section, and `docs/performance.md` for the
profiler's methodology and measured figures.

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

803 tests currently pass across `tests/unit/`, `tests/integration/`,
`tests/regression/`, and `tests/verification/` (limiting-case and
invariant checks — propagation-distance monotonicity, detection-increases-
with-SNR, stations-don't-move, continuous-recording-covers-at-least-as-
much-time, more-stations-improves-richness-recall, occupancy-estimate
recovery, checkpoint/resume idempotence, effective-recording-time matches
its closed form, independent masking/suppression toggles, Sobol-index
recovery on the analytic Ishigami function, causal-ablation effect recovery,
Pareto-dominance/ranking-uncertainty correctness, perfect-classifier
no-op/byte-identical behavior, imperfect-classifier recall/confusion
statistics, ranking-stability agreement reporting, and more; see
`docs/verification.md`). Re-run `pytest -q` to confirm the current count.

## Documentation

- `docs/architecture.md` — module map, the per-platform survey data flows,
  the Milestone-5 experiment-batch data flow, the Milestone-7
  ablation/sensitivity/Pareto analysis flow, the Milestone-8 classifier/
  robustness additions, and what is implemented vs. planned (including a
  "Definition-of-Done status" section, CLAUDE.md-checklist by checklist).
- `docs/configuration.md` — full configuration schema (species/sensor/
  static-station/UAV/UGV/traversability/classifier schemas plus the
  Milestone-5 `ExperimentManifest` schema), defaults, units, and validation
  rules.
- `docs/experiment_execution.md` — task-oriented guide to writing an
  experiment manifest, running/resuming/aggregating a scenario matrix, the
  Milestone-7 ablation/Sobol/Pareto/phase-diagram worked examples, the
  Milestone-8 Priority-5 robustness worked example, and the reproducibility
  scripts.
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
- `docs/extension_points.md` — a register of structural alternatives:
  which are implemented as configuration toggles/variants today (classifier
  error, propagation-parameter misspecification, disturbance-kernel
  parameters, traversability parameters, budget-as-label) versus which
  remain documented-but-not-yet-implemented extension points (animal
  movement, bout/two-state calling, trail-enhanced propagation, real
  geospatial raster import, alternate propagation-model implementations,
  hybrid multi-platform coordination, wired-in habituation, enforced budget
  matching), each with a pointer to where it would plug in.
- `docs/performance.md` — the Milestone-8 performance profile: how to
  measure simulator runtime (`scripts/profile_simulation.py`), methodology,
  measured figures from one development environment, and how they relate to
  CLAUDE.md's performance targets.
- `CLAUDE.md` — full project specification and milestone plan.

# forest-acoustics

A simulation framework for comparing three forest acoustic-monitoring
strategies — persistent static acoustic stations, unmanned aerial vehicles
(UAVs), and unmanned ground vehicles (UGVs) — under a shared, coupled model
of forest environment, animal calling behavior, acoustic propagation, and
platform observation. See `CLAUDE.md` for the full project specification,
scientific scope, and milestone plan.

**Current status: Milestone 2 (static-station reference pipeline).**
Configuration loading/validation, deterministic seed management,
provenance/result I/O, and the CLI (Milestone 1) are implemented and
tested. On top of that, a real, end-to-end **static acoustic survey** is
now implemented and tested: synthetic forest environment (terrain, canopy,
habitat, ambient noise) → habitat-dependent occupancy and per-caller source
placement → inhomogeneous-Poisson calling → acoustic propagation and
probabilistic detection → occupancy/richness inference and ecological +
operational metrics. UAV and UGV platform models, routing, behavioral
disturbance, the experiment-batch runner, and Pareto/sensitivity analysis
are not implemented yet. See `docs/architecture.md` for exactly what is
real today versus planned.

## Install

Requires Python >= 3.11. From the repository root, in an editable
development install with test/lint/type-check dependencies:

```bash
pip install -e ".[dev]"
```

## Quickstart

The package installs a `forest-acoustics` command-line interface:
`validate-config`, `run`, and `verify`.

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

Each run writes a standard output tree — `manifest.json`,
`resolved_config.yaml`, `software_environment.txt`, the result tables
(`replication_metrics.parquet`, `aggregated_metrics.parquet`,
`scenario_table.parquet`, `failures.parquet`), and empty `logs/`,
`checkpoints/`, `figures/` subdirectories — under the run's output
directory. Static-survey runs additionally write `observations.parquet`.
See `docs/reproducibility.md` for the full schema and the determinism
guarantees that apply to it.

## Tests

```bash
pytest
```

290 tests currently pass across `tests/unit/`, `tests/integration/`,
`tests/regression/`, and `tests/verification/` (limiting-case and
invariant checks — propagation-distance monotonicity, detection-increases-
with-SNR, stations-don't-move, continuous-recording-covers-at-least-as-
much-time, more-stations-improves-richness-recall, occupancy-estimate
recovery, and more; see `docs/verification.md`).

## Documentation

- `docs/architecture.md` — module map, the static-survey data flow, and
  what is implemented vs. planned.
- `docs/configuration.md` — full configuration schema (including the
  Milestone-2 species/sensor/static-station schemas), defaults, units, and
  validation rules.
- `docs/reproducibility.md` — seed derivation, output/provenance schema,
  and determinism guarantees.
- `docs/verification.md` — the limiting-case and invariant checks in
  `tests/verification/` and what each one guarantees.
- `CLAUDE.md` — full project specification and milestone plan.

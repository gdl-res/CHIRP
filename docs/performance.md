# Performance profile

This document describes the Milestone-8 performance profile for
`forest_acoustics`: how to measure simulator runtime, the methodology used,
one set of measured figures from a development environment, and how the
figures relate to the performance targets in `CLAUDE.md`.

## Running the profiler

```bash
python scripts/profile_simulation.py
```

This times `forest_acoustics.simulation.engine.run_simulation` on four
bundled, single-run scenario configs, each in its own
`tempfile.TemporaryDirectory` (never the repository's `results/`
directory):

| Scenario | Config                                    | Pipeline                                    |
| -------- | ------------------------------------------ | -------------------------------------------- |
| `smoke`  | `configs/experiments/smoke.yaml`            | Priority-0 smoke scenario (Milestone-1 stub path*) |
| `static` | `configs/experiments/m2_static.yaml`        | Milestone-2 end-to-end static-station survey |
| `uav`    | `configs/experiments/m3_uav.yaml`           | Milestone-3 end-to-end UAV survey            |
| `ugv`    | `configs/experiments/m4_ugv.yaml`           | Milestone-4 end-to-end UGV survey            |

\* `smoke.yaml` enables all three platforms but sets no
`community.species_config` / platform sub-config, so `run_simulation`
dispatches to the Milestone-1 stub path (a placeholder synthetic landscape
plus stub per-replication metrics) rather than a real survey pipeline; this
is why it has no `n_calls`/`n_detections` to report and is far cheaper than
the other three.

Useful options:

```bash
python scripts/profile_simulation.py --scenario static   # profile one scenario only
python scripts/profile_simulation.py --repeat 5           # average over 5 runs per scenario
```

## Methodology

- **What is timed**: wall-clock time for one call to `run_simulation(cfg,
  output_dir=...)`, measured with `time.perf_counter()` (SI unit: seconds).
  This includes config validation, the full replication loop (2
  replications for each of the three real-survey configs), and writing the
  standard output tree (parquet tables, provenance files) to a temporary
  directory.
- **What is not timed**: process startup / import time, and any
  aggregation step (`aggregate_experiment`) -- the profiler only exercises
  `run_simulation` itself.
- **Process model**: a single Python process, no multiprocessing. This
  profile characterizes one replication-loop's serial cost; see
  "Parallelism and seed partitioning" below for how the experiment runner
  extends beyond a single process.
- **Repetition**: `--repeat N` (default 1) runs each scenario `N` times and
  reports the mean over those `N` wall-clock measurements, plus the
  per-run values, so run-to-run variance is visible rather than hidden
  behind a single sample.
- **Determinism of the scenario set**: the four scenarios and their config
  paths are fixed in `scripts/profile_simulation.py`; there is no
  parameter sampling in the profiler itself; each scenario config is
  itself seeded (`simulation.master_seed`), so the *simulated content* of
  each run is deterministic even though wall-clock time is not.
- **Hardware dependence**: the measured seconds below depend on the
  underlying CPU, memory subsystem, concurrent load on the machine, and
  Python/NumPy/pandas build -- they are not a portable guarantee.
  Reproduce them on your own hardware with the command above rather than
  relying on the table as an absolute benchmark.

## Measured runtimes (development environment)

Interpreter and platform, read directly from `sys.version` /
`platform.platform()` in the environment these figures were measured in
(no specific CPU model is claimed):

- Python: `3.13.11 (packaged by Anaconda, Inc.; main, Dec 10 2025, 21:28:48) [GCC 14.3.0]`
- Platform: `Linux-6.18.7-76061807-generic-x86_64-with-glibc2.39`
- Process model: single process, no multiprocessing

`python scripts/profile_simulation.py --repeat 3` output:

| Scenario | Mean wall-clock (s) | Per-run (s)                        | Total `n_calls` | Total `n_detections` |
| -------- | -------------------: | ----------------------------------- | ---------------: | ---------------------: |
| `smoke`  | 0.0145                | 0.0231, 0.0105, 0.0100               | n/a               | n/a                     |
| `static` | 1.5170                | 1.5214, 1.4953, 1.5343               | 6092              | 1473                    |
| `uav`    | 0.7558                | 0.7526, 0.7617, 0.7532               | 4744              | 20                      |
| `ugv`    | 1.7362                | 1.7285, 1.7467, 1.7333               | 3712              | 92                      |

(`n_calls`/`n_detections` are summed across the config's replications --
2 replications for `static`/`uav`/`ugv` -- from that run's
`replication_metrics.parquet`.)

## Relation to CLAUDE.md performance targets

CLAUDE.md ("Performance targets") states that the minimum viable simulator
should:

- **"run a small deterministic smoke scenario in seconds"** -- the `smoke`
  scenario above completes in well under a second (~0.01-0.02 s), and each
  of the three real single-platform survey scenarios (`static`, `uav`,
  `ugv`) also completes in a few seconds, consistent with this target.
- **"run hundreds of moderate Monte Carlo replications without manual
  intervention"** -- at the measured per-replication cost implied above
  (each `static`/`uav`/`ugv` run covers 2 replications, so roughly
  0.4-0.9 s/replication in this environment), hundreds of replications of
  a comparably-sized scenario are expected to complete in minutes to tens
  of minutes in a single process, well within "without manual
  intervention." Actual multi-hundred-replication cost should still be
  measured directly for the specific scenario size in use (e.g. via
  `python scripts/profile_simulation.py --repeat N` against a manifest's
  base config, or by running the manifest itself and reading
  `aggregated_metrics.parquet`'s `n_replications` alongside batch
  wall-clock time), since replication cost is not perfectly independent of
  scenario content (community size, duration, platform).
- **"support parallel execution without seed collisions"** and **"resume
  incomplete experiment batches"** -- these are properties of the
  experiment runner (`forest_acoustics.experiments.run_experiment`), not of
  a single `run_simulation` call; see below.

## Parallelism and seed partitioning

`scripts/profile_simulation.py` and the numbers above measure a single
`run_simulation` call in a single process. The experiment runner
(`forest_acoustics.experiments.run_experiment`, wrapping
`forest_acoustics.experiments.matrix.generate_scenarios`) executes an
experiment manifest's scenario matrix as one independent `ScenarioCell` per
factor-level combination, each with its own resolved `RunConfig` and its
own derived random seed. Because:

- each scenario cell's output goes to its own `cells/<scenario_id>/`
  directory, and
- each cell's `RunConfig` carries its own `simulation.master_seed`
  (independent per Milestone-1's seed-management contract; see
  `forest_acoustics.simulation.seeds.SeedManager` and CLAUDE.md
  "Deterministic reproducibility"),

cells are embarrassingly parallel: nothing in `run_experiment`'s per-cell
loop (`src/forest_acoustics/experiments/runner.py`) reads or writes shared
mutable state across cells beyond the batch-level `checkpoint.json`
(append-only, one `mark_completed` call per finished cell). This makes the
per-cell loop a natural target for `multiprocessing`/subprocess-based
parallel execution keyed on `scenario_id`, with each worker deterministic
seed partitioning already guaranteed by the manifest's per-cell resolved
seeds rather than by the parallelization itself. The current
implementation runs cells serially in a single process; adding a process
pool over independent cells is a mechanical extension of the existing
per-cell loop, not a change to the scientific/seeding model.

## Cleanup

The profiler never writes under the repository's `results/` directory --
every run goes into a `tempfile.TemporaryDirectory` that is removed
automatically when that scenario's timing loop completes, regardless of
success or failure.

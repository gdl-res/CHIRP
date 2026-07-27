# Architecture

This document describes the software architecture of `forest_acoustics` as
it exists today (Milestone 1: project skeleton) and the design target it is
being built toward.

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

**As of Milestone 1, none of the scientific stages above are implemented.**
The chain above is the target architecture that later milestones fill in;
see "Milestone 1 status" below for exactly what runs today.

## Package layout

The installable package is `forest_acoustics` (src-layout, under `src/`).
Its subpackages mirror the generative process and the supporting
infrastructure:

| Subpackage | Intended responsibility | Milestone 1 state |
|---|---|---|
| `forest_acoustics.config` | Config schema (pydantic v2), YAML loading/merging, cross-field validation | **Implemented** |
| `forest_acoustics.simulation` | Seed management, run state, the run engine | **Implemented (skeleton engine; no physics)** |
| `forest_acoustics.io` | Output-tree layout, parquet result writers, manifest/software-environment provenance | **Implemented** |
| `forest_acoustics.cli` | `forest-acoustics` command-line entry point | **Implemented (3 commands)** |
| `forest_acoustics.environment` | Terrain, canopy, habitat, traversability, ambient noise | Empty package (docstring only) |
| `forest_acoustics.ecology` | Occupancy, abundance, movement, vertical distribution, calling | Empty package (docstring only) |
| `forest_acoustics.acoustics` | Source, propagation, attenuation, masking, detection | Empty package (docstring only) |
| `forest_acoustics.disturbance` | Behavioral suppression, recovery, displacement | Empty package (docstring only) |
| `forest_acoustics.sensors` | Microphone, array, platform self-noise, classifier | Empty package (docstring only) |
| `forest_acoustics.platforms` | Static/UAV/UGV models, energy, payload | Empty package (docstring only) |
| `forest_acoustics.routing` | Routing graph, site-selection/scheduling policies | Empty package (docstring only) |
| `forest_acoustics.metrics` | Ecological, operational, efficiency, disturbance, Pareto metrics | Empty package (docstring only) |
| `forest_acoustics.experiments` | Scenario matrices, replication, aggregation | Empty package (docstring only) |
| `forest_acoustics.inference` | Detection history, occupancy/richness/community inference | Empty package (docstring only) |
| `forest_acoustics.visualization` | Maps, trajectories, diagnostics, phase diagrams | Empty package (docstring only) |

Each "empty" package currently contains only an `__init__.py` with a
one-line docstring describing its future scope; it is a placeholder in the
package structure, not a partial implementation.

## Milestone 1 status

### What is real today

- **Configuration** (`forest_acoustics.config`): a pydantic v2 schema
  (`RunConfig` and its nested section models), YAML loading with
  defaults-then-user deep-merge (`load_config`), and cross-field validation
  (`validate_config` / `ConfigError`). See `docs/configuration.md`.
- **Seed management** (`forest_acoustics.simulation.seeds.SeedManager`): a
  master seed deterministically derives 8 named, independent RNG streams and
  per-replication child managers, built on `numpy.random.SeedSequence`. See
  `docs/reproducibility.md`.
- **Provenance and result I/O** (`forest_acoustics.io`): standard output-tree
  creation, deterministic parquet writers for the four result tables, a
  `manifest.json` writer, and a `software_environment.txt` writer.
- **Run engine skeleton** (`forest_acoustics.simulation.engine.run_simulation`):
  wires configuration, seeds, and I/O together into one reproducible run. It
  computes a stable `run_id` (`make_run_id`, a SHA-256 hash of the resolved
  config), builds a placeholder synthetic landscape grid, and produces
  **stub, non-scientific metrics** (`mean_landscape`, `stub_detection_rate`,
  `stub_n_events`) per `(platform, replication)`. These stub metrics exist
  only to prove that config -> seeds -> I/O -> provenance is correctly wired
  and fully reproducible; they carry no ecological, acoustic, or operational
  meaning and must not be interpreted as results. They are explicitly
  named with a `stub_` prefix (where not already self-describing) precisely
  so later milestones cannot mistake them for validated metrics.
- **CLI** (`forest_acoustics.cli`): `validate-config`, `run`, and `verify`
  subcommands, plus `--version`. See the root `README.md` for usage.
- **Minimal run state** (`forest_acoustics.simulation.state.RunState`): a
  plain dataclass carrying `run_id`, `output_dir`, the resolved `config`,
  `scenario_id`, and `enabled_platforms`. It does not yet model per-timestep
  state, event queues, or disturbance fields — those belong to the
  discrete-event engine described in `CLAUDE.md` ("Simulation engine"),
  which has not been built yet.

### What is explicitly NOT implemented yet

- Any terrain, canopy, habitat, traversability, or ambient-noise model.
- Any ecological process (occupancy, abundance, movement, vertical
  distribution, calling).
- Any acoustic model (source directivity, propagation, attenuation,
  masking, detection).
- Any disturbance model (behavioral suppression, recovery, displacement).
- Any sensor model (microphone response, arrays, platform self-noise,
  classifier).
- Any platform model (static/UAV/UGV motion, energy, payload) — the engine
  currently only reads each platform's `enabled` flag to decide whether to
  emit stub rows for it.
- Any routing/scheduling policy.
- The discrete-event simulation engine described in `CLAUDE.md` (event
  classes such as departure, disturbance-radius entry, arrival, recording,
  classification, etc.). The current engine is a single deterministic
  function call, not an event loop.
- Checkpointing/resumability, experiment scenario matrices, ecological
  inference, metrics beyond the stub values, and Pareto/sensitivity
  analysis.

Any documentation elsewhere in this repository describing the above as if
already implemented refers to the target design, not current behavior.

## Roadmap (subsequent milestones)

The following is the milestone order from `CLAUDE.md`; none of it is built
yet beyond Milestone 1:

- **Milestone 2** — static reference pipeline: environment, ecological
  source model, propagation, sensor detection, static stations, basic
  ecological metrics.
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

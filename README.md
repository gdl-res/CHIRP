# forest-acoustics

A simulation framework for comparing three forest acoustic-monitoring
strategies — persistent static acoustic stations, unmanned aerial vehicles
(UAVs), and unmanned ground vehicles (UGVs) — under a shared, coupled model
of forest environment, animal calling behavior, acoustic propagation, and
platform observation. See `CLAUDE.md` for the full project specification,
scientific scope, and milestone plan.

**Current status: Milestone 1 (project skeleton).** Configuration loading
and validation, deterministic seed management, provenance/result I/O, and
the CLI are implemented and tested. The scientific modules (environment,
ecology, acoustics, disturbance, sensors, platforms, routing, metrics,
inference) are not implemented yet — the simulation engine currently runs a
small, fully deterministic stub that proves config -> seeds -> I/O ->
provenance are correctly wired, and produces placeholder metrics rather
than real ecological or acoustic results. See `docs/architecture.md` for
exactly what is real today versus planned.

## Install

Requires Python >= 3.11. From the repository root, in an editable
development install with test/lint/type-check dependencies:

```bash
pip install -e ".[dev]"
```

## Quickstart

The package installs a `forest-acoustics` command-line interface. Three
subcommands are available at Milestone 1: `validate-config`, `run`, and
`verify`.

Validate the bundled Priority-0 smoke scenario against the configuration
schema, without running anything:

```bash
forest-acoustics validate-config configs/experiments/smoke.yaml
```

Run it:

```bash
forest-acoustics run configs/experiments/smoke.yaml
```

This validates the configuration, executes the (currently stub) simulation,
and prints the output directory it wrote to. By default, results go to
`<experiment.output_dir>/<run_id>/` as resolved from the config (for the
smoke scenario, under `results/smoke/`); pass `-o/--output-dir DIR` to
override the destination.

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
directory. See `docs/reproducibility.md` for the full schema and the
determinism guarantees that apply to it.

## Tests

```bash
pytest
```

Test suites live under `tests/unit/`, `tests/integration/`,
`tests/regression/`, and `tests/verification/` (the latter currently
contains no tests; it is reserved for future limiting-case checks per
`CLAUDE.md`).

## Documentation

- `docs/architecture.md` — module map and what is implemented vs. planned.
- `docs/configuration.md` — full configuration schema, defaults, units, and
  validation rules.
- `docs/reproducibility.md` — seed derivation, output/provenance schema,
  and determinism guarantees.
- `CLAUDE.md` — full project specification and milestone plan.

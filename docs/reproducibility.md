# Reproducibility

This document describes how `forest_acoustics` derives random-number
streams, what a run writes to disk, and exactly which parts of that output
are guaranteed to be byte-identical across repeated runs of an unchanged
configuration.

## Seed derivation model

All randomness in the Milestone 1 engine flows through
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

Only two streams are actually consumed by the Milestone 1 engine today:
`"landscape"` (to build the placeholder landscape grid) and `"calls"` /
`"sensor"` (to build the stub per-replication metrics). The remaining
streams (`occurrence`, `movement`, `propagation`, `classifier`, `routing`)
exist in the API now so that later milestones can adopt them without
changing the stream-derivation contract or colliding with each other.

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
├── logs/
├── checkpoints/
└── figures/
```

`logs/`, `checkpoints/`, and `figures/` are created empty at Milestone 1
(`forest_acoustics.io.results.create_output_tree`); nothing is written into
them yet — no persistent log file, checkpoint, or figure is produced by the
current engine.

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

### The four parquet tables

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

- **`replication_metrics.parquet`** — one row per `(platform, replication)`
  for every enabled platform. At Milestone 1 the metric columns are the
  stub placeholders `mean_landscape`, `stub_detection_rate`,
  `stub_n_events` (see `docs/architecture.md` for why these are explicitly
  non-scientific).
- **`aggregated_metrics.parquet`** — one row per enabled platform, with the
  same stub metric columns mean-aggregated across that platform's
  replications. `replication_id` and `seed` are `null` on these rows
  (they summarize an entire platform, not one replication).
- **`scenario_table.parquet`** — one row summarizing the whole run:
  `platform="all"`, plus `priority`, `n_platforms`, `replications`,
  `grid_nx`, `grid_ny` (the placeholder landscape grid's cell dimensions).
- **`failures.parquet`** — always written, even when empty, with
  `PROVENANCE_COLUMNS` plus an `error` column, so downstream aggregation
  code can rely on the schema being present regardless of whether any run
  failed. The Milestone 1 engine currently never populates this table
  (there is no failure-handling logic yet beyond config validation, which
  raises before any output tree is written).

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
  and row order are deterministically constructed as described above).
- **Byte-identical**: `resolved_config.yaml` (pure function of the resolved
  config).
- **Stable but not necessarily row-order-comparable without sorting**:
  `scenario_table.parquet` and `failures.parquet` follow the same
  column-ordering discipline; `scenario_table` in particular is
  deterministic content-wise since Milestone 1 always produces exactly one
  scenario row.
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

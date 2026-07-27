# Output schema: experiment batches

This document describes the on-disk contract written by
`forest_acoustics.experiments.runner.run_experiment` and
`forest_acoustics.experiments.aggregation` — the Milestone-5 experiment-batch
output tree. For a *single* run's own output tree (what
`forest-acoustics run` writes, and what lives inside each `cells/<scenario_id>/`
subdirectory below), see `docs/reproducibility.md`'s "Output and provenance
artifacts" section; this document does not repeat that schema, only
cross-references it.

## Directory tree

```text
<output_dir>/
├── manifest.json            # experiment-batch provenance (see below)
├── resolved_manifest.yaml   # the resolved ExperimentManifest, as YAML
├── scenario_table.parquet   # one row per scenario cell
├── checkpoint.json          # {"completed": [scenario_id, ...]}
├── failures.parquet         # one row per cell that failed in the latest run/resume
├── cells/
│   └── <scenario_id>/       # a standard single-run output tree (see docs/reproducibility.md)
│       ├── manifest.json
│       ├── resolved_config.yaml
│       ├── software_environment.txt
│       ├── replication_metrics.parquet
│       ├── aggregated_metrics.parquet
│       ├── scenario_table.parquet
│       ├── failures.parquet
│       ├── observations.parquet   # static-, UAV-, and UGV-survey cells only
│       ├── logs/
│       ├── checkpoints/
│       └── figures/
├── replication_metrics.parquet    # written by aggregation, see below
├── aggregated_metrics.parquet     # written by aggregation, see below
└── platform_comparison.parquet    # written by aggregation, see below
```

`checkpoint.json`, `scenario_table.parquet`, `resolved_manifest.yaml`,
`manifest.json`, and `failures.parquet` are written by
`run_experiment`/`resume` as soon as the batch finishes (regardless of
whether any cell failed). `replication_metrics.parquet`,
`aggregated_metrics.parquet`, and `platform_comparison.parquet` are written
by `aggregate_experiment` (invoked automatically after `run-experiment`/
`resume` unless `--no-aggregate` is passed, or on demand via
`forest-acoustics aggregate`; see `docs/experiment_execution.md`).

## Two distinct scenario ids — do not confuse them

Every cell has **two different `scenario_id` values** in play, and this is
by design, not a bug:

- The **experiment scenario id** — a hash of the cell's `factor_levels` dict
  (see `docs/configuration.md`'s "the factors/levels override mechanism").
  This is the id used as the `cells/<scenario_id>` directory name and the
  authoritative `scenario_id` in every file described in this document.
- The **internal run scenario id** — a hash of that cell's *fully resolved
  `RunConfig`*, computed independently by `run_simulation`/`make_run_id` and
  used inside `cells/<scenario_id>/manifest.json` and
  `cells/<scenario_id>/replication_metrics.parquet` (see
  `docs/reproducibility.md`'s "Run identifier").

`experiments.aggregation.collect_replication_metrics` explicitly relabels
each cell's `replication_metrics.parquet` rows from the internal id to the
experiment (directory) id before joining in the `factor_<name>` columns —
this is what lets the experiment-level `replication_metrics.parquet` group
correctly by matrix cell rather than by incidental config-hash collision.
Any tooling reading a per-cell `replication_metrics.parquet` directly (i.e.
`cells/<scenario_id>/replication_metrics.parquet`, not the top-level,
already-aggregated one) will see the *internal* id in its `scenario_id`
column, not the experiment id implied by the directory name it lives in.

## File reference

### `manifest.json`

Written by `forest_acoustics.io.metadata.write_manifest`, same writer as a
single run's `manifest.json`, but with different content:

| Field | Meaning |
|---|---|
| `run_id` | first 12 hex characters of the SHA-256 digest of the resolved manifest, JSON-serialized with sorted keys (a pure function of manifest content, independent of wall-clock time) |
| `master_seed` | the manifest's `master_seed` if set, else the first scenario cell's resolved `simulation.master_seed` (or `0` if the matrix is empty) |
| `simulator_version` | installed `forest_acoustics` package version |
| `status` | `"completed"` if every cell succeeded, else `"completed_with_failures"` |
| `created_utc` | ISO-8601 UTC timestamp at write time — the one non-deterministic field, same caveat as a single run's `manifest.json` |
| `config` | the **resolved `ExperimentManifest`** as a JSON-compatible dict (`name`, `base_config`, `output_dir`, `replications`, `master_seed`, `factors`, `levels`) — *not* a `RunConfig`, unlike a single run's `manifest.json` |
| `name` | the manifest's `name` |
| `n_scenarios` | total number of cells in the matrix |
| `n_completed` | number of cells that ran without raising, this invocation |
| `n_failed` | number of cells that raised, this invocation |

### `resolved_manifest.yaml`

The resolved `ExperimentManifest` (`manifest.model_dump(mode="json")`)
dumped as YAML with sorted keys and block style — the manifest-level
analogue of a single run's `resolved_config.yaml`. This is the file
`forest-acoustics resume` reloads (via `ExperimentManifest.from_yaml`) to
recover the exact manifest that produced the batch, so that resuming does
not require the original manifest path to still exist or be unchanged.

### `scenario_table.parquet`

One row per scenario cell (`len(generate_scenarios(manifest))` rows total).
Column order: `PROVENANCE_COLUMNS` first, then all remaining keys sorted
alphabetically:

```text
scenario_id, replication_id, seed, platform, policy, budget_type,
simulator_version, status, factor_<name>..., n_replications
```

| Column | Meaning |
|---|---|
| `scenario_id` | the experiment scenario id (see above) |
| `replication_id` | always `null` (this table is one row per *cell*, not per replication) |
| `seed` | the cell's resolved `simulation.master_seed` |
| `platform` | the cell's single enabled platform (`experiment_platform(cell.config)`) |
| `policy` | always `"none"` (no routing-policy provenance is surfaced at the experiment-batch level yet) |
| `budget_type` | the cell's resolved `experiment.budget_type` value |
| `simulator_version` | installed `forest_acoustics` package version |
| `status` | `"completed"` or `"failed"` for this invocation (a cell skipped via `resume` because it was already completed is recorded as `"completed"`) |
| `factor_<name>` | one column per manifest factor, the level selected for this cell (e.g. `factor_platform`, `factor_traversability`, `factor_budget` for the pilot) |
| `n_replications` | the cell's resolved `simulation.replications` |

Sorted by `scenario_id`.

### `checkpoint.json`

```json
{"completed": ["06211a745cbf", "3257381d4876", ...]}
```

A plain JSON object with one key, `completed`: the sorted list of
experiment scenario ids that have finished `run_simulation` without raising,
across every `run_experiment`/`resume` call made into this `output_dir`
(reset to empty at the start of a fresh, non-resume call). Written
atomically (temp file + `os.replace`) by
`forest_acoustics.simulation.checkpoint.write_checkpoint`/`mark_completed`.

### `failures.parquet`

One row per cell that raised **during the most recent `run_experiment`/
`resume` invocation only** — not a cumulative failure log across every
invocation ever made into this `output_dir` (a cell that failed previously
and then succeeded on a later `resume` no longer appears here). Always
written, even when empty, so downstream tooling can rely on the schema being
present. Column order: `PROVENANCE_COLUMNS` + `"error"` first, then
remaining keys sorted alphabetically:

```text
scenario_id, replication_id, seed, platform, policy, budget_type,
simulator_version, status, error, factor_<name>..., traceback
```

| Column | Meaning |
|---|---|
| `status` | always `"failed"` |
| `error` | `f"{type(exc).__name__}: {exc}"` |
| `traceback` | the exception's formatted traceback (last 10 frames), as one string |

Sorted by `(scenario_id, replication_id)`.

### `cells/<scenario_id>/`

The unmodified single-run output tree produced by
`run_simulation(cell.config, output_dir/"cells"/cell.scenario_id)` — see
`docs/reproducibility.md` for its full contents and determinism guarantees.
Note that this subdirectory's own `manifest.json`/`replication_metrics.parquet`
carry the cell's *internal* run scenario id (see "Two distinct scenario ids"
above), not the experiment scenario id used for the directory name.

### `replication_metrics.parquet` (experiment-level)

Written by `experiments.aggregation.collect_replication_metrics`: the union
of every `cells/<scenario_id>/replication_metrics.parquet`, with each row's
`scenario_id` relabeled to the experiment (directory) id, joined against
`scenario_table.parquet`'s `factor_<name>` columns. Different platforms emit
different operational metric columns (e.g. a UAV cell has no UGV
`waypoints_inaccessible` column); columns absent for a given row are `NaN`,
not dropped or raising — this is a deliberate outer join across
heterogeneous per-platform schemas, so no single fixed metric set is
assumed. Rows are sorted by `(scenario_id, replication_id)`, where
`scenario_id` is the experiment id.

Column order: the eight provenance/join columns
(`scenario_id, replication_id, seed, platform, policy, budget_type,
simulator_version, status`), then every other column (ecological metrics,
per-platform operational metrics, `factor_<name>` columns) sorted
alphabetically. The provenance-column order is a fixed ordered tuple
(`experiments.aggregation._NON_METRIC_COLUMNS`, matching
`io.results.PROVENANCE_COLUMNS`), so both the column order and the row
content are fully deterministic across process invocations.

### `aggregated_metrics.parquet` (experiment-level)

Written by `experiments.aggregation.aggregate_metrics`: one row per
`(scenario_id, platform, factor_<name>...)` group (i.e. one row per scenario
cell, since a cell already pins one platform and one level per factor),
with the across-replication mean and standard error of every numeric metric
column.

Column order: `scenario_id, platform, factor_<name>...` (grouping columns,
`factor_<name>` sorted alphabetically), `n_replications`, then for each
metric column (in the same deterministic sorted order described above)
`<metric>_mean`, `<metric>_se`.

- `n_replications` — number of replication rows folded into this group
  (typically the cell's configured `simulation.replications`, but fewer if
  some per-cell replications are missing).
- `<metric>_mean` — `group[metric].mean()`.
- `<metric>_se` — `std(ddof=1) / sqrt(n)`; `0.0` when `n <= 1` (a
  single-replication group has no estimated variance).

Sorted by `scenario_id`.

### `platform_comparison.parquet`

Written by `experiments.aggregation.platform_comparison`: the
platform-selection / phase-diagram input. One row per distinct combination
of the **non-platform** `factor_<name>` columns (i.e. every factor except
`factor_platform`, which — when a manifest defines a `platform` factor, as
the pilot does — duplicates the `platform` grouping column one-for-one and
is excluded to avoid a degenerate one-platform-per-group comparison). For
the bundled pilot, the non-platform factors are `factor_budget` and
`factor_traversability`, giving `2 x 2 = 4` rows.

Column order: the non-platform `factor_<name>` columns (sorted), then one
`<primary_metric>_mean__<platform>` column per platform present in the
aggregated data (platforms sorted alphabetically), then `best_platform`,
`best_value`.

| Column | Meaning |
|---|---|
| `<primary_metric>_mean__<platform>` | that platform's `aggregated_metrics.parquet` `<primary_metric>_mean` for this factor combination; `NaN` if that platform has no row for this combination |
| `best_platform` | the platform with the best (max if `higher_is_better`, else min) `<primary_metric>_mean` among those present; ties broken by choosing the alphabetically-first tied platform name; `null` if every platform is `NaN` for this row |
| `best_value` | the winning value, or `NaN` if every platform is `NaN` for this row |

Sorted by the non-platform factor columns.

## See also

- `docs/experiment_execution.md` — how to produce these files (write a
  manifest, run, resume, aggregate).
- `docs/configuration.md` — the `ExperimentManifest` schema that
  `resolved_manifest.yaml`/`manifest.json`'s `config` field reflect.
- `docs/reproducibility.md` — the single-run output tree referenced by
  every `cells/<scenario_id>/` subdirectory, and experiment-level
  reproducibility guarantees.
- `docs/architecture.md`'s "Milestone 5 status" — the data-flow narrative
  this schema implements.

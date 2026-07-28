# Experiment execution

This document is a task-oriented guide to Milestone 5's experiment-batch
layer: how to write an experiment manifest, run it, interrupt and resume it,
and aggregate its results into the platform-comparison table. It assumes
familiarity with a single-run scenario (`docs/configuration.md`,
`docs/reproducibility.md`); this document only covers the layer that expands
one manifest into many single runs and combines their results. For the exact
on-disk schema of everything an experiment batch writes, see
`docs/output_schema.md`. For the underlying data flow and design rationale,
see `docs/architecture.md`'s "Milestone 5 status".

## 1. Write a manifest

An experiment manifest is a standalone YAML file validated against
`forest_acoustics.config.ExperimentManifest` (see `docs/configuration.md`'s
"Milestone-5 additions" for the full field reference). At minimum it needs:

```yaml
name: my_experiment
base_config: configs/experiments/pilot_base.yaml   # a base RunConfig YAML
output_dir: results/my_experiment
replications: 2
master_seed: 20260727   # optional; omit to let each cell's own merge decide

factors:
  platform: [static, uav]

levels:
  platform:
    static:
      platforms:
        static: {enabled: true, config: configs/platforms/static_default.yaml}
        uav: {enabled: false}
    uav:
      platforms:
        static: {enabled: false}
        uav: {enabled: true, config: configs/platforms/uav_default.yaml}
```

`base_config` should already resolve to a valid `RunConfig` on its own (deep-
merged over `configs/defaults/base.yaml`, the same way `forest-acoustics run`
resolves a single scenario). Design it, like `pilot_base.yaml`, so that
whatever a factor is supposed to vary is *not* already pinned by the base
config — e.g. leave all three platforms disabled in the base config if a
`platform` factor is meant to re-enable exactly one per cell, so a
misconfigured level that fails to enable any platform is caught by
`validate_config`'s cross-field check rather than silently doing nothing.

Every factor named under `factors` must have a matching entry under
`levels`, and every level name listed for a factor must be defined there too
— a typo (a level listed in `factors` but missing from `levels`, or vice
versa) fails manifest validation immediately with a clear message naming the
offending factor/level, not a downstream `KeyError` mid-batch.

### Authoring overrides: factor -> config fragment

Each `levels.<factor>.<level>` value is a nested dict deep-merged onto the
running config, using the same recursive merge as a normal config file: for
a key present in both the running config and the override, if both sides are
mappings they merge key-by-key recursively, otherwise the override's value
wins outright (a list or scalar in the override always replaces the
corresponding value, it never concatenates).

Multiple factors can be combined into one cell. If two factors' overrides
ever touch the *same* key, **the factor listed later in the manifest's
`factors` mapping wins** — write more specific/important factors last if you
rely on override precedence, though the cleanest manifests (like the
bundled pilot) simply avoid letting two factors touch the same key at all.

### Validate before running

```bash
python -c "
from forest_acoustics.experiments import load_experiment_manifest, generate_scenarios
m = load_experiment_manifest('configs/experiments/priority1_pilot.yaml')
cells = generate_scenarios(m)
print(len(cells), 'cells')
"
```

`generate_scenarios` builds and validates every cell's `RunConfig` up front
(it is also what `run_experiment` calls internally): a bad override
combination raises a `ValueError` naming the exact `factor_levels` that
failed, before any simulation work begins. There is no separate
`validate-config`-style CLI subcommand for manifests yet — `run-experiment`
performs this validation as its first step and reports failures the same
way (`ERROR: <message>`, non-zero exit).

## 2. Run the batch

```bash
forest-acoustics run-experiment configs/experiments/priority1_pilot.yaml
```

This expands the manifest into its scenario matrix, executes every cell
through the same single-run pipeline used by `forest-acoustics run`, and (by
default) aggregates the results afterward. Pass `-o/--output-dir DIR` to
write elsewhere (defaults to the manifest's own `output_dir`); pass
`--no-aggregate` to skip the aggregation step and run it later by hand (step
4).

A cell's failure is captured, not fatal: if one scenario's `run_simulation`
call raises, the batch records the failure in `failures.parquet` and
continues with the remaining cells. The command prints a short summary when
it finishes:

```text
output_dir: results/priority1_pilot
scenarios=12 completed=12 failed=0 status=completed
tables: scenario_table.parquet, replication_metrics.parquet, aggregated_metrics.parquet, platform_comparison.parquet, failures.parquet
```

`status` is `completed_with_failures` (not a non-zero exit — the batch as a
whole still "succeeded") if any cell failed; check `failures.parquet` for
which ones and why.

## 3. Interrupt and resume

If a batch is interrupted (killed, crashed, or deliberately stopped) partway
through, re-running the same command from scratch would redo every cell,
including ones that already finished. Instead:

```bash
forest-acoustics resume results/priority1_pilot
```

`resume` reads `<output_dir>/resolved_manifest.yaml` (written by the
original `run-experiment` call) and `<output_dir>/checkpoint.json`, skips
every scenario already recorded as completed there, and executes only the
rest. A cell that previously *failed* is never recorded as completed, so
`resume` retries it automatically — there is no separate "retry failures"
command. `resume` always re-aggregates afterward.

Fresh (non-`resume`) invocations of `run-experiment` into an existing
`output_dir` do the opposite on purpose: they reset the checkpoint first, so
a deliberate full re-run never silently inherits stale "completed" markers
left over from an earlier, unrelated batch that happened to write into the
same directory.

## 4. Aggregate

`run-experiment` and `resume` both aggregate automatically unless
`--no-aggregate` was passed. To (re-)run just the aggregation stage — e.g.
after `--no-aggregate`, or to recompute `platform_comparison.parquet` under
a different primary metric without re-running any simulation:

```bash
forest-acoustics aggregate results/priority1_pilot
```

This requires `scenario_table.parquet` and a `cells/` directory to already
exist under `output_dir` (i.e. at least one `run-experiment`/`resume` call
must have happened first). It (re-)writes
`replication_metrics.parquet`, `aggregated_metrics.parquet`, and
`platform_comparison.parquet`, printing their paths.

### Choosing the comparison metric

`--primary-metric NAME` (default `richness_recall`) selects which ecological
metric's per-cell mean drives `platform_comparison.parquet`'s
`best_platform`/`best_value` columns — see
`forest_acoustics.experiments.aggregation.ECOLOGICAL_METRICS` for the full
list of metrics available in every platform's output (`occupancy_rmse`,
`richness_recall`, `rare_species_detection_probability`,
`false_absence_rate`, `vertical_guild_bias`,
`canopy_ground_detection_ratio`, `habitat_effect_bias`,
`habitat_effect_sign_recovery`, `n_detections`). By default a higher value
is treated as better; pass `--lower-is-better` for an error-like metric
(e.g. `occupancy_rmse`, `false_absence_rate`):

```bash
forest-acoustics aggregate results/priority1_pilot \
    --primary-metric occupancy_rmse --lower-is-better
```

Both flags are also accepted by `run-experiment`.

## Worked example: the Priority-1 pilot

`configs/experiments/priority1_pilot.yaml` is the bundled example, a 3
(`platform`: static/uav/ugv) x 2 (`traversability`: high/low) x 2 (`budget`:
equal_time/equal_cost) = 12-cell matrix, 2 replications per cell, over
`configs/experiments/pilot_base.yaml`. Run it end-to-end:

```bash
forest-acoustics run-experiment configs/experiments/priority1_pilot.yaml
```

By default this writes into `results/priority1_pilot/` (the manifest's own
`output_dir`); pass `-o` to redirect it elsewhere, e.g. into a scratch
directory while experimenting. The full 12-cell x 2-replication matrix takes
well under a minute on ordinary hardware.

Inspecting `platform_comparison.parquet` afterward (verified during this
documentation pass) reproduces the Priority-1 platform-selection pattern
CLAUDE.md's research questions ask for: the static network and the UGV both
reach `richness_recall_mean = 1.0` in high-traversability terrain (some
candidate sites become unreachable for the UGV in low-traversability
terrain, dropping it to `0.667`), while the UAV recovers only `0.708` recall
in every cell regardless of terrain (a single short, endurance-limited pass
samples far fewer site-occasions than a persistent network) — `static` is
picked as `best_platform` for every non-platform factor combination (its
tie with the UGV in high-traversability cells is broken alphabetically, in
`static`'s favor). The `budget` factor here only labels each cell's
`experiment.budget_type` provenance column; it does not yet constrain any
cell's actual resource use to be equal across platforms (see
`docs/configuration.md`'s note on the pilot's `budget` factor and
`docs/architecture.md`'s "Milestone 5 status" for why).

Recompute the same comparison under a different metric without re-running
any simulation:

```bash
forest-acoustics aggregate results/priority1_pilot \
    --primary-metric occupancy_rmse --lower-is-better
```

## Worked example: the Priority-2 disturbance study

`configs/experiments/priority2_disturbance.yaml` is the Milestone-6 bundled
example: an 18-cell UGV-only matrix (3 `settling` x 3 `amplitude` x 2
`recovery` levels, see `docs/configuration.md`'s "Milestone-6 additions") that
studies how settling time trades off against disturbance recovery. It is run
exactly like any other manifest — no special command is needed:

```bash
forest-acoustics run-experiment configs/experiments/priority2_disturbance.yaml
```

By default this writes into `results/priority2_disturbance/`; pass `-o` to
redirect it elsewhere. All 18 cells complete in well under a minute.

### Reading the recovery curve

`forest_acoustics.metrics.disturbance.recovery_curve_from_experiment` reads
the batch's `aggregated_metrics.parquet` and tabulates a chosen metric
against the varied `settling` factor (grouped by every other varied factor,
here `amplitude` and `recovery`):

```python
from forest_acoustics.metrics.disturbance import recovery_curve_from_experiment

table = recovery_curve_from_experiment(
    "results/priority2_disturbance",
    settling_factor="factor_settling",
    metric="effective_recording_fraction_mean",
)
```

For the `strong`-amplitude/`slow`-recovery combination (verified during this
documentation pass), `effective_recording_fraction_mean` rises with settling
time — `short (0 s) ≈ 0.53` -> `medium (300 s) ≈ 0.64` -> `long (1200 s) ≈
0.83` — while the same query with `metric="suppressed_call_fraction_mean"`
(the *measured* thinning fraction, as opposed to the *analytic*
`effective_recording_fraction`) falls correspondingly, `≈0.34 -> 0.30 ->
0.15`. The `none`-amplitude rows report `effective_recording_fraction_mean
== 1.0` and `suppressed_call_fraction_mean == 0.0` at every settling level —
the zero-disturbance limiting case.

Overlay the *analytic* closed-form curve (no experiment run required) with
`forest_acoustics.disturbance.analytic_recovery_curve`, called via
`forest_acoustics.metrics.disturbance.analytic_recovery_curve` for a tidy
table:

```python
from forest_acoustics.metrics.disturbance import analytic_recovery_curve

curve = analytic_recovery_curve(
    amplitude=0.9, recovery_time_s=1200.0, settling_times_s=[0, 300, 1200, 2400],
)
```

`recovery_curve_from_experiment`'s `effective_recording_fraction_mean` values
are exactly reproducible from
`forest_acoustics.disturbance.effective_recording_fraction(recording_time_s=1800.0,
settling_time_s=W, amplitude=0.9, recovery_time_s=1200.0)` at each cell's `W`
(`1800.0` is the bundled `UGVCfg.dwell_s`) — this particular diagnostic is a
deterministic function of the resolved config, not an estimate from the
random draws, unlike its `suppressed_call_fraction` companion column.

### The minimum-settling-time report

`forest_acoustics.metrics.disturbance.min_settling_report` answers "how much
settling time is needed to recover 80%/95% of baseline calling activity" for
a given `(amplitude, recovery_time_s)` pair, without running any experiment:

```python
from forest_acoustics.metrics.disturbance import min_settling_report

min_settling_report(amplitude=0.9, recovery_time_s=1200.0, targets=(0.8, 0.95))
# {0.8: ~1804.9, 0.95: ~3468.4}  (seconds)
```

### The bias of ignoring disturbance

`forest_acoustics.metrics.disturbance.ignoring_disturbance_bias` quantifies
what an analyst who ran only a disturbance-free condition would get wrong,
by pivoting an aggregated-metrics table on an on/off factor:

```python
from forest_acoustics.io.results import read_parquet
from forest_acoustics.metrics.disturbance import ignoring_disturbance_bias

aggregated = read_parquet("results/priority2_disturbance/aggregated_metrics.parquet")
bias = ignoring_disturbance_bias(
    aggregated,
    factor="factor_amplitude",
    on_level="strong",
    off_level="none",
    metric="occupancy_rmse_mean",
)
```

`bias = on - off` per remaining factor-level combination (here, every
`(recovery, settling)` pair); a positive value means `occupancy_rmse` is
larger with strong disturbance than without it. `ignoring_disturbance_bias`
does not assume any particular factor is literally named
`"factor_disturbance"` or that its levels are literally `"on"`/`"off"` — the
Priority-2 manifest above has no such factor, so `factor`/`on_level`/
`off_level` are passed explicitly to repurpose the `amplitude` factor's
`"none"`/`"strong"` levels as the off/on comparison.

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

## Worked example: the Priority-3 causal ablation

`configs/experiments/priority3_ablation.yaml` is the Milestone-7 bundled
example: an 8-cell matrix (2 `platform`: uav/ugv x 2 `disturbance`: on/off x
2 `masking`: on/off, see `docs/configuration.md`'s "Milestone-7 additions")
over `pilot_base.yaml`, restricted to the two mobile platforms. Run it like
any other manifest:

```bash
forest-acoustics run-experiment configs/experiments/priority3_ablation.yaml
```

By default this writes into `results/priority3_ablation/`; pass `-o` to
redirect it (e.g. to a scratch directory). All 8 cells complete in well
under a minute (verified during this documentation pass, into a scratch
output directory: 8 cells x 3 replications in ~30 s on ordinary hardware).

### Computing the factorial effects

`forest_acoustics.experiments.ablation.ablation_summary` reads the batch's
`aggregated_metrics.parquet` and decomposes a chosen metric into a main
effect of `disturbance`, a main effect of `masking`, and their interaction,
per platform:

```python
from forest_acoustics.experiments import ablation_summary

effects = ablation_summary(
    "results/priority3_ablation",
    factors=("disturbance", "masking"),
    metric="occupancy_rmse_mean",
)
```

`effects` is a tidy `(platform, term, effect)` table with `term in
{"disturbance", "masking", "disturbance:masking"}`. On the bundled 3-
replication scenario (verified during this documentation pass), the UAV
shows a small negative `disturbance` main effect (~-0.0075, i.e. the
"on"-disturbance condition has slightly *lower* mean `occupancy_rmse` than
"off" in this particular run) and an essentially zero `masking` effect and
interaction; the UGV shows exactly zero for all three terms, because
neither `disturbance` nor `masking` moved any of its `occupancy_rmse_mean`
values in this small demonstration run. This illustrates a real, honest
outcome of the causal-ablation machinery — not every factor moves every
metric in every scenario, and a near-zero effect is a legitimate (and
sometimes expected) result, not a sign the tool is broken. Increase
`replications` and/or `suppression_amplitude` in the manifest to see a more
pronounced effect, or target `richness_recall_mean` / a different platform's
metric.

`factorial_effects` is the general-purpose function `ablation_summary` wraps
— call it directly on any aggregated-metrics-shaped `DataFrame` (not just
one read from disk) with any set of 2-level `factor_<name>` columns and any
metric column, and pass `level_map` to control which level codes to `-1`
versus `+1` explicitly instead of relying on the lexicographic default (see
the module's own docstring for the exact contrast formulas).

## Worked example: global sensitivity analysis (Sobol indices)

`forest_acoustics.experiments.sensitivity.analyze_sobol` is generic over any
scalar function of a parameter vector — it has no dependency on the rest of
`forest_acoustics` — so it can be pointed at an analytic test function or at
a wrapper that resolves a `RunConfig`, runs one replication, and reads back a
metric.

### On an analytic function (fast, no simulation)

```python
import numpy as np
from forest_acoustics.experiments.sensitivity import analyze_sobol

def ishigami(x: np.ndarray) -> float:
    a, b = 7.0, 0.1
    return np.sin(x[0]) + a * np.sin(x[1]) ** 2 + b * x[2] ** 4 * np.sin(x[0])

result = analyze_sobol(
    ishigami,
    bounds=[(-np.pi, np.pi)] * 3,
    param_names=["x1", "x2", "x3"],
    n_base=4096,
)
print(result.as_dataframe())
```

This recovers the well-known analytic Ishigami first-/total-order indices
within tolerance (`tests/unit/test_sensitivity.py`), the standard
correctness check for a Sobol implementation.

### Wrapping a simulator outcome

For a genuine "which parameter drives this simulator's outcome" question,
wrap `run_simulation` in a small callable that mutates a resolved
`RunConfig` per Sobol sample row, runs one replication into a temporary
directory, and returns a chosen metric:

```python
import tempfile
from pathlib import Path

from forest_acoustics.config import load_config
from forest_acoustics.experiments.sensitivity import analyze_sobol
from forest_acoustics.io import read_parquet
from forest_acoustics.simulation.engine import run_simulation

base = load_config("configs/experiments/m2_static.yaml")
base.simulation.replications = 1  # one replication per evaluation, for speed


def occupancy_rmse_outcome(x: "np.ndarray") -> float:
    cfg = base.model_copy(deep=True)
    cfg.acoustics.stochastic_sd_db = float(x[0])
    cfg.acoustics.detection_beta0 = float(x[1])
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = run_simulation(cfg, Path(tmp) / "r")
        rep = read_parquet(out_dir / "replication_metrics.parquet")
        return float(rep["occupancy_rmse"].iloc[0])


result = analyze_sobol(
    occupancy_rmse_outcome,
    bounds=[(0.0, 10.0), (-15.0, 0.0)],
    param_names=["stochastic_sd_db", "detection_beta0"],
    n_base=4,  # 4 * (2 + 2) = 16 simulator evaluations total
)
print(result.as_dataframe())
```

With `n_base=4` (16 total simulator evaluations, ~30 s on ordinary hardware
for this single-replication small static scenario, verified during this
documentation pass), the detection-model intercept `detection_beta0`
dominates `occupancy_rmse`'s variance (first-order index near `1.0`) while
`stochastic_sd_db` contributes almost nothing over the tested range — i.e.
sensor-quality/detection-threshold parameters, not propagation stochastic
noise, are what move this metric in this scenario. Because
`analyze_sobol`'s cost is `n_base * (len(bounds) + 2)` full simulator runs,
keep `n_base` and `replications` small for exploratory sensitivity sweeps
and only scale up once the parameter set of interest is narrowed down; a
vectorized model could instead call `sobol_sample`/`sobol_indices` directly
to batch-evaluate many rows at once rather than one `run_simulation` call
per row.

## Worked example: Pareto front and ranking uncertainty

`forest_acoustics.metrics.pareto` turns an aggregated- or replication-metrics
table into a single composite loss, a non-dominated (Pareto) subset across
chosen objectives, and a bootstrap estimate of how confidently one platform
can be called "best". Continuing from the Priority-3 ablation batch above:

```python
from forest_acoustics.io.results import read_parquet
from forest_acoustics.metrics.pareto import add_composite_loss, pareto_front, ranking_uncertainty

aggregated = read_parquet("results/priority3_ablation/aggregated_metrics.parquet")
aggregated = add_composite_loss(aggregated)  # adds a "composite_loss" column

front = pareto_front(
    aggregated, objectives=["composite_loss", "energy_wh_mean"], minimize=[True, True],
)
```

`add_composite_loss` sums the five weighted error terms documented under
`DEFAULT_LOSS_WEIGHTS` (`occupancy_rmse`, `1 - richness_recall`,
`abs(vertical_guild_bias)`, `abs(habitat_effect_bias)`,
`false_absence_rate`), all weighted `1.0` by default. On this bundled
demonstration batch (verified during this documentation pass), the UGV
cells' `composite_loss` (~627) dwarfs the UAV cells' (~107-119) almost
entirely because of `habitat_effect_bias` — a very large recovered
habitat-coefficient bias, a known consequence of the K=1-occasion-per-site
occupancy MLE's weak identification on this small demonstration scenario
(see `docs/architecture.md`'s "K=1 occupancy caveat"), not a sign the UGV
platform is actually ~6x worse ecologically. This is a real illustration of
why `DEFAULT_LOSS_WEIGHTS` are explicit and overridable: pass a custom
`weights` dict (e.g. downweighting or omitting `habitat_effect_bias_abs`) to
`add_composite_loss`/`composite_ecological_loss` when a term's estimator
variance is known to swamp the others on a given scenario, and document the
override, per CLAUDE.md's "weights must be explicit and
sensitivity-tested."

### Ranking uncertainty

`ranking_uncertainty` bootstraps each platform's per-replication metric to
report `prob_best` — the fraction of bootstrap draws in which that platform
wins — per scenario group:

```python
from forest_acoustics.metrics.pareto import ranking_uncertainty

replication = read_parquet("results/priority3_ablation/replication_metrics.parquet")
replication = add_composite_loss(replication)

uncertainty = ranking_uncertainty(
    replication,
    group_cols=["factor_disturbance", "factor_masking"],
    metric="composite_loss",
    minimize=True,
    n_bootstrap=1000,
)
```

On the same demonstration batch, the UAV wins `prob_best >= 0.94` in every
`(disturbance, masking)` cell (its composite loss is consistently far below
the UGV's), while the UGV's `prob_best` stays below `0.06` throughout —
`prob_best` sums to `1.0` within each group. A near-tie between platforms
would instead spread `prob_best` roughly evenly, the intended signal for
CLAUDE.md's "uncertainty in rankings is reported" acceptance criterion.

## Worked example: the `plot-phase-diagram` CLI command

`forest-acoustics plot-phase-diagram` renders a 2-D platform-selection phase
diagram directly from an experiment batch's `platform_comparison.parquet`,
without writing any Python:

```bash
forest-acoustics plot-phase-diagram results/priority3_ablation
```

With no `--factor-x`/`--factor-y`, it auto-selects the first two `factor_*`
columns present (`factor_disturbance`, `factor_masking` for the bundled
Priority-3 batch) and writes `results/priority3_ablation/figures/phase_diagram.png`
(verified during this documentation pass — a nonempty PNG is produced).
Pass explicit factor names (bare or `factor_`-prefixed) and a custom output
path:

```bash
forest-acoustics plot-phase-diagram results/priority1_pilot \
    --factor-x traversability --factor-y budget -o figures/priority1_phase.png
```

Requires the optional `viz` extra (`pip install -e ".[viz]"` or `".[dev]"`,
see `docs/configuration.md`); the command fails cleanly with an
`ERROR: ...` message (not a traceback) if `platform_comparison.parquet` is
missing, if the target directory does not exist, or if fewer than two
`factor_*` columns are available to auto-select from. `plot_pareto_front`
(the Pareto-front counterpart, used programmatically rather than via a CLI
command today) is documented in `docs/architecture.md`'s "Milestone 7
status".

## Worked example: the Priority-5 structural-robustness study

`configs/experiments/priority5_robustness.yaml` is the Milestone-8 bundled
example: a 12-cell matrix (3 `platform`: static/uav/ugv x 2 `propagation`:
nominal/misspecified x 2 `classifier`: perfect/imperfect, see
`docs/configuration.md`'s "Milestone-8 additions") over `pilot_base.yaml`.
Run it like any other manifest:

```bash
forest-acoustics run-experiment configs/experiments/priority5_robustness.yaml
```

By default this writes into `results/priority5_robustness/`; pass `-o` to
redirect it (e.g. to a scratch directory). All 12 cells x 3 replications
complete in well under a minute on ordinary hardware.

### Reading the ranking-stability report

`forest_acoustics.experiments.robustness.robustness_summary` reads the
batch's `aggregated_metrics.parquet` and reports, per group of the
non-perturbed factors, whether the winning platform (by a chosen primary
metric) is the same at every level of a chosen perturbation factor:

```python
from forest_acoustics.experiments import robustness_summary, stability_fraction

# Does the winning platform survive a propagation-parameter misspecification?
stability = robustness_summary(
    "results/priority5_robustness",
    perturbation_factor="propagation",
    primary_metric="richness_recall_mean",
)
print(stability)          # columns: factor_classifier, winner_misspecified,
                           #          winner_nominal, winners, stable, n_levels
print(stability_fraction(stability))   # headline: fraction of groups whose winner is stable

# Does the winning platform survive classifier error instead?
stability_clf = robustness_summary(
    "results/priority5_robustness",
    perturbation_factor="classifier",
    primary_metric="richness_recall_mean",
)
```

`ranking_stability` (the underlying, disk-independent function —
`robustness_summary` is a thin wrapper that reads
`<experiment_dir>/aggregated_metrics.parquet` and calls it) groups by every
other `factor_<name>` column present (excluding `factor_platform`, since
grouping on it would put every platform in its own singleton group and
defeat the cross-platform winner search), finds the winning platform (ties
broken alphabetically, same rule as `platform_comparison`) at each level of
`perturbation_factor`, and reports `stable=True` for a group iff the same
platform won at every level it has data for. `stability_fraction` is the
single headline number: `1.0` means the ranking never flipped under the
perturbation across any group; `0.0` means it flipped in every group. Pass
`higher_is_better=False` for an error-like `primary_metric` (e.g.
`occupancy_rmse_mean`), matching `platform_comparison`'s own convention.

## Reproducibility scripts (`scripts/`)

The four Milestone-8 scripts under `scripts/` are thin, directly-runnable
(`python scripts/<name>.py ...`) wrappers around the same
`forest_acoustics.experiments`/`forest_acoustics.simulation.engine`
functions used above — useful for automation (cron jobs, CI, ad hoc
reproduction) that should not depend on the package having been installed
with its console-script entry point on `PATH`.

```bash
# Run one manifest end to end and aggregate it (same effect as
# `forest-acoustics run-experiment MANIFEST`):
python scripts/run_experiment.py configs/experiments/priority1_pilot.yaml \
    --output-dir results/priority1_pilot

# Resume an interrupted batch:
python scripts/run_experiment.py configs/experiments/priority1_pilot.yaml \
    --output-dir results/priority1_pilot --resume

# Re-aggregate an existing batch under a different primary metric, with no
# re-run of any simulation:
python scripts/aggregate_results.py results/priority1_pilot \
    --primary-metric occupancy_rmse --lower-is-better

# Time the four bundled single-run scenarios (smoke/static/uav/ugv):
python scripts/profile_simulation.py --repeat 3
```

`scripts/reproduce_pilots.sh` reproduces the bundled Priority-1/2/3 pilot
manifests end to end in one command (it does not include Priority-5, since
that manifest's purpose is robustness analysis rather than a canonical
"pilot" demonstration; run it directly via `run-experiment`/`run_experiment.py`
as shown above):

```bash
bash scripts/reproduce_pilots.sh                     # into results/reproduction/
bash scripts/reproduce_pilots.sh results/my_repro     # into a custom output root
```

It requires the package to be installed with its console script on `PATH`
(`pip install -e .`) and must be run from the repository root so the bundled
manifests' relative config paths resolve. Each pilot is written to its own
subdirectory (`priority1_pilot/`, `priority2_disturbance/`,
`priority3_ablation/`) under the chosen output root, then re-aggregated
explicitly (redundant with the aggregation `run-experiment` already
performs, but makes the "run then aggregate" workflow explicit and gives a
deterministic point to re-aggregate from after an interrupted/resumed run).

See `docs/performance.md` for `profile_simulation.py`'s full methodology,
measured figures from one development environment, and how those figures
relate to CLAUDE.md's performance targets — not reproduced here.

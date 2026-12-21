# Platform-selection sensitivity and decision-boundary analyses — plan

Written before the full programme launches, as the specification requires.
Records the factor grids, the expected run count, the staged execution strategy,
and every deviation from the specification's suggested design.

Companion documents in this directory: `parameter_mapping.md` (what each factor
actually changes, in repository terms), `quality_control.md` (the checks and
their outcomes), `run_manifest.csv` (provenance per batch), `results_summary.md`
(findings).

---

## 1. What this programme adds

The corrected (v2) model reports its platform preferences at **one nominal
setting** of every platform parameter. This programme asks whether those
preferences survive changes to the mechanisms that produce them, and where the
preference boundaries lie:

| Analysis | Question |
|---|---|
| 1 | How far must UAV noise/dwell, UGV dwell/payload, or static effort move before the preferred platform changes? |
| 2 | At what daily static-station attrition does the UGV become equivalent to, or better than, the static network — at 1, 7 and 30 days? |
| 3 | Does the *magnitude* of forest attenuation change platform ordering, not merely the spatial path formulation? |
| 4 | Which preferences change once the probability of completing a survey is considered alongside ecological performance? |
| 5 | How much do the reported ties depend on the 0.02 practical-equivalence threshold? |

All output goes to new roots — `results/platform_sensitivity_v1/`,
`analysis/platform_sensitivity_v1/`, `figures/platform_sensitivity_v1/`.
Nothing under `results/corrected_v2/` or `results/program/` is touched.

## 2. Ecological responses

Reported separately, never combined into a weighted score:

| metric | direction |
|---|---|
| `support_richness_recall` | higher is better |
| `rare_species_detection_probability` | higher is better |
| `false_absence_rate` | lower is better |
| `source_recall` | higher is better |

The occupancy metrics are **excluded**. In the corrected pilot every platform's
fitted occupancy model scored worse than a constant predictor at the base rate,
so `occupancy_map_rmse` does not measure mapping quality and cannot support a
platform claim until the estimator or the metric is fixed. The per-stratum
richness recalls remain available as diagnostics.

Platform names in all manuscript-facing output: `Static`, `UAV`, `UGV`,
`UGV array`. Grouping is always on `factor_platform` — the engine's `platform`
column reports `ugv_array` as `ugv` and would silently merge the two.

## 3. Two structural decisions

### 3.1 Contexts are one factor, not five

The matrix machinery takes the Cartesian product of its factors. The
specification's Stage-A requirement — both communities, both temporal regimes,
both areas, all three budgets, high and low traversability — is a 72-cell cross
before a single platform parameter is swept. Multiplied by 20 UAV or 24 UGV
parameter cells that is not a defensible use of compute, and it produces facet
grids nobody can read.

The programme therefore uses a **named fraction** of that cross, encoded as a
single `context` factor (`scripts/sensitivity/design.py::CONTEXT_ATTRIBUTES`,
which also recovers the individual attributes for faceting).

**CTX-A9** — Analysis 1, all at a 1-day survey window:

| context | community | temporal | area | traversability | budget |
|---|---|---|---|---|---|
| `anchor` | balanced | common | small | high | equal calendar time |
| `rare_calls` | balanced | rare | small | high | equal calendar time |
| `cryptic_hard` | cryptic | common | large | low | equal calendar time |
| `cryptic_rare_hard` | cryptic | rare | large | low | equal calendar time |
| `large_area` | balanced | common | large | high | equal calendar time |
| `low_access` | balanced | common | small | low | equal calendar time |
| `anchor_cost` | balanced | common | small | high | equal total cost |
| `hard_cost` | cryptic | rare | large | low | equal total cost |
| `hard_labor` | cryptic | rare | large | low | equal human labour |

`rare_calls`, `large_area` and `low_access` each move exactly one factor away
from `anchor`, so a main effect is readable; `cryptic_hard` and
`cryptic_rare_hard` are the hard ecological and operational corner; the last
three add the two capped budgets at the extremes where they bind hardest.

`support_richness_recall` is known to saturate at 1.0 in easy configurations.
The anchor and stress contexts must therefore be **faceted, never averaged** —
pooling them lets a ceiling effect masquerade as robustness.

**CTX-ATTR3** (Analysis 2) is a subset of CTX-A9 — `cryptic_rare_hard`,
`anchor`, `large_area` — so the 1-day attrition runs share latent-truth blocks
with Analysis 1 instead of generating their own. The 30-day tier drops to
`cryptic_rare_hard` and `anchor`.

**CTX-PROP4** (Analysis 3): small/large area × high/low traversability, at a
balanced community and rare temporal regime, so receiver geometry and path
length vary while the source field does not.

**Analysis 4 stress contexts** (6): low and extreme traversability × calibrated
and tight resource caps at large area, plus one small-area extreme-terrain cell
(separating terrain from distance) and one easy-terrain tight-budget cell
(separating the cap from terrain). All on a capped budget — the tight preset
binds nothing under equal calendar time, which has no cap.

### 3.2 Comparators are run once and joined on `truth_id`

The latent-truth digest covers only `simulation.duration_s`,
`simulation.master_seed`, `environment.*`, `community.*` and
`experiment.support`. Every mechanism this programme sweeps — UAV noise and
dwell, UGV dwell and payload, station count, attrition rate, vegetation
attenuation, path formulation, budget type — lies outside it. Two manifests that
fix the environment, community, duration and master seed therefore generate
**identical `truth_id` sets**.

So each analysis runs a *reference* manifest holding every platform at nominal,
and one *sweep* manifest per mechanism running only the platform being swept.
They are joined afterwards on `truth_id`. Without this the UAV sweep alone would
re-simulate the static network twenty times per context to no purpose.

This is also the design's fragile point: a manifest edited with its own master
seed or a different replication count produces a disjoint truth set and every
join silently empties rather than erroring.
`scripts/validate_sensitivity_manifests.py` asserts seed, replication count and
digest coverage per family **before** any batch runs, and
`scripts/sensitivity/qc.py` re-checks the realized tables afterwards.

Consequence worth noting: CTX-A9's nine contexts collapse to **six** truth
blocks, because contexts differing only in budget type share a latent truth.

## 4. Factor grids

### Analysis 1

**UAV noise × dwell** (20 cells). Offsets of −10, −5, 0, +5, +10 dB applied to
all three mode-dependent self-noise values together, so the mode ordering
(transit loudest, landed quietest) is preserved. Recording is in hover mode, so
the hover value is what sets the recording noise floor; `realized_self_noise_recording_db`
records it per row. Dwell at 300, 600, 1200, 2400 s (0.5–4× the nominal 600 s).

Acoustic masking stays **on**. `disturbance.enabled: false` would silence
platform self-noise entirely (~8× the UAV's detections in the corrected pilot)
and make this whole axis inert; the level used is masking on with zero
behavioural suppression amplitude.

**UGV dwell × payload** (24 cells). Dwell at 900, 1800, 3600, 7200 s. Payload
interpolation weight `t ∈ {0, 0.25, 0.5, 0.75, 1.0, 1.5}` over the three sensor
parameters that reach the detection model:

| quantity | rule | t=0 | t=1 | t=1.5 |
|---|---|---|---|---|
| `sensor.self_noise_db` | 20.0 − 6.0t | 20.0 | 14.0 | 11.0 |
| `sensor.array_gain_db` | 9.0t | 0.0 | 9.0 | 13.5 |
| `sensor_quality_gain_per_kg` | 0.5t | 0.0 | 0.5 | 0.75 |
| `sensor.array_size` | gate: 1 at t=0, else 4 | 1 | 4 | 4 |

Verified: t=1 reproduces `configs/platforms/ugv_array.yaml` exactly.

Two deviations from a naive reading of the specification, both deliberate:

- **`array_size` is a gate, not array physics.** The model returns
  `array_gain_db` only when `array_size > 1` and zero otherwise; the count
  itself enters nothing else this programme reports. Interpolating it as though
  microphone count were continuous would imply beamforming the model does not
  represent. It is therefore 1 at t=0 and 4 elsewhere, and reported as such.
- **`payload_mass_kg` is held at 5.0 kg.** Mass also drives UGV speed and power,
  so interpolating it would confound the sensing mechanism under test with a
  mobility cost. The consequence is that t=0 is an equal-*quality* microphone on
  the UGV's own mast and passband — not the `sensor_regime: equal` reference
  microphone, which also changes passband and mounting height. Holding the
  geometry fixed is what isolates sensing.

The nominal plain `UGV` (18 dB self-noise, no array, +2.5 dB payload gain) does
not lie on this line. It is marked on the axis rather than presented as a level.

**Static effort** (5 cells × 2 placement arms). `n_stations` at 8, 12, 16, 20,
24 — round(16 × {0.5, 0.75, 1, 1.25, 1.5}), all distinct. Under the two capped
budgets the effort scan may pull a raised count back toward the cap, so results
are reported against the **realized** station count (`realized_effort`), never
the requested multiplier. High levels collapsing onto one realized count under a
tight budget is a finding, not a defect.

**Placement is a second arm, added after the grid arm was run.** With the
default `grid` placement, station count and array *geometry* are a single
factor: 16 stations is a 4×4 lattice, 20 is 4×5, 24 is 5×5 less one, and those
lattices sample a spatially correlated landscape differently. The effect is not
small and not monotone — measured in this programme, a 16-station grid reaches
11 of 12 guilds in some replications of the `cryptic_hard` context while a
20-station grid never exceeds 9, so static "effort" peaks at nominal and then
falls. A figure of the grid arm alone would invite the reader to conclude that
adding stations hurts, when what changed was the shape of the array.

`sens_a1_static_effort_random` therefore repeats the same ladder under `random`
placement, which breaks the count/geometry confound at the cost of adding
placement variance. Both arms are reported side by side; neither alone supports
a claim about effort. This is the one place where the specification's "vary the
actual quantity that controls deployed station number" does not have a
single clean answer in this model, and saying so is part of the result.

### Analysis 2

Attrition probabilities 0, 0.01, 0.025, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50 at
1, 7 and 30 days. Attrition reaches only the static network, so the mobile
platforms are run once per (duration, context, attenuation) and joined across
all nine levels.

Adaptive refinement: the screening grid left crossovers bracketed to 0.05–0.10
above an attrition of 0.05, wider than the specification's 0.025. Rather than
iterative bisection rounds, the refinement fills `[0.05, 0.50]` to a uniform
0.025 spacing in one pass — 13 additional levels, static only, 5,720
replications — which is affordable precisely because attrition reaches no other
platform and the mobile comparators are reused from the reference runs by
`truth_id`. All 23 sign changes are now bracketed to 0.025 or finer, asserted by
a quality-control check so it cannot silently regress. Reported per (duration, metric, budget) separately — the
specification is explicit that no single universal threshold should be claimed
if thresholds differ by response.

The 0.5 case is retained as the upper stress-test endpoint, not as the
principal result.

### Analysis 3

Vegetation attenuation at 0, 0.005, 0.01, 0.02, 0.04, 0.08 dB/m × two path
formulations (midpoint-canopy, path-integrated), plus two ambient-noise
conditions (35 dB default, 41 dB) to test whether attenuation and noise
interact.

At zero attenuation the two formulations are **identical by construction** — the
canopy term multiplies by zero. Zero therefore appears once, not twice; running
it under both labels would double a row that must count once. A quality check
asserts that identity on realized output rather than assuming it. This gives 11
distinct simulated (path, magnitude) combinations.

The vertical guild structure and platform receiver geometries are retained; no
averaging over source or receiver height.

### Analysis 4

Feasibility is measured, not assumed. The corrected pilot produced 34 infeasible
replications in roughly 8000 — too few to analyse — so the variation is
manufactured: hard-to-impossible terrain (a new `extreme` traversability level
extending the existing high/medium/low ladder), large distances, and a tight
resource preset (`max_cost` 800, `max_labor_h` 6 against the calibrated 2200 /
19). Run at 40 replications for a usable interval on a binary outcome.

Reported two ways, never collapsed into one score:

- `P(feasible)` over **all** replications (infeasible runs stay in the
  denominator);
- `E[M | feasible]` over completed ones;
- and, separately and explicitly labelled as a decision convention, effective
  metrics `I(feasible) × M`, with `effective_FAR = 1 − I(feasible)(1 − FAR)`.

Infeasibility reason codes are preserved and stratified. Computational failures
(`status == "failed"`) are never reclassified as platform infeasibility.

### Analysis 5

Pure post-processing over the paired differences from Analyses 1–4:
reclassification at thresholds 0, 0.005, 0.01, 0.02, 0.03, 0.05, on the 0–1
recall and probability metrics only. Also emits the empirical distribution of
absolute paired differences so 0.02 can be read on the observed effect scale.
The threshold is an explicit parameter everywhere; the two hard-coded values in
`scripts/compare_corrected.py` must not leak in.

### Vegetation attenuation as an outer factor

At the project owner's direction, Analyses 1, 2 and 4 run at **both** 0.0 and
0.02 dB/m rather than holding attenuation at zero. Zero reproduces the corrected
programme's setting (and is the most UGV-favourable the model offers); 0.02 is
the reference forest value. This roughly doubles those analyses and is affordable
at the measured cost (below).

## 5. Run counts

As generated by `scripts/gen_sensitivity_manifests.py`:

| manifest | cells | reps | replications |
|---|---:|---:|---:|
| `sens_a1_reference` | 72 | 30 | 2,160 |
| `sens_a1_uav_noise_dwell` | 360 | 30 | 10,800 |
| `sens_a1_ugv_dwell_payload` | 432 | 30 | 12,960 |
| `sens_a1_static_effort` | 90 | 30 | 2,700 |
| `sens_a1_static_effort_random` | 90 | 30 | 2,700 |
| `sens_a2_attrition_d1` | 54 | 30 | 1,620 |
| `sens_a2_reference_d1` | 18 | 30 | 540 |
| `sens_a2_attrition_d7` | 54 | 30 | 1,620 |
| `sens_a2_reference_d7` | 18 | 30 | 540 |
| `sens_a2_attrition_d30` | 36 | 20 | 720 |
| `sens_a2_refine_d1` | 78 | 30 | 2,340 |
| `sens_a2_refine_d7` | 78 | 30 | 2,340 |
| `sens_a2_refine_d30` | 52 | 20 | 1,040 |
| `sens_a2_reference_d30` | 12 | 20 | 240 |
| `sens_a3_propagation` | 352 | 30 | 10,560 |
| `sens_a4_feasibility_stress` | 48 | 50 | 2,400 |
| **total** | **1,844** | | **55,280** |

These are the *refinement* counts the specification reserves for boundary
cells, applied to every cell. See §6 for why that is affordable and §8 for the
deviation this represents.

## 6. Measured cost, and a corrected projection

The plan this programme was scoped against projected 17 s per replication at a
1-day survey and 110–180 s at 7 days, extrapolated from the corrected pilot's
file timestamps. **Direct measurement contradicts that**
(`scripts/probe_sensitivity_runtime.py`, each cell in a fresh process, 2
replications timed):

| probed cell | window | s / replication | peak RSS |
|---|---|---:|---:|
| static, small landscape | 1 day | 2.20 | 132 MB |
| UAV, small landscape | 1 day | 2.23 | 136 MB |
| UGV, large + low traversability | 1 day | 1.91 | ~440 MB |
| UGV array, large + low | 1 day | 1.96 | ~440 MB |
| UAV sweep cell (max dwell) | 1 day | 2.33 | ~440 MB |
| UGV sweep cell (max dwell, payload 1.5) | 1 day | 2.07 | ~450 MB |
| static, hard context | 7 days | 2.72 | 960 MB |
| UGV array, hard context | 7 days | 2.53 | ~960 MB |
| static, hard context | 30 days | 4.25 | 1,059 MB |
| UGV array, hard context | 30 days | 4.95 | 1,067 MB |

Two conclusions, both of which change the execution strategy:

1. **Survey duration is not the dominant cost driver.** Thirty times the window
   costs about twice the time, not thirty times. The static network records a
   fixed six occasions regardless of window length, and mobile detection work is
   pruned by receiver interval, so only truth generation scales with duration.
   The pilot-derived 110–180 s/replication figures were computed as
   span × workers ÷ cells, which assumes perfect packing across a span that
   demonstrably contained idle gaps.
2. **The real 30-day constraint is memory, not time** — about 1.07 GB resident
   per worker. At 31 GB total, 16 workers is ~17 GB and safe; the corrected
   programme's `-j 8` restriction for long-window tiers is not needed here.

Two whole batches were then measured end to end, which is the number that
actually matters because it includes worker startup and imperfect packing:

| batch | cells × reps | wall clock at `-j 16` | core-seconds per replication |
|---|---|---:|---:|
| `sens_a1_reference` | 72 × 10 | 9 min 33 s | 6.9 |
| `sens_a1_uav_noise_dwell` | 360 × 10 | 20 min 12 s | 5.4 |

**Consequence for the staged design.** The specification's Stage A / Stage B
split exists to control cost: screen at ~10 replications, then refine the
boundary cells at 30–50. At 5.4 core-seconds per replication that constraint is
gone — the *entire* grid at the refinement count is about 70 core-hours, or
roughly 4.5 hours of wall clock at `-j 16`, comfortably inside the 48-hour
budget.

The programme therefore runs **every cell at 30 replications** (50 for the
feasibility stress cells, whose binary outcome has the widest interval per
replication; 20 for the 30-day tier, which costs about twice a 1-day cell). This
strictly dominates the staged alternative: it gives boundary-grade precision
everywhere rather than only where a low-power screening pass happened to flag a
boundary, and it removes the risk of a real crossover being missed because 10
replications were too noisy to flag it.

Peak resident memory is ~1.1–1.3 GB per worker including the 30-day cells, so
`-j 16` fits in 31 GB; the corrected programme's `-j 8` restriction for
long-window tiers is not needed here.

## 7. Execution order

1. `python scripts/gen_sensitivity_manifests.py` — write the manifests.
2. `python scripts/validate_sensitivity_manifests.py` — 58 pre-flight checks:
   every scenario validates, every family joins, every swept level resolves to
   the intended value. **Gate: all must pass.**
3. `python scripts/probe_sensitivity_runtime.py` — confirm cost before long
   batches. **Gate: re-run if the grids change.**
4. Analysis 1: reference, then the three sweeps.
5. Baseline reproduction check against `results/corrected_v2`. **Gate: interpret
   nothing until this passes.**
6. Analysis 2 (1-day, 7-day, then 30-day), Analysis 3, Analysis 4.
7. Boundary refinement, sized from measured cost.
8. `scripts/analyze_sensitivity.py`, then `scripts/make_sensitivity_figures.py`.
9. Quality control, then the written synthesis.

## 8. Deviations from the specification, collected

| specification | what this programme does | why |
|---|---|---|
| Stage-A representative subset across all factor combinations | 9 named contexts, a fraction of the 72-cell cross | full cross is unreadable as facets and disproportionate to the question |
| payload interpolation "interpolates the actual sensor parameter(s)" | interpolates self-noise, array gain and payload quality gain; gates `array_size` at 1 or 4; holds payload mass fixed | mass is a mobility parameter; microphone count is a gate in this model, not array physics |
| attenuation grid `0, 0.005, 0.01, 0.02, 0.04, 0.08` × 2 path models | 11 combinations, not 12 | the two formulations are identical at zero attenuation; a row that must count once |
| screen at ~10 replications, refine flagged cells at 30–50 | every cell at 30 (50 for feasibility, 20 for the 30-day tier); the "preferably 50" upgrade is not applied | measured cost is ~3× lower than projected; the staged split was purely a cost control, and refining everywhere avoids missing a crossover that a low-power screen failed to flag |
| attrition at 1/7/30 days across all contexts | 30-day tier at 2 contexts | a 30-day cell costs about twice a 1-day one and carries ~1.1 GB per worker; the two retained contexts are the hard corner and the easy control |
| vegetation attenuation held at the current baseline | outer factor at 0.0 and 0.02 dB/m | project owner's direction; the zero-attenuation assumption is not platform-neutral |
| "vary the actual quantity that controls deployed station number" | two arms, grid and random placement | under grid placement that quantity does not exist in isolation: count and array geometry move together, non-monotonically (see §4) |

## 9. Defects found by the quality-control checks

Both were found by the checks described in §7 rather than by inspection, and
both are recorded here because each would have produced a plausible-looking but
wrong result:

1. **Swept parameters were dropped before reaching the output.** The adapters
   reported the realized self-noise, dwell and sensor values, but the
   replication-row schema is a union of *named* keys
   (`_V2_OPERATIONAL_KEYS` in `simulation/engine.py`) and the new keys were not
   registered there, so they never reached the parquet tables. A sweep whose
   parameter silently failed to take effect is indistinguishable from a sweep
   whose parameter has no effect — the first is a bug, the second a finding.
   Fixed, and now pinned end to end (`tests/unit/test_adapter_realized_columns.py`),
   not only at the adapter boundary where the original test passed.

2. **The reference join duplicated every comparator row.** Joining a sweep to
   its nominal reference on `truth_id` alone is wrong: the truth digest covers
   only the environment, community, duration, support grid and master seed, so a
   single truth is observed at *every* level of any factor outside that set —
   including vegetation attenuation. Each sweep row was therefore paired with
   reference rows from both attenuation levels. The join key is now `truth_id`
   plus every factor the two frames share.

The first defect invalidated the batches already run, which were discarded and
re-run; that is also what made the replication increase in §6 free.

## 10. Assumptions carried forward from the corrected model

Unchanged here, and material to every result:

- Resource rate constants, disturbance amplitude, radii and recovery time, and
  the mode-exposure weights are **plausible orderings, not measurements**.
- The budget caps (2200 cost units, 19 person-hours) are calibrated to a 1-day
  pilot survey scale, not to real budgets.
- Static stations receive no deployment disturbance, an asymmetry in a
  mobile-versus-static comparison.
- Zero vegetation attenuation is the most UGV-favourable setting the model
  offers; at 0.1 dB/m the UGV retains 15 % of its detections and the UAV 37 %.
  This is why attenuation is an outer factor here rather than a fixed baseline.

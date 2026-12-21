# CLAUDE.md — Platform-selection sensitivity and decision-boundary analyses

## Objective

Extend the existing paired forest passive-acoustic-monitoring simulation to address the main remaining scientific concerns without changing the current manuscript or overwriting existing results.

Implement and run five analyses:

1. multidimensional sensitivity of UAV noise/dwell, UGV dwell/payload, and static-station effort;
2. attrition-threshold analysis;
3. propagation sensitivity across vegetation-attenuation magnitudes;
4. integration of operational feasibility with ecological performance;
5. sensitivity and justification of the practical-equivalence threshold.

The required output is not merely another set of rankings. Identify **decision boundaries**: the parameter combinations at which the preferred architecture changes or becomes practically equivalent.

Do not use internal development language such as “legacy,” “corrected,” “tier,” or numbered internal test labels in figures, tables, or manuscript-facing text.

---

## Non-negotiable analysis rules

- Preserve the paired design. Within every scenario and replication, all platforms must share the same `truth_id` and latent ecological realization.
- When a sensitivity factor changes, reuse the same latent truths across factor levels wherever technically possible.
- Bootstrap `truth_id` blocks, not individual platform rows.
- Report ecological responses separately:
  - `support_richness_recall`;
  - `rare_species_detection_probability`;
  - `false_absence_rate`;
  - `source_recall`.
- Do not construct a weighted global platform score.
- Keep conditional ecological performance and operational feasibility distinct, then provide an explicitly defined feasibility-adjusted analysis.
- Never silently discard infeasible runs. Retain them in feasibility denominators.
- Preserve all existing results. Write new outputs to a new results root, for example:
  - `results/platform_sensitivity_v1/`
  - `analysis/platform_sensitivity_v1/`
  - `figures/platform_sensitivity_v1/`
- Record the git commit, configuration, random seed, runtime, number of completed runs, number of failures, and number of infeasible runs.
- Verify that the nominal parameter setting reproduces the current baseline within Monte Carlo tolerance before interpreting new analyses.
- Use manuscript-facing platform names: `Static`, `UAV`, `UGV`, and `UGV array`.

---

## Phase 0 — Repository audit and execution plan

Before changing code:

1. locate the current simulation entry points, scenario manifests, parameter definitions, output schemas, and figure-generation scripts;
2. identify the exact parameter names and units controlling:
   - static station count/effort;
   - UAV platform noise;
   - UAV recording dwell;
   - UGV recording dwell;
   - UGV payload sensor advantage;
   - static attrition;
   - vegetation attenuation;
   - operational infeasibility;
   - practical-equivalence classification;
3. identify the baseline values used in the current manuscript;
4. confirm how `truth_id` pairing is generated and preserved;
5. estimate the run count and computational cost of the requested design.

Write `analysis/platform_sensitivity_v1/analysis_plan.md` before launching the full programme. Include the selected factor grids, expected run count, staged execution strategy, and any deviations from the designs below.

Do not guess parameter names. Adapt the plan to the repository after inspection.

---

# Analysis 1 — Multidimensional platform sensitivity

## Scientific question

Are the reported platform regimes robust to the nominal architecture settings, and where do platform-preference crossovers occur?

The analysis must distinguish the following mechanisms:

- static temporal persistence and simultaneous spatial replication;
- UAV platform noise and recording dwell;
- UGV recording dwell and payload-enabled sensor performance.

## Parameterization

Use normalized factors around the current nominal values so that results remain interpretable even if implementation parameters differ.

### Static station effort

Vary the available static effort through the actual quantity that controls deployed station number or simultaneous receiver coverage.

Preferred normalized levels:

```text
0.50, 0.75, 1.00, 1.25, 1.50 × nominal effort
```

Record the realized station count and realized recording effort at each level. If integer station counts cause duplicate levels, use the nearest distinct feasible counts and document them.

### UAV noise and dwell

Vary jointly:

```text
UAV noise offset relative to nominal: -10, -5, 0, +5, +10 dB
UAV dwell multiplier:                 0.5, 1, 2, 4 × nominal
```

A negative noise offset means a quieter UAV. Confirm that the change acts on the effective recording noise floor and not unrelated environmental noise.

### UGV dwell and payload

Vary jointly:

```text
UGV dwell multiplier: 0.5, 1, 2, 4 × nominal
Payload interpolation: 0, 0.25, 0.5, 0.75, 1.0, 1.5
```

Define payload interpolation so that:

- `0` = equal-sensor UGV;
- `1` = current nominal payload-realistic UGV array;
- intermediate values interpolate the actual sensor parameter(s);
- `1.5` extrapolates the same physical sensor advantage only if this is meaningful and numerically valid.

If the payload advantage is represented by several parameters, interpolate them transparently and report the realized sensor noise, gain, receiver count, height, or detection parameter at every level. Do not call it an “array effect” unless the model explicitly represents array physics.

## Scenario design

Use a staged design to control computational cost.

### Stage A: coarse screening

Run the factor grids with approximately 10 paired replications per cell across a representative subset that includes:

- balanced and cryptic communities;
- common and rare temporal regimes;
- small and large landscapes where relevant;
- equal calendar time, equal cost, and equal labour;
- at least one high- and one low-traversability condition.

### Stage B: boundary refinement

Identify cells where:

- the preferred platform changes between adjacent factor levels;
- the mean paired difference is within 0.05 of zero;
- the probability of being best is below 0.80;
- feasibility changes materially.

Rerun these boundary regions with at least 30 paired replications, preferably 50 where practical.

## Required outcomes

For each ecological response, produce:

1. mean performance with 95% paired bootstrap intervals;
2. mean paired differences;
3. probability each platform is best;
4. practical-equivalence classification;
5. feasibility rate;
6. realized effort and recording time.

## Required figures

Create manuscript-quality PDF, SVG, and PNG versions:

- `fig_sensitivity_uav_noise_dwell`  
  Heatmaps of Static/UAV/UGV preference or paired difference across UAV noise and dwell. Facet rather than average over community, budget, and other scientifically important factors.

- `fig_sensitivity_ugv_dwell_payload`  
  Heatmaps across UGV dwell and payload interpolation, with contours or boundaries marking Static–UGV equivalence and UGV–UGV-array separation.

- `fig_sensitivity_static_effort`  
  Platform outcomes versus realized static station count/effort. Show where static performance becomes equivalent to or worse than mobile alternatives.

- `fig_decision_boundaries_summary`  
  A compact synthesis showing the main crossover boundaries for UAV noise/dwell, UGV dwell/payload, and static effort. This should answer: “How much must a mechanism change before platform preference changes?”

## Interpretation required

The written summary must explicitly distinguish:

- regimes robust across the tested parameter range;
- regimes that depend strongly on the nominal setting;
- parameter combinations where UAV or UGV becomes preferred;
- combinations where platforms are practically equivalent;
- whether the current nominal configuration lies near or far from a decision boundary.

---

# Analysis 2 — Static attrition-threshold analysis

## Scientific question

At what daily static-station attrition probability does the UGV become equivalent to or outperform the static network, and how does this threshold depend on survey duration and response metric?

## Design

Evaluate survey durations:

```text
1, 7, 30 days
```

Start with attrition probabilities:

```text
0, 0.01, 0.025, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50
```

Use an adaptive refinement step around every Static–UGV crossover. Add intermediate probabilities until the crossover interval is no wider than 0.025, or until computational limits are reached.

Use the same latent truths across attrition probabilities where possible.

Retain the current severe `0.5` case, but treat it as the upper stress-test endpoint rather than the principal result.

## Define the crossover

For each duration, metric, and resource constraint, report:

1. the probability where the mean paired difference changes sign;
2. the interval where the difference enters the practical-equivalence region;
3. the probability where `P(UGV best) > 0.5`;
4. the probability where `P(UGV best) > 0.8`, if reached.

Do not report a single universal threshold if thresholds differ by response or resource constraint.

## Required figure

Create `fig_attrition_threshold` with:

- attrition probability on the x-axis;
- platform performance or Static–UGV paired difference on the y-axis;
- separate curves for 1, 7, and 30 days;
- shaded practical-equivalence band;
- crossover annotations;
- separate panels for support richness recall and rare-species detection;
- resource conditions shown as facets, not pooled.

## Required interpretation

State:

- whether realistic low attrition rates preserve the static advantage;
- the minimum attrition level at which UGV equivalence or preference appears;
- how the threshold moves with survey duration;
- whether the current `0.5` stress test is far beyond the inferred crossover.

---

# Analysis 3 — Propagation sensitivity across attenuation magnitudes

## Scientific question

Do platform rankings remain stable when forest attenuation magnitude changes, not merely when the spatial path formulation changes?

## Design

Evaluate both:

```text
midpoint-canopy
path-integrated
```

Use vegetation-attenuation coefficients:

```text
0, 0.005, 0.01, 0.02, 0.04, 0.08 dB m^-1
```

If the repository or literature-calibrated parameterization indicates a more appropriate range, revise it in `analysis_plan.md`, but retain `0` and the current `0.02 dB m^-1` reference level.

Do not average away source and receiver height effects. Retain the existing vertical guild structure and platform receiver geometries.

Where computationally feasible, include at least two ambient-noise conditions or sensor-noise settings to test whether attenuation and noise interact. Treat this as optional only if it would multiply the run count unreasonably.

## Required outcomes

For each attenuation magnitude and path formulation, report:

- absolute detections;
- support richness recall;
- rare-species detection probability;
- false-absence rate;
- source recall;
- preferred platform;
- probability each platform is best;
- practical-equivalence result.

## Required figure

Create `fig_propagation_magnitude` with:

- attenuation magnitude on the x-axis;
- metric or paired difference on the y-axis;
- separate lines for Static, UAV, and UGV;
- midpoint and path-integrated formulations as facets or line types;
- explicit markers where the preferred platform changes.

Also create a compact `fig_propagation_preference_map` if preference changes occur across attenuation and scenario factors.

## Required interpretation

Determine whether:

- propagation changes only absolute detection levels;
- attenuation magnitude changes platform ordering;
- receiver geometry makes one architecture more sensitive to forest attenuation;
- the current spreading-only core comparison is located inside a stable or unstable preference region.

---

# Analysis 4 — Integrating feasibility with ecological performance

## Scientific question

How does platform preference change when the probability of completing a survey is considered together with ecological performance?

## Two-part reporting

For every platform and scenario, report:

1. `P(feasible)`;
2. `E[M | feasible]`, ecological performance conditional on mission feasibility.

Do not replace this two-part result with a single score.

## Feasibility-adjusted ecological metrics

In addition, compute transparent “effective” metrics that treat operational failure as zero ecological information:

For higher-is-better metrics:

```text
effective_M = I(feasible) * M
```

For false-absence rate:

```text
effective_detection_success = I(feasible) * (1 - FAR)
effective_FAR = 1 - effective_detection_success
```

Thus an infeasible mission receives:

- `0` for support richness, rare-species detection, and source recall;
- `1` for effective false-absence rate.

Report both the conditional and effective results. Clearly label the effective analysis as a decision convention, not an ecological observation.

## Required figures

Create:

- `fig_feasibility_performance_two_part`  
  For each platform/scenario, show feasibility probability alongside conditional ecological performance.

- `fig_feasibility_adjusted_preference`  
  Compare conditional preference maps with feasibility-adjusted preference maps.

- `fig_feasibility_tradeoff`  
  Scatter plot with `P(feasible)` on one axis and conditional ecological performance on the other. Use the Pareto frontier to identify dominated and non-dominated platform choices.

## Required interpretation

Report:

- scenarios where a platform performs well only conditional on successful deployment;
- scenarios where feasibility changes the preferred platform;
- whether UGV advantages survive when mission failure is penalized;
- whether Static or UAV is preferred because of reliability rather than conditional ecological performance.

Never pool infeasibility across experiments with different scenario definitions without clear stratification.

---

# Analysis 5 — Practical-equivalence threshold sensitivity

## Scientific question

How dependent are the reported tie frequency and platform conclusions on the selected 0.02 practical-equivalence threshold?

## Threshold grid

For all 0–1 recall/probability metrics, recompute classifications at:

```text
0, 0.005, 0.01, 0.02, 0.03, 0.05
```

Treat threshold `0` as numerical winner-takes-all, except exact ties.

Do not apply RMSE thresholds unless those diagnostics are explicitly retained in this analysis.

## Required outcomes

At each threshold, report:

- number and proportion of practically equivalent contrasts;
- winner counts by platform;
- transitions from platform-preferred to equivalent;
- scenario cells whose classification is stable across all thresholds;
- scenario cells highly sensitive to threshold choice;
- changes in the main narrative conclusions.

Also calculate the empirical distribution of absolute paired differences so the threshold can be interpreted on the observed effect scale.

## Justification framework

Do not present `0.02` as a universal biological constant. Frame it as a decision tolerance corresponding to a two-percentage-point difference on 0–1 response scales.

The analysis must answer:

- whether the main platform regimes remain unchanged from 0.01 to 0.05;
- whether 0.02 lies in a region where tie frequency changes gradually or abruptly;
- whether conclusions depend on a small set of near-zero contrasts.

## Required figures

Create:

- `fig_equivalence_threshold_sensitivity`  
  Threshold versus proportion equivalent and winner counts.

- `fig_effect_size_distribution`  
  Distribution of absolute paired differences, with vertical lines at all tested thresholds.

- `fig_preference_stability`  
  Scenario-by-threshold classification heatmap.

## Required interpretation

Recommend one of the following:

1. retain 0.02 because conclusions are stable and it is a transparent two-percentage-point tolerance;
2. report multiple thresholds because classification is sensitive;
3. replace fixed equivalence classification with continuous paired differences and probabilities if no stable threshold exists.

---

# Statistical and computational requirements

## Bootstrap

- Use 95% percentile bootstrap intervals.
- Resample `truth_id` blocks.
- Preserve all platform rows and factor levels belonging to each selected block.
- Use at least 2000 bootstrap draws for final figures.
- A smaller number may be used during screening, but final outputs must be regenerated with 2000 draws.
- Record the bootstrap seed.

## Preference probability

For each matched replication:

- determine the best platform for the metric;
- split credit equally among exact ties;
- aggregate across paired replications.

For lower-is-better metrics, reverse the comparison correctly.

## Practical equivalence

Use mean paired differences for equivalence classification unless the current analysis code intentionally uses another definition. Document the exact rule in the output README and ensure it is identical across analyses.

## Infeasible runs

- Preserve explicit infeasibility reason codes.
- Distinguish:
  - no valid deployment location;
  - no reachable sampling target;
  - resource-infeasible;
  - computational failure.
- Computational failures must not be reclassified as platform infeasibility.
- Produce an audit table of all exclusions from conditional metric means.

## Determinism and validation

Add or run checks confirming:

- baseline reproduction at nominal factor values;
- identical `truth_id` sets across paired platforms;
- identical `truth_id` sets across sensitivity levels where intended;
- no accidental averaging across community, budget, duration, or traversability before plotting;
- parameter changes reach the observation model;
- figures use `factor_platform`, not an internal engine label that merges UGV variants;
- every plotted mean has a known denominator.

---

# Required deliverables

Create the following structure, adapting paths to the repository:

```text
analysis/platform_sensitivity_v1/
    analysis_plan.md
    run_manifest.csv
    parameter_mapping.md
    quality_control.md
    results_summary.md
    manuscript_implications.md
    data/
        sensitivity_uav_noise_dwell.csv
        sensitivity_ugv_dwell_payload.csv
        sensitivity_static_effort.csv
        attrition_threshold.csv
        propagation_magnitude.csv
        feasibility_two_part.csv
        feasibility_adjusted.csv
        equivalence_threshold.csv

figures/platform_sensitivity_v1/
    fig_sensitivity_uav_noise_dwell.{pdf,svg,png}
    fig_sensitivity_ugv_dwell_payload.{pdf,svg,png}
    fig_sensitivity_static_effort.{pdf,svg,png}
    fig_decision_boundaries_summary.{pdf,svg,png}
    fig_attrition_threshold.{pdf,svg,png}
    fig_propagation_magnitude.{pdf,svg,png}
    fig_feasibility_performance_two_part.{pdf,svg,png}
    fig_feasibility_adjusted_preference.{pdf,svg,png}
    fig_feasibility_tradeoff.{pdf,svg,png}
    fig_equivalence_threshold_sensitivity.{pdf,svg,png}
    fig_effect_size_distribution.{pdf,svg,png}
    fig_preference_stability.{pdf,svg,png}
```

Also create:

```text
analysis/platform_sensitivity_v1/manuscript_insertions.tex
```

This file should contain concise, optional manuscript-ready text for:

- Methods;
- Results;
- Discussion;
- figure captions.

Do not edit the manuscript automatically.

---

# Expected scientific outcomes

The analyses must be capable of supporting any of the following outcomes; do not force the results into the current narrative.

## Outcome A — Robust regimes

If Static remains preferred across broad changes in mobile-platform parameters, the paper can claim that persistence and simultaneous sampling dominate detection-oriented surveys over a wide parameter range.

If UAV or UGV preference appears only under extreme assumptions, report that explicitly.

## Outcome B — Quantifiable crossover boundaries

If platform preference changes at moderate parameter values, report the boundary, for example:

- maximum UAV noise compatible with equivalence to Static at a given dwell;
- minimum UGV dwell or payload improvement needed to exceed Static;
- minimum static station effort needed to retain preference;
- attrition probability at which UGV becomes equivalent or preferred;
- attenuation magnitude at which platform ordering changes.

These decision boundaries would become the main contribution.

## Outcome C — Feasibility reverses conditional rankings

If a platform performs well conditional on deployment but loses after infeasibility is included, the manuscript must distinguish ecological capability from operational suitability.

## Outcome D — Practical-equivalence result is threshold-sensitive

If the proportion of ties changes sharply around 0.02 or platform conclusions change under nearby thresholds, do not retain a single unqualified “23% equivalent” claim. Report a threshold range or continuous sensitivity result.

## Outcome E — Current conclusions are not robust

If reasonable parameter changes reverse the nominal platform regimes, state this clearly. Reframe the paper as a decision-support framework demonstrating how assumptions determine platform choice, rather than as evidence for fixed platform rankings.

---

# Final synthesis

`results_summary.md` must end with a concise answer to each question:

1. How quiet and how long-dwelling must a UAV be before it becomes equivalent to or better than Static or UGV?
2. How much UGV dwell or payload advantage is required to change platform preference?
3. How does static station effort shift the platform boundary?
4. At what attrition probabilities do Static–UGV crossovers occur at 1, 7, and 30 days?
5. Does attenuation magnitude alter platform ordering?
6. Which preferences change when mission feasibility is included?
7. Are conclusions stable to practical-equivalence thresholds from 0.01 to 0.05?
8. Which current manuscript claims are supported, weakened, or contradicted?

Do not conclude the task until the run manifest, quality-control checks, analysis tables, figures, and written synthesis are complete.

# CORRECTIVE_IMPLEMENTATION_PLAN.md

## Purpose

This file is an execution plan for continuing the `forest_acoustics` simulation project from the current handoff state. It concerns the simulator, experiment infrastructure, verification, result provenance, and technical documentation only. It does not request manuscript drafting or publication prose.

The repository already contains a substantial working implementation and a completed first platform-comparison program. The next task is not to rebuild the project from scratch. It is to preserve the existing baseline, correct the remaining structural issues in priority order, and determine whether the current static-vs-UAV-vs-UGV preference map survives the corrected model.

---

# 1. Execution mode

## 1.1 Primary-agent execution is the default

Do **not** depend on subagent spawning.

The previous handoff records that subagent delegation was unreliable in the available environment because of session limits and unavailable model endpoints. The primary Claude Code agent may therefore execute the work directly, sequentially, and in small reviewable tasks.

Optional subagents may be used only when:

- the environment actually supports them;
- they provide a clear benefit;
- failure to spawn them does not block progress.

There is no minimum subagent count, no mandatory delegation pattern, and no requirement to use Sonnet 5 subagents.

Whether work is performed directly or optionally delegated, keep tasks small, testable, and dependency-aware.

## 1.2 No authorship or coauthorship claims

Claude, Anthropic, and any optional subagents are software assistants only.

Do not:

- claim authorship or coauthorship of the repository, software, experiments, documentation, results, or any publication;
- add Claude, Anthropic, model names, or AI identities to `AUTHORS`, `CITATION.cff`, package metadata, licenses, acknowledgements, source headers, reports, or result provenance;
- add an AI `Co-authored-by` trailer;
- change Git author or committer identity to an AI identity;
- create commits, tags, or releases unless the human owner explicitly requests them.

All intellectual and scholarly ownership remains with the human project owner and human research team.

## 1.3 Do not overwrite the current baseline

The handoff identifies the last recorded repository state as:

```text
main @ 866f758
837 tests green
ruff clean
mypy clean
```

It also records two existing commits:

```text
e067d8f  capabilities + Priority-1/analysis
866f758  UGV tiers + docs
```

Before changing scientific behavior:

1. inspect the actual current Git state rather than assuming it still matches the handoff;
2. record `git status`, current branch, and current commit;
3. run the current tests, Ruff, and mypy;
4. record hashes of the current T1--T6 manifests and canonical result summaries;
5. preserve the current result program unchanged;
6. write corrected outputs under a new namespace, such as:

```text
results/corrected_v2/
```

Do not delete or overwrite current result directories.

## 1.4 Existing uncommitted artifacts

The handoff reports these as local-only artifacts:

```text
scripts/build_report.py
results/program/report/report.tex
results/program/report/report.pdf
```

Verify whether they are still uncommitted. Do not commit them unless the human owner explicitly asks. Do not lose them.

## 1.5 Do not tune toward the previous ranking

The purpose of the corrective pass is to test the robustness of the conclusions.

Do not:

- adjust parameters merely to restore the previous winner;
- hide ranking reversals;
- suppress failed or inconvenient scenarios;
- redefine metrics after observing the result without versioning and documentation;
- describe exploratory assumptions as empirical calibration.

---

# 2. Authoritative status from the handoff

## 2.1 Implemented and working

The current code already includes:

- static, UAV, and UGV survey pipelines;
- repeated UAV/UGV sorties;
- coverage-pass relocation;
- mobile detection histories with `K = n_passes`;
- survey-area scaling;
- 12-guild communities across four vertical strata;
- common and rare temporal regimes;
- equal-time, cost-proxy, and static-labour-proxy comparisons;
- static attrition;
- equal and payload sensor regimes;
- UGV microphone-array configuration;
- occupancy-map RMSE;
- localization capability proxy;
- first-order animal movement;
- graceful UGV non-deployment;
- deterministic parallel experiment execution;
- checkpointing and resume;
- scenario failure capture;
- six experiment tiers;
- factorial first-order sensitivity;
- causal-ablation utilities;
- report generation.

The completed program described in the handoff contains:

```text
6 tiers
364 cells
100 replications per cell
0 failures
```

The older `priority1_full` run is a separate earlier result set and must not be confused with the final T1--T6 program.

## 2.2 Canonical legacy findings

Treat the current final report as the legacy baseline:

- static stations dominate the broad easy and equal-cost envelope;
- UAVs win selected hard-logistics, long-duration, low-traversability, labour-proxy regimes;
- UGVs or UGV arrays win selected ground-traversable, long-dwell, cryptic-species, and payload-capability regimes;
- there is no universal winner.

These are results of the current model, not facts to preserve at all costs.

## 2.3 Existing operational gotchas

Preserve or correct these known issues:

### `--prune-cells` and `--resume`

Pruning cell directories prevents later complete re-aggregation because aggregation reads per-cell directories. Do not use `--prune-cells` for any corrected run that may need partial reruns or re-aggregation.

### `ugv_array` identity

The engine may report `platform="ugv"` while the manifest identity is `factor_platform="ugv_array"`.

For analysis:

- use the manifest platform identity where the experimental distinction matters;
- preserve both engine platform class and manifest configuration identity in outputs;
- do not merge UGV and UGV-array results accidentally.

### Runtime estimation

Do not estimate full-batch runtime from a lightweight survey helper alone.

Before each large rerun:

1. time representative heavy scenario cells end-to-end;
2. use 2--3 replications;
3. include static, UAV, UGV, large area, rare temporal regime, and low traversability;
4. estimate storage as well as CPU time.

---

# 3. Clarification of experiment completion

The six current tiers are complete as currently defined. However, they do not fully execute every matrix originally proposed in the earlier experiment-design document.

Do not state broadly that “Priorities 2--5 are not run.” Instead state precisely:

- T4 contains a compact movement/disturbance robustness tier, but not the full disturbance amplitude-radius-recovery-settling matrix originally envisioned.
- T3 and T6 contain selected capability and payload ablations, but not every full causal-ablation combination.
- The current program does not exhaustively optimize within-platform survey design.
- The robustness tier perturbs propagation parameters and classifier behavior, but does not yet compare genuinely different propagation formulations.
- Continuous total-order Sobol analysis exists in code but was not run as the main program sensitivity analysis.
- Hybrid platform coordination and real imported landscapes are still absent.

---

# 4. Confirmed structural issues

## 4.1 Platform-specific latent truth

Static, UAV, and UGV currently construct different sensing layouts and independently generate:

- occupancy;
- source locations;
- source heights;
- calls.

The same numerical seed does not guarantee the same ecological realization because the platforms use different layouts, dimensions, and random-consumption patterns.

### Required correction

Generate one platform-independent latent truth for each non-platform scenario combination and replication:

\[
\mathcal{T}^{(r)}
=
\left\{
\mathcal{E}^{(r)},
\mathbf Z^{(r)},
\mathbf X^{(r)},
\mathbf C^{(r)}
\right\}.
\]

Every platform observes that truth:

\[
\mathbf Y_p^{(r)}
=
\mathcal O_p
\left(
\mathcal T^{(r)},
\Pi_p,
\Theta_p
\right),
\qquad
p\in\{\mathrm{static},\mathrm{uav},\mathrm{ugv}\}.
\]

Platform disturbance may derive a platform-specific disturbed call set, but it must not regenerate the baseline animals or potential calls.

## 4.2 Site-bound acoustic observation

Calls are currently offered only to their nominal home or nearest site.

This prevents:

- overlapping static detection spaces;
- one call being detected by multiple receivers;
- physically realistic cross-site detections;
- realistic effects of station density;
- multi-receiver localization;
- separation between ecological source location and receiver location.

### Required correction

For every call and every receiver active at the call time, evaluate detection when the pair is physically plausible:

\[
p_{c,m}
=
P\left(
Y_{c,m}=1
\mid
L^{\mathrm{received}}_{c,m},
N_m,
Q_m
\right).
\]

Preserve separate fields for:

```text
source_id
source_site_id
receiver_id
receiver_target_site_id
```

## 4.3 Budget labels are stronger than the implemented constraints

Current `equal_cost` is a first-order cost proxy.

Current `equal_labor` constrains static deployment labour while mobile per-sortie labour is effectively not enforced.

Repeated mobile sorties and passes are reflected in operational outputs but not fully in the budget constraint that determines permitted effort.

### Required correction

Implement realized resource accounting and enforce caps for all platforms.

## 4.4 Approach disturbance direction is inverted

The current approach implementation moves the origin of an exponentially decaying disturbance earlier. This gives additional recovery time and reduces suppression at recording start.

That is opposite to the stated design intent that approach should add disturbance.

### Required correction

Replace the earlier-timestamp shortcut with an explicit approach, active-presence, quieting, and recovery model.

## 4.5 Disturbance diagnostics do not use the exact simulated history

The analytic effective-recording diagnostic and the actual thinning process do not currently represent the same approach history.

### Required correction

Use one disturbance-state definition for:

- call thinning or call-rate modification;
- recovery curves;
- effective recording time;
- minimum settling time;
- disturbance diagnostics.

## 4.6 Localization is a capability proxy

The current metric is approximately:

\[
e_{\mathrm{proxy}}
=
\frac{d_{\mathrm{source,receiver}}}{M},
\]

where \(M\) is microphone-array size.

The array advantage is therefore built into the definition.

### Required correction

Rename the metric:

```text
localization_capability_proxy_m
```

Exclude it from headline platform-selection claims and best-platform counts. Retain it only as an explicitly described proxy unless a physical localization model is later implemented.

## 4.7 UGV landscape stream replay

The UGV pipeline requests the landscape RNG stream again when constructing graph obstacles. Because named streams are regenerated deterministically, this can replay the start of the landscape sequence and induce unintended correlation.

### Required correction

Use a distinct stable stream or namespace for traversability and obstacles.

## 4.8 UGV routing policy is not consumed

The UGV planner uses a deterministic greedy graph-cost ordering and ignores the configured route-policy field.

### Required correction

Implement a common route-policy interface and make the UGV planner actually consume its configured policy.

## 4.9 Route-policy provenance is inaccurate

The experiment runner writes:

```text
policy = none
```

instead of the resolved policy.

### Required correction

Store the actual static placement policy, UAV routing policy, and UGV routing policy.

## 4.10 Vertical composition metrics are insufficient

The raw canopy-to-ground ratio is unstable when ground detections are zero. The bounded high-stratum fraction is safer but can still hide low absolute detection totals.

### Required correction

Add absolute and recall-based guild metrics by vertical stratum.

## 4.11 Interaction claims need direct interaction estimates

First-order eta-squared values do not demonstrate interactions.

### Required correction

Quantify at least:

```text
platform x traversability
platform x sensor regime
platform x budget
platform x duration
platform x temporal regime
platform x community
```

## 4.12 Propagation robustness is parameter-only

The current robustness program changes coefficients, not the propagation structure.

### Required correction

Add at least one genuinely different propagation formulation, preferably path-integrated vegetation attenuation.

---

# 5. Important non-issues and points not to regress

## 5.1 Mobile occupancy is not universally K=1

The final UAV and UGV code forms repeated coverage passes and allocates one occupancy occasion per pass.

Do not reintroduce the stale claim that mobile surveys always use one occasion.

The correct statement is:

> Mobile occasion count is `K = n_passes`; in large or difficult scenarios `K` may approach one because a complete pass consumes most of the survey window.

## 5.2 Animal movement not favouring mobile is not automatically a bug

The current movement model can favour persistent static sensors because passive acoustic detection requires space-time coincidence.

Do not tune movement merely to create a mobile-platform advantage.

The relevant correction is multi-receiver geometry, not forcing movement to reward mobile platforms.

## 5.3 Static dominance in simple scenarios is a valid possible result

Do not add complexity solely to ensure that every platform wins somewhere.

A corrected model may still produce large static-dominated regions.

---

# 6. Target shared-truth architecture

## 6.1 Common ecological support

Create a platform-independent object, for example:

```python
@dataclass(frozen=True)
class EcologicalSupport:
    site_id: np.ndarray
    x_m: np.ndarray
    y_m: np.ndarray
    ground_z_m: np.ndarray
    habitat_covariate: np.ndarray
    canopy_height_m: np.ndarray
```

Construct it from environment and experiment configuration, not platform configuration.

Static stations, UAV targets, and UGV targets must refer to the same support.

For UGVs preserve both target and graph-snapped receiver coordinates:

```text
target_site_id
target_x_m
target_y_m
receiver_x_m
receiver_y_m
receiver_z_m
```

## 6.2 Shared latent truth

Introduce an immutable or effectively immutable bundle:

```python
@dataclass(frozen=True)
class LatentTruth:
    environment: Environment
    ecological_support: EcologicalSupport
    z_true: np.ndarray
    psi_true: np.ndarray
    sources: SourcePopulation
    calls: CallSet
    truth_id: str
```

Provide:

```python
build_latent_truth(cfg, seed_manager) -> LatentTruth
```

Corrected platform survey entry points should accept `truth=`.

## 6.3 Paired comparison groups

A non-platform factor combination defines one:

```text
comparison_group_id
```

Within that group and replication, every platform must share one:

```text
truth_id
```

Store:

```text
comparison_group_id
truth_id
scenario_id
replication_id
platform
factor_platform
```

in relevant outputs.

## 6.4 Stable RNG namespaces

Use deterministic namespaces rather than repeatedly requesting one broad stream:

```text
truth/landscape
truth/occurrence
truth/movement
truth/calls
truth/traversability
platform/static/siting
platform/static/attrition
platform/static/sensor
platform/uav/routing
platform/uav/disturbance
platform/uav/sensor
platform/ugv/routing
platform/ugv/disturbance
platform/ugv/sensor
platform/<platform>/classifier
```

Adding a new namespace must not change existing namespaces.

Keep the old stream contract only in explicit legacy mode.

---

# 7. Multi-receiver observation model

## 7.1 Call fields

Each call must retain at least:

```text
source_id
source_site_id
species_id
t_s
x_m
y_m
z_m
source_level_db
center_frequency_hz
duration_s
```

## 7.2 Receiver interval fields

Each active receiver interval must retain:

```text
receiver_id
platform
receiver_target_site_id
x_m
y_m
z_m
active_start_s
active_end_s
sensor_config
platform_mode
platform_noise_db
```

## 7.3 Detection fields

Each evaluated or retained detection must preserve:

```text
truth_id
source_id
source_site_id
receiver_id
receiver_target_site_id
platform
t_s
received_level_db
noise_level_db
snr_db
p_detect
detected
classified_species_id
```

## 7.4 Reference and optimized implementations

Implement:

1. a correctness-first all-call/all-active-receiver reference path for small tests;
2. an optimized spatial-index path for production.

Use existing dependencies where possible. Do not add a large dependency without approval.

Candidate pairs may be removed only when detection is impossible under conservative source-level and noise assumptions.

## 7.5 Temporal matching

Evaluate a pair only when:

\[
t_c\in[t_{\mathrm{start}},t_{\mathrm{end}}).
\]

Static receivers may detect the same call simultaneously. A mobile receiver is active only at its realized recording location and interval.

## 7.6 Inference and evaluation

Preserve both:

- receiver-centred detection histories for realistic inference;
- source-centred detection recall for simulation evaluation.

Do not silently map detections back to the true source site when computing the field observation used for occupancy inference.

---

# 8. Disturbance model correction

## 8.1 Process separation

Behavioral disturbance modifies latent call production.

Acoustic masking modifies the receiver noise floor.

Keep them independently toggleable.

## 8.2 Recommended state model

Use a disturbance state:

\[
\frac{dD_{s,p}}{dt}
=
u_{s,p}(t)
-
\frac{D_{s,p}(t)}{\tau_{s,p}},
\]

where the exposure input depends on:

- platform type;
- platform mode;
- horizontal distance;
- vertical separation;
- approach speed;
- configured guild sensitivity.

Modify call rate through a bounded relation such as:

\[
\lambda_{s,p}(t)
=
\lambda_s^0(t)e^{-D_{s,p}(t)}.
\]

Piecewise analytic updates are preferable to introducing a heavy ODE dependency.

## 8.3 Minimum acceptable alternative

If the state model is deferred:

- disturbance builds during approach;
- remains active while the platform is moving or operating nearby;
- begins recovery only after it becomes quiet or leaves;
- settling provides recovery only after active disturbance input stops.

Do not represent approach by moving a decaying impulse earlier.

## 8.4 Required limiting tests

With other parameters fixed:

- increasing approach radius must not reduce suppression at recording start;
- decreasing approach speed must not reduce cumulative approach exposure;
- increasing quiet settling time must improve recovery;
- increasing recovery time must slow recovery;
- zero amplitude must be identity;
- disabling behavioral suppression must leave calls unchanged;
- disabling masking must remove only platform noise;
- probabilities must remain in `[0,1]`;
- thinning must never add calls.

## 8.5 Analytic consistency

The same disturbance profile must drive:

```text
call thinning or call-rate modification
effective_recording_time_s
recovery curves
minimum settling time
ignored-disturbance bias
reported diagnostics
```

Add a controlled Monte Carlo test showing retained-call fraction converges to the analytic expectation.

## 8.6 Compatibility

Keep the current implementation only under an explicit legacy setting, for example:

```yaml
disturbance:
  model: legacy_impulse
```

Use an explicit corrected model such as:

```yaml
disturbance:
  model: trajectory_state
```

---

# 9. Realized budget model

## 9.1 Separate cost and labour

Represent total cost as:

\[
C_p
=
C_{\mathrm{capital},p}
+
C_{\mathrm{operation},p}
+
C_{\mathrm{labour},p}
+
C_{\mathrm{transport},p}
+
C_{\mathrm{maintenance},p}
+
C_{\mathrm{attrition},p}.
\]

Represent human labour separately:

\[
H_p
=
H_{\mathrm{setup},p}
+
H_{\mathrm{deployment},p}
+
H_{\mathrm{supervision},p}
+
H_{\mathrm{service},p}
+
H_{\mathrm{recovery},p}
+
H_{\mathrm{retrieval},p}.
\]

Do not treat one reusable robot and one waypoint as the same type of economic unit.

## 9.2 Static resources

Include:

- preparation;
- deployment;
- retrieval;
- servicing;
- attrition replacement;
- access travel.

Prefer a configurable human-access graph distinct from the UGV traversability graph.

If spatial human access is deferred, retain the scalar approximation only as a clearly named legacy or simplified model.

## 9.3 UAV resources

Scale labour and cost with realized:

- sorties;
- active flight time;
- setup;
- launch;
- recovery;
- battery swap or charging service;
- supervision fraction;
- data handling;
- transport allocation.

## 9.4 UGV resources

Scale labour and cost with realized:

- missions or tours;
- deployment;
- active operation;
- recovery;
- battery service;
- supervision fraction;
- data handling;
- optional intervention or recovery events.

## 9.5 Hard constraints

For corrected budget comparisons enforce:

\[
C_p\leq C_{\max},
\qquad
H_p\leq H_{\max},
\qquad
T_p\leq T_{\max}.
\]

If no unit is feasible, return an explicit infeasible-platform outcome. Do not force one unit. Do not round upward beyond a hard cap.

## 9.6 Planning loop

Use monotone or binary search:

1. build the native platform configuration;
2. build candidate support;
3. plan the network or mission;
4. compute realized resources;
5. reduce effort if the cap is exceeded;
6. repeat;
7. store requested and realized effort.

## 9.7 Explicit budget names

Use unambiguous names:

```text
equal_calendar_time
equal_total_cost
equal_human_labor
equal_recorded_audio
equal_sensor_hours
legacy_cost_proxy
legacy_static_labor_proxy
```

## 9.8 Sensitivity

Make high-leverage assumptions configurable:

```text
hardware cost
capital amortization
operator cost
supervision fraction
setup time
launch/recovery time
battery service time
walking speed
access difficulty
static attrition
transport cost
```

---

# 10. Sortie and calendar corrections

## 10.1 Terminal turnaround

Do not charge a turnaround after the last sortie unless another sortie follows.

Within one pass:

\[
T_{\mathrm{pass}}
=
\sum_q T_{\mathrm{active},q}
+
(N_q-1)T_{\mathrm{turnaround}}.
\]

## 10.2 Final mission and survey boundary

Do not silently allow recording after:

\[
T_{\mathrm{survey}}.
\]

Choose and document one behavior:

- truncate to a partial final mission;
- reject the final mission as infeasible;
- run an explicitly reported partial mission.

Enforce:

```text
max(recording_end_s) <= simulation.duration_s
realized_sorties <= max_sorties
realized_recording_time_s <= realized_active_time_s
```

---

# 11. Routing and provenance

Implement a common routing-policy interface capable of using:

- Euclidean costs for UAVs;
- graph shortest-path costs for UGVs.

Required matched policies:

```text
nearest_feasible
coverage_balanced
habitat_stratified
fixed
```

Optional:

```text
random
disturbance_aware
uncertainty_adaptive
```

Make `cfg_ugv.route_policy` operational.

Record actual policy values in:

- scenario tables;
- failure rows;
- replication metrics;
- aggregate outputs;
- reports.

Run a compact routing sensitivity study after the core corrections.

---

# 12. Localization treatment

## 12.1 Required immediate change

Rename:

```text
localization_error_m
```

to:

```text
localization_capability_proxy_m
```

Rename the implementation function accordingly.

A deprecated alias may be retained temporarily if needed for compatibility.

## 12.2 Reporting

Exclude the proxy from:

- headline best-platform counts;
- primary phase diagrams;
- claims of measured localization accuracy.

It may remain as an explicitly described payload-capability proxy.

## 12.3 Optional later physical model

Only after shared truth and multi-receiver detection are stable, optionally implement:

- microphone geometry;
- array aperture;
- synchronized receiver timing;
- SNR-dependent TDOA uncertainty;
- bearing uncertainty;
- triangulation covariance.

Do not make this a prerequisite for the core corrective rerun.

---

# 13. Metrics and analysis

## 13.1 Vertical-stratum metrics

Add:

```text
ground_richness_recall
understory_richness_recall
mid_canopy_richness_recall
high_canopy_richness_recall
ground_detection_count
understory_detection_count
mid_canopy_detection_count
high_canopy_detection_count
ground_false_absence_rate
understory_false_absence_rate
mid_canopy_false_absence_rate
high_canopy_false_absence_rate
occupancy_rmse_by_stratum
```

Keep bounded composition fractions only as secondary summaries.

## 13.2 Paired uncertainty

Shared truth allows paired differences:

\[
\Delta_{p_1,p_2}^{(r)}
=
M_{p_1}^{(r)}
-
M_{p_2}^{(r)}.
\]

Report:

- mean paired difference;
- bootstrap confidence interval;
- probability best;
- probability of practical equivalence;
- probability that the difference exceeds a configured meaningful threshold.

## 13.3 Interaction analysis

Add direct two-way interaction summaries for the factor pairs in Section 4.11.

For continuous Sobol analysis report:

- first-order indices;
- total-order indices;
- uncertainty where supported.

## 13.4 Composite ranking remains optional

The current per-metric approach is acceptable.

Do not introduce a single weighted utility without:

- explicit weights;
- sensitivity to weights;
- justification of metric scaling;
- separation from Pareto results.

---

# 14. Alternative propagation structure

## 14.1 Existing model

Retain the current model as an explicit named implementation, for example:

```text
midpoint_canopy_attenuation
```

## 14.2 Required second model

Implement path-integrated vegetation attenuation:

\[
A_{\mathrm{veg}}
=
\int_{\Gamma}
\kappa(f,\rho_v(\mathbf q),z)\,d\ell.
\]

A raster approximation may sample the source-to-receiver path at configurable spacing.

## 14.3 Verification

Test that:

- zero vegetation gives zero vegetation loss;
- increasing path vegetation does not reduce loss;
- longer vegetated paths do not reduce loss;
- the result converges as sampling resolution is refined;
- midpoint and path-integrated models agree in a homogeneous landscape within tolerance.

## 14.4 Structural robustness

Compare platform-ranking stability across:

- midpoint model;
- path-integrated model;
- at least two plausible coefficient regimes.

---

# 15. Work packages

These are sequential work packages for the primary agent. They may be optionally delegated, but delegation is not required.

## WP0 — baseline audit

- inspect Git status and current commit;
- run tests, Ruff, and mypy;
- identify canonical legacy outputs;
- verify whether the report builder and generated report remain uncommitted;
- record hashes and runtime baselines.

## WP1 — shared truth and seed namespaces

- implement common ecological support;
- implement `LatentTruth`;
- create comparison-group pairing;
- add stable RNG namespaces;
- fix the UGV traversability RNG stream.

## WP2 — multi-receiver observation

- implement active receiver intervals;
- implement reference receiver matching;
- implement optimized receiver matching;
- add source/receiver identifiers;
- preserve receiver-centred and source-centred metrics.

## WP3 — disturbance v2

- implement corrected approach/presence/recovery behavior;
- update analytic diagnostics;
- preserve legacy mode;
- add limiting and Monte Carlo consistency tests.

## WP4 — realized budgets and sortie boundary

- implement sortie-aware cost and labour;
- enforce hard caps;
- handle infeasible platforms;
- correct terminal turnaround;
- enforce survey-window boundaries.

## WP5 — routing and provenance

- implement common policies;
- make UGV routing policy functional;
- record actual policies;
- add a compact routing sensitivity manifest.

## WP6 — localization and metrics

- rename and demote the localization proxy;
- add vertical-stratum metrics;
- add paired uncertainty and practical-equivalence outputs;
- add direct interaction analyses.

## WP7 — alternative propagation

- implement path-integrated propagation;
- verify limiting behavior;
- profile performance;
- add structural robustness pilot.

## WP8 — corrected pilots

- create corrected manifests;
- run only the reduced validation program;
- compare legacy and corrected outcomes;
- stop for human review.

## WP9 — full corrected program

Only after explicit review:

- run corrected T1--T6;
- build corrected analysis and report;
- preserve legacy outputs.

## WP10 — documentation cleanup

Update existing docs and add the new technical documents after behavior is stable.

---

# 16. Phase gates

## Gate 0 — baseline preserved

Pass when:

- current tests, Ruff, and mypy pass;
- legacy outputs are identified and untouched;
- baseline hashes and runtimes are recorded.

## Gate 1 — truth pairing

Pass when all platforms in one comparison group and replication share identical:

- environment;
- occupancy;
- source coordinates;
- undisturbed calls;
- `truth_id`.

Platform-specific observation and disturbance streams must remain independent.

## Gate 2 — multi-receiver detection

Pass when:

- one call can be detected by two simultaneous receivers;
- inactive receivers never detect;
- mobile receivers detect only during active intervals;
- optimized and reference matching agree.

## Gate 3 — disturbance consistency

Pass when:

- approach cannot weaken suppression by construction;
- quiet settling improves recovery;
- analytic retained-call expectation agrees with Monte Carlo simulation;
- legacy mode remains reproducible.

## Gate 4 — realized resources

Pass when:

- every corrected cost cell respects the cost cap;
- every corrected labour cell respects the labour cap;
- no recording extends beyond the survey window;
- mission logs reconcile with output resource totals;
- infeasibility is explicit.

## Gate 5 — analysis integrity

Pass when:

- actual route policy is recorded;
- UGV routing policy is functional;
- localization proxy is excluded from headline rankings;
- vertical claims have absolute guild support;
- paired uncertainty and interactions are available.

## Gate 6 — structural propagation

Pass when the second propagation model passes verification and a small ranking-stability pilot completes.

## Gate 7 — reduced scientific review

Pass only after the human owner reviews the corrected pilot comparison.

## Gate 8 — full rerun

Run the full corrected program only after Gate 7 approval.

---

# 17. Reduced corrected validation program

## Stage A — smoke

Use:

```text
1--2 replications
tiny landscape
all three platforms
shared truth
no disturbance
equal sensors
deterministic propagation
reference receiver matching
```

## Stage B — module matrix

Use 10 replications and vary:

```text
area: small, large
traversability: high, low
temporal: common, rare
sensor: equal, payload
disturbance: off, corrected
budget: equal_calendar_time, equal_human_labor
```

## Stage C — targeted scientific validation

### T1 subset

```text
platform: static, uav, ugv
area: small, large
community: balanced, cryptic
temporal: common, rare
traversability: high, low
budget: equal_calendar_time, equal_total_cost, equal_human_labor
sensor: equal
replications: 30 initially
```

### T2 crossover subset

Fixed:

```text
large area
low traversability
static attrition enabled
```

Vary:

```text
duration: 1, 7, 30 days
budget: equal_total_cost, equal_human_labor
platform: static, uav, ugv
replications: 50
```

### T5 terrain subset

```text
platform: static, uav, ugv, ugv_array
traversability: high, medium, low
budget: equal_total_cost, equal_human_labor
community: cryptic, rare
```

### T6 payload subset

```text
platform: static, uav, ugv, ugv_array
sensor: equal, payload
community: balanced, cryptic
temporal: common, rare
```

### Propagation subset

Run a compact subset with 30 replications under both propagation structures.

## Corrected comparison output

Produce:

```text
legacy winner
corrected winner
paired effect
confidence interval
probability best
practical-equivalence status
reason for change
```

Do not start the full 100-replication corrected program before this output is reviewed.

---

# 18. Required tests

## Shared truth

- identical `truth_id` within a comparison group and replication;
- identical baseline environment, occupancy, sources, and calls;
- platform disturbance cannot mutate the shared baseline;
- route changes do not regenerate truth.

## Receiver matching

- one call can be detected by multiple receivers;
- inactive receivers never detect;
- mobile receivers detect only in active windows;
- optimized and reference implementations agree;
- source and receiver identifiers remain distinct.

## Budgets

- realized cost never exceeds the cap beyond tolerance;
- realized labour never exceeds the cap;
- additional sorties increase mobile resource use;
- additional stations increase static resource use;
- infeasible cases return explicit status;
- hard-cap calculations never round upward past the cap.

## Disturbance

- larger approach radius cannot reduce start-of-recording suppression;
- slower approach cannot reduce accumulated exposure;
- longer quiet settling improves recovery;
- stronger disturbance reduces retained calls;
- zero disturbance is identity;
- masking and behavioral suppression are independent;
- analytic and Monte Carlo retained fractions agree.

## Sorties

- final recording end is inside the survey duration;
- terminal turnaround is not charged unnecessarily;
- partial final mission behavior is explicit;
- `max_sorties` is respected;
- operational totals equal realized mission sums.

## RNG

- new namespaces do not perturb existing namespaces;
- traversability uses a distinct namespace;
- sequential and parallel execution agree;
- platforms share truth but not sensor draws.

## Routing

- configured UGV policy changes route ordering where expected;
- route policy is reported correctly;
- fixed policies are deterministic.

## Localization

- proxy is explicitly named;
- proxy is excluded from headline ranking code;
- deprecated alias warns if retained.

## Metrics

- vertical-stratum counts sum to total detections;
- recalls remain bounded;
- paired bootstrap matches replication IDs;
- practical-equivalence thresholds behave correctly;
- interaction analysis recovers known synthetic effects.

## Propagation

- monotonicity;
- homogeneous-model agreement;
- resolution convergence;
- non-negative attenuation.

---

# 19. Output schema additions

Version the corrected schema and add as relevant:

```text
science_model_version
comparison_group_id
truth_id
source_id
source_site_id
receiver_id
receiver_target_site_id
receiver_x_m
receiver_y_m
receiver_z_m
route_policy
budget_model
requested_effort
realized_effort
realized_cost
realized_labor_h
n_sorties
n_passes
disturbance_model
propagation_model
localization_metric_type
platform
factor_platform
```

Do not silently change the meaning of legacy columns.

---

# 20. Documentation updates

After behavior is stable, update stale statements and add:

```text
docs/shared_truth.md
docs/receiver_matching.md
docs/budget_model_v2.md
docs/disturbance_model_v2.md
docs/corrected_experiment_program.md
docs/migration_from_legacy.md
```

Correct statements about:

- mobile occasion count;
- animal movement;
- budget enforcement;
- repeated coverage passes;
- approach disturbance;
- localization;
- UGV routing;
- manifest versus engine platform identity;
- prune/resume limitations.

Do not write article sections.

---

# 21. Progress reporting

After every work package, report:

```text
work package
tasks completed
files changed
tests added
tests run
test results
scientific behavior changed
legacy compatibility status
unresolved issues
next gate
```

At completion provide:

1. implementation summary;
2. list of scientific changes;
3. output-schema changes;
4. legacy-versus-corrected result differences;
5. unresolved limitations;
6. exact corrected-pilot reproduction commands;
7. exact full-program reproduction commands;
8. confirmation that no AI authorship or coauthorship claim was added;
9. confirmation that no unauthorized commit was created.

---

# 22. Stop and ask before

- deleting or overwriting legacy outputs;
- changing canonical metric meaning without schema/versioning;
- removing backward compatibility;
- adding a large dependency;
- selecting new cost or labour constants without evidence or explicit exploratory labeling;
- running the full corrected T1--T6 program before pilot review;
- committing, tagging, or releasing;
- modifying authorship, citation, contributor, or licensing metadata.

---

# 23. Definition of done

The corrective pass is complete when:

1. platforms observe the same latent truth in paired replications;
2. calls are evaluated against every eligible active receiver;
3. disturbance has a physically consistent approach, presence, and recovery direction;
4. analytic disturbance diagnostics match the simulated process;
5. corrected equal-cost and equal-labour comparisons enforce realized caps for all platforms;
6. repeated sorties and passes are reflected in resources and operational metrics;
7. UGV traversability uses an independent RNG namespace;
8. route policy is operational and correctly reported;
9. localization is explicitly a proxy and excluded from headline rankings;
10. vertical conclusions use absolute guild-specific outcomes;
11. paired uncertainty and direct interactions are reported;
12. a genuinely different propagation formulation is available;
13. legacy outputs remain untouched and reproducible;
14. reduced corrected results are reviewed before the full rerun;
15. corrected outputs are reproducible from manifests and seeds;
16. tests, Ruff, and mypy pass;
17. documentation matches executable behavior;
18. no AI authorship or coauthorship claim exists;
19. no unauthorized Git commit was made.

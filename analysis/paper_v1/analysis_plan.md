# Analysis plan — `paper_v1`

The final manuscript-facing experimental programme. Written **before execution**; the
hypotheses in §5 and §7 are pre-registered here so that a result contradicting them is
reported as a contradiction rather than re-narrated.

This document is the Stage-0 deliverable and its approval is gate **G0**. No batch runs
before it is approved.

---

## 1. Why this programme exists

`core_v3` is not publication-ready:

| Problem | Consequence |
|---|---|
| Analysis D lost 90 of 324 cells to a stratified-route-policy defect | The route-policy axis cannot be analysed at all |
| Analysis C's microphone sweep is unverified — `realized_sensor_array_size` is null for all 160 cells | C's headline claim (the UGV-array advantage is microphone count, not mobility) rests on an unconfirmed manipulation |
| Analyses ran across three commits (`c4acef5`, `0b08fe7`, working tree) | No single verified codebase underlies the paper |
| Attrition crossover, feasibility integration and equivalence sensitivity are absent | Reviewer-requested analyses missing, or present only for the older `platform_sensitivity_v1` |

`paper_v1` re-executes everything under one codebase in a new namespace, completes D, and
adds the missing analyses. Nothing under `results/core_v3/`, `analysis/core_v3/`,
`figures/core_v3/` or `platform_sensitivity_v1` is written to.

---

## 2. Metric definitions — a correction that must reach the manuscript

`support_richness_recall` and `richness_recall` are **different metrics**, not two names for
one. They share a numerator and differ in denominator:

| Metric | Denominator | Range | Status |
|---|---|---|---|
| `support_richness_recall` | species present anywhere in the **shared support grid** (`simulation/history.py:330`) | [0, 1], comparable across platforms | **headline** |
| `richness_recall` | species in **that platform's own sampled cells** (`inference/richness.py:38`) | unbounded — exceeds 1.0 in 25.8% of core_v3 rows | **diagnostic only**, barred from platform-selection claims (`figures/data.py:79`) |

"Support" refers to the ecological support grid (`records.py:307`) — the platform-independent
tessellation over which latent truth is drawn. It does **not** mean "support-weighted". The
label "richness recall (support-weighted)" in `analysis/core_v3/results_summary.md` is wrong
and is not carried forward.

### Reported metrics

| Metric | Direction | Manuscript label |
|---|---|---|
| `support_richness_recall` | higher better | Species richness recall |
| `source_recall` | higher better | Source recall |
| `rare_species_detection_probability` | higher better | Rare-species detection probability |
| `false_absence_rate` | **lower** better | False-absence rate |

### Ceiling saturation — why `source_recall` is co-primary

Measured over the 9,576 completed replication rows of `core_b_comparison`:

| Metric | at 1.0 | at 0.0 | mean |
|---|---|---|---|
| `support_richness_recall` | **42.1%** | 0.0% | 0.797 |
| `rare_species_detection_probability` | **49.7%** | 4.1% | 0.772 |
| `source_recall` | 7.8% | 0.0% | 0.517 |
| `false_absence_rate` | 0.0% | 24.2% | 0.285 |

At the ceiling, paired differences are **censored toward zero**, so a ±0.02 equivalence rule
classifies saturated cells as "practically equivalent" for a reason that has nothing to do
with the platforms being equivalent. Decision taken:

- `support_richness_recall` remains **Figure 2** for continuity with `core_v3`;
- `source_recall` is promoted to **co-primary**, not supplementary;
- the at-ceiling share is reported on **every** panel and in Table S3;
- equivalence classification is additionally reported **stratified by saturation**.

---

## 3. Defects fixed before any batch runs

1. **Stratified route policy** (blocks D). `adapters/ugv.py:113` builds the policy once against
   the full layout; the sortie loop then passes a reachable *sublayout* through
   `platforms/ugv.py::_policy_order`. Any smaller subset raises
   `ValueError: strata must have shape (len(x_m),)`. Fix: strata become a **function of the
   coordinates `order()` receives**, so alignment is structural.
2. **`resolved_policy` ignores `platforms.<p>.overrides`** (`platforms/base.py:30`). Verified:
   `core_v3` D reports `policy == "coverage"` for all 3,240 `random` and 540 `stratified`
   rows. No published number changes — nothing groups on that column — but QC check 11 is
   meaningless until it is fixed. Recorded as an erratum.
3. **No `realized_veg_attenuation_db_per_m` column** — QC check 9 cannot run without it.

---

## 4. Designs, factor levels and cell counts

All batches: **30 replications per cell** (50 for the feasibility stress arm). Platform arms
are `static`, `uav`, `ugv`, `ugv_array`, always taken from the **manifest** `factor_platform`,
never the engine `platform` column (which reports `ugv` for both UGV arms).

Analyses B, C and D reuse `master_seed = 20260902`, the same base config and the same
factor/level *names* as `core_v3` — only `name` and `output_dir` change. That is precisely
what makes the reproduction gates in §8 possible.

### Analysis B — expanded core comparison · `paper_b_comparison`

| Factor | Levels | n |
|---|---|---|
| platform | static, uav, ugv, ugv_array | 4 |
| context | anchor, rare_calls, cryptic_hard, cryptic_rare_hard, large_area, low_access, anchor_cost, hard_cost, hard_labor | 9 |
| attenuation | none (0), moderate (0.02), dense (0.05 dB/m) | 3 |
| duration | d1, d7, d30 | 3 |
| disturbance | none | 1 |

**324 cells × 30 reps = 9,720 replications.** 81 scenarios × 4 arms. Six pairwise contrasts
per scenario: Static–UAV, Static–UGV, Static–UGV array, UAV–UGV, UAV–UGV array, UGV–UGV array.

`route_policy: coverage` throughout, so the Stage-1 strata fix is provably inert — which is
what makes B a valid bit-identity gate.

### Analysis C — static microphone ladder · `paper_c_{static_mics, reference, mobile_reference}`

| Manifest | Factors | Cells |
|---|---|---|
| `paper_c_static_mics` | static × {n1, n2_phys, n4_phys, n2_opti, n4_opti} × {nominal, matched} × 4 contexts × {none, moderate} × {d1, d7} | **160** |
| `paper_c_reference` | {ugv_array_phys, ugv_array_opti} × 4 contexts × 2 attenuations × 2 durations | **32** |
| `paper_c_mobile_reference` | {uav, ugv} × 4 contexts × 2 attenuations × 2 durations | **32** |

**224 cells × 30 reps = 6,720 replications.** Contexts: anchor, rare_calls, cryptic_hard,
cryptic_rare_hard. Microphone counts 1/2/4 in physical (`_phys`) and optimistic (`_opti`)
array-gain variants; per-microphone self-noise 20 dB (`nominal`) and 14 dB (`matched`).

### Analysis D — UGV opportunity · `paper_d_{ugv_opportunity, reference}`

| Factor | Levels | n |
|---|---|---|
| ugv_waypoints | wx1 (9), wx2 (18), wx4 (36) before area scaling | 3 |
| ugv_mast | mast2, mast5, mast10 (m) | 3 |
| ugv_policy | coverage, random, stratified | 3 |
| community_vertical | ground_dominated, balanced, canopy_dominated | 3 |
| backdrop | open_large (2000 m), open_small (400 m) | 2 |
| duration | d7, d30 | 2 |

**324 cells × 30 reps = 9,720 replications**, plus `paper_d_reference` at **24 cells**
({static, uav} × 3 communities × 2 backdrops × 2 durations). Run **fresh** — no cells
inherited from `core_v3` — so the whole analysis carries one software state.

### Attrition threshold · `paper_a_{reference, attrition, refine}_{d1, d7, d30}`

| Factor | Levels | n |
|---|---|---|
| attrition (daily station-loss probability) | 0, 0.01, 0.025, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50 | 9 |
| context | anchor_cost, **anchor_labor**, hard_cost, hard_labor | 4 |
| duration | d1, d7, d30 | 3 |

A clean 2 landscapes × 2 budget constraints:

| Context | Landscape | Budget |
|---|---|---|
| `anchor_cost` | small / high traversability / balanced / common | equal total cost |
| `anchor_labor` *(new)* | small / high traversability / balanced / common | equal human labour |
| `hard_cost` | large / low traversability / cryptic / rare | equal total cost |
| `hard_labor` | large / low traversability / cryptic / rare | equal human labour |

`anchor_labor` is the only new context; the other three already exist in
`scripts/sensitivity/design.py`.

**Screening: 108 static cells + 36 reference cells (uav, ugv, ugv_array) = 144 cells × 30 reps.**
Attrition sits outside the truth digest, so `attach_reference(..., sweep_factors=["factor_attrition"])`
pairs the same truths across every attrition level. Master seed `20260903`.

**Adaptive refinement** (`scripts/paper/refine.py`, new): read `crossover_bracket_width` from
the screening table, emit bisection midpoints, re-run, repeat — up to 3 rounds. Bisection
halves each bracket per round (0.10 → 0.05 → 0.025), so 2 rounds suffice from the screening
grid. Two outcomes must be **distinguishable verdicts**, never both reported as PASS:

- *"every crossover bracketed to ≤ 0.025"*, and
- *"no crossover exists in [0, 0.5]"*.

### Feasibility stress · `paper_e_feasibility_stress`

The six `CTX_STRESS` contexts × 4 platform arms × 2 durations = **48 cells × 50 reps**.
Without this arm, feasibility variation comes only from B's low-traversability contexts
(144 infeasible rows / 9,720), so "every scenario where feasibility flips the preferred
platform" would answer "almost none" by design rather than by nature. Master seed `20260903`.

### Seed stability · `paper_f_seed_stability`

Analysis B's design re-run at a **third master seed**. The bootstrap quantifies Monte Carlo
error *within* a seed; it cannot address seed-to-seed stability of the platform ordering.
Kept as a separate batch so the primary-seed bit-identity gate still holds. **324 cells × 30 reps.**

### Totals

| Programme | Cells | Replications |
|---|---|---|
| B | 324 | 9,720 |
| C | 224 | 6,720 |
| D | 348 | 10,440 |
| Attrition (screening) | 144 | 4,320 |
| Attrition (refinement, ≤3 rounds) | ~100–250 | ~3,000–7,500 |
| Feasibility stress | 48 | 2,400 |
| Seed stability | 324 | 9,720 |
| **Total** | **~1,510–1,660** | **~46,300–50,800** |

---

## 5. Pre-registered hypotheses — Analysis D

Stated before the complete run. The partial `core_v3` data already suggests answers; the
complete design tests them.

**H-D1 · Spatial-versus-temporal reallocation.** Increasing the waypoint multiplier does not
increase total sampling opportunity; it re-allocates a fixed budget from temporal revisits to
spatial coverage. Partial evidence: on `open_large`, `sites × passes` ≈ 544 / 563 / 540 across
wx1 / wx2 / wx4 while visited sites go 45 → 90 → 180 and passes 12.09 → 6.26 → 3.00.
*Test:* paired wx4 − wx1 contrast within each (community, backdrop, duration, mast, policy);
`sites_x_passes` invariant **and** the ecological metric invariant would mean sampling effort
is fungible between space and time.

**H-D2 · Small-landscape saturation.** On a 400 m landscape the waypoint lever ceases to
create new sampling locations once the site set is exhausted. Partial evidence: `open_small`
wx2 and wx4 both realize 15.87 visited waypoints and 38.32 passes — numerically identical.
*Test:* the wx2 − wx4 paired difference is indistinguishable from zero at every equivalence
threshold, and `waypoints_planned` exceeds `waypoints_visited`.

**H-D3 · Stratified routing should route *worse*.** Round-robin interleaving across habitat
classes maximises inter-waypoint distance by construction, so on an energy-limited UGV expect
**more sorties and fewer passes** than `coverage`. Registered so that a poor stratified result
is not misread as the Stage-1 defect persisting. Note also that post-fix, strata are
recomputed per sortie over the remaining reachable candidates, so stratification is
sequential-greedy rather than globally balanced — that is the honest description of the
implemented policy.

Route-policy and mast-height analyses run **only on balanced complete cells**, enforced by a
code gate requiring all three policies (or all three masts) present at `n_pairs == 30`, not by
a note in prose.

---

## 6. Reported quantities

**Every pairwise contrast** reports: `mean_a`, `mean_b`, paired `mean_difference`, 95%
percentile-bootstrap interval (`ci_low`, `ci_high`), `probability_a_better`,
`practically_equivalent`, `preferred_platform`, `n_pairs`, and `p_feasible_a` / `p_feasible_b`.

**Bootstrap.** 2,000 resamples of the per-`truth_id` difference vector — a draw takes or leaves
a whole matched block, never an independent platform row. Seeded per cell (`seed + cell_index`);
`bootstrap_seed` and `n_boot` are written into every output row.

**Paired design.** Platforms observe the same latent truth within each matched
scenario-replication block; parameter sweeps reuse the same truths across levels via
`attach_reference`, which joins on `truth_id` **plus** every shared `factor_*` column —
`truth_id` alone silently duplicates, because the truth digest excludes factors such as
vegetation attenuation.

**Feasibility, three separated layers.** (1) primary — `P(feasible)` and `E[metric | feasible]`;
(2) a labelled **decision convention** — `effective_metric = I(feasible) · metric`, and
`effective_false_absence = 1 − I(feasible) · (1 − FAR)`, so an infeasible mission scores 0
recall and 1 false-absence; (3) `feasibility_flips.csv`, every cell where conditional and
adjusted rankings disagree; plus a Pareto front on (`P(feasible)`, conditional performance).

**Equivalence sensitivity.** Reclassify at 0, 0.005, 0.01, 0.02, 0.03, 0.05, reporting total
and proportion equivalent, preferred-platform counts, transitions into/out of equivalence,
scenarios stable across the whole grid, and 5/25/50/75/95 quantiles of `|mean_difference|`.
The band is an **effect-size tolerance**, not a test of statistical equivalence.

**Provenance per batch** (`analysis/paper_v1/run_manifest.csv`): git commit, master seed,
manifest, replications, wall-clock, completed cells, failed cells, infeasible cells,
infeasibility reasons, execution timestamp.

---

## 7. Data-model hazards this plan designs around

- **`aggregated_metrics.parquet` pools infeasible replications into its means**, and infeasible
  rows carry `false_absence_rate = 0.0` — a *perfect* score on a lower-is-better metric. All
  analysis therefore reads `replication_metrics.parquet` filtered to `status == "completed"`.
- **Computational failure ≠ operational infeasibility.** Failures live in `failures.parquet`
  with `error`/`traceback`; infeasibility lives in `replication_metrics.parquet` as
  `status="infeasible"` with an `infeasible_reason`. `n_attempted = n_total − n_failed`: a
  software defect leaves the feasibility denominator, a platform limitation stays in it. They
  are never pooled.
- **Per-stratum redundancy.** `{stratum}_false_absence_rate ≡ 1 − {stratum}_richness_recall`
  exactly. Per-stratum **recall only** is reported, and an assertion pins the identity.

---

## 8. Execution stages and gates

Each gate is a hard stop; results are reported before the next stage begins.

| # | Work | Gate | Compute |
|---|---|---|---|
| 0 | This document | **G0** approval | — |
| 1 | Strata fix, tests first | **G1a** new tests fail with the documented `ValueError` before the fix · **G1b** full suite green · **G1c** ruff + mypy clean · **G1d** the 18 already-passing `open_large × wx1 × stratified` cells reproduce **bit-identically** | ~10 min |
| 2 | `resolved_policy` overrides; `realized_veg_attenuation_db_per_m` | **G2** unit tests pin both; sensitivity baseline still bit-identical | ~10 min |
| 3 | Shared-infra refactor | **G3** existing analysis CSVs byte-identical except the intended `n_blocks` fix | ~5 min |
| 4 | `paper/design.py`, generator, validator | **G4** validator 100%; printed cell counts match §4 exactly | ~2 min |
| 5 | **Analysis B** | **G5** bit-identical to `core_v3` B on all metric columns. **Failure halts the programme** — it would mean RNG consumption moved | 3.4 h |
| 6 | **Analysis C** | **G6a** metrics bit-identical to `core_v3` C · **G6b** QC 6 and 7 PASS. If either fails, C's claim is void and interpretation stops | ~1.0 h |
| 7 | **Analysis D**, fresh | **G7** 324/324 completed, `failures.parquet` empty, QC 11 passes for all three policies, QC 12 monotonic | 28–34 h |
| 8 | Attrition screening → refinement loop | **G8** widest bracket ≤ 0.025 **or** an explicit "no crossover" verdict, as distinguishable outcomes | 3.5–5 h |
| 9 | Feasibility stress + seed stability | **G9** stress arm shows non-saturated infeasibility | 1.9 h + 3.4 h |
| 10 | Analysis tables + `quality_control.md` | **G10** all 16 checks reported; any FAIL blocks figures | ~15 min |
| 11 | Figures + Tables S1–S10 | **G11** `assert_headline` clean; internal-name guard clean; regenerability hashes match | ~20 min |
| 12 | Results and manuscript documents | **G12** every numeric claim traced to a named table row | ~10 min |

**Total simulation ≈ 45–52 h**, 2–3 calendar days at `-j 18` on 20 cores. Add 15–20%
contingency: the attrition contexts sit on large / low-traversability landscapes, more
expensive than the `equal_calendar_time` runs these estimates are calibrated from.

---

## 9. Quality control — the 16 checks

Rendered to `analysis/paper_v1/quality_control.md`, generated and never hand-written. A FAIL
affecting a headline conclusion blocks that conclusion, not just the check.

| # | Check | Implementation |
|---|---|---|
| 1 | Paired truth integrity — one `truth_id` per comparison group | `check_paired_truth_within_groups` |
| 2 | Scenario-cell counts match the design | `check_no_accidental_pooling` |
| 3 | No duplicate platform rows | `check_no_duplicate_platform_rows` |
| 4 | Platform identity is manifest identity | `check_platform_column_is_the_manifest_identity` |
| 5 | UGV array not merged into UGV | **new** `check_ugv_array_distinct_from_ugv` |
| 6 | `factor_static_array` → `realized_sensor_array_size` | `check_swept_parameter_reached_model` |
| 7 | mic quality → `realized_sensor_self_noise_db` | same |
| 8 | `factor_ugv_mast` → `realized_mast_height_m` | same |
| 9 | attenuation → `realized_veg_attenuation_db_per_m` | same, **new column** |
| 10 | attrition → `realized_attrition_rate_per_day`, **and** stations actually lost | same + **new** monotonic check |
| 11 | route policy → realized policy | **src fix** + **new** `check_swept_categorical_reached_model` |
| 12 | waypoints → realized planned count | **new** monotonic check (area scaling makes equality unpredictable; monotone-and-distinct is the honest assertion) |
| 13 | No accidental pooling across context, duration, attenuation, budget, community, traversability | `check_no_accidental_pooling` + **new** `check_every_varied_factor_is_a_cell_column` |
| 14 | Figures regenerable from committed tables | **new** `check_paper_v1_figures_reproducible.py` — re-run every builder at the same seed, SHA-256 the emitted CSVs |
| 15 | Every plotted mean has an explicit denominator | **new** `check_denominators_present` |
| 16 | Failures and infeasibility distinct | **new** `check_failures_are_not_infeasibility` |

---

## 10. Outputs

```
results/paper_v1/<manifest>/                      full output contract per batch
analysis/paper_v1/analysis_plan.md                this document
analysis/paper_v1/quality_control.md              16 checks
analysis/paper_v1/results_summary.md              factual results + 10 synthesis answers
analysis/paper_v1/manuscript_implications.md      per manuscript section
analysis/paper_v1/manuscript_insertions.tex       optional LaTeX blocks
analysis/paper_v1/run_manifest.csv                per-batch provenance
analysis/paper_v1/label_map.csv                   internal level -> manuscript label
analysis/paper_v1/data/*.csv                      machine-readable analysis tables
analysis/paper_v1/tables/tableS{01..10}.{csv,tex} manuscript / SI tables
figures/paper_v1/{fig02,fig03,fig04,figS01..S10}.{pdf,svg,png}
figures/paper_v1/data/*.csv                       exact plotted values
```

**Figures.** Figure 2 core preference map (`support_richness_recall`, with the at-ceiling share
annotated on every panel); Figure 3 microphone ladder; Figure 4 UGV space-time allocation;
S1–S10 covering feasibility two-part and flips, Pareto fronts, attrition crossovers, refinement
convergence, equivalence sensitivity, effect-size ECDF, the other three metrics' preference
maps, the metric-ceiling diagnostic, and mast height × vertical community. All in PDF, SVG and
PNG at ≥300 dpi (rendered at 600), each with its exact plotted values beside it in CSV.

**Naming.** Paper-facing outputs carry no internal identifiers (`t1`, `t2`, `t5`, `t6`, `prop`,
`legacy`, `corrected`, `tier`), enforced by a **token-level** guard so that legitimate strings
such as `proportion_equivalent` are not falsely flagged. Note `design.py`'s `prop_*` context
family violates the rule and is relabelled wherever it surfaces. Platform labels are `Static`,
`UAV`, `UGV`, `UGV array`. Relabelling happens at the emission boundary only — analysis tables
keep internal names so joins stay reliable.

---

## 11. Interpretation boundaries

1. **Ceiling censoring.** At the 1.0 ceiling a ±0.02 rule reports "equivalent" for reasons
   unrelated to platform performance. Hence the co-primary metric and per-panel saturation
   reporting.
2. **Analysis C is a capability claim, not a procurement one.** Microphones are free in this
   cost model, which prices stations and waypoints. The crossover must be labelled
   "at equal hardware" in Figure 3's caption and Table S5, not only in Methods.
3. **No multiplicity control.** The programme produces O(10⁴) contrasts with 95% intervals and
   reports **estimation, never null tests**. `manuscript_implications.md` states this rather
   than leaving a reader to assume family-wise error was controlled.
4. **The effective-metric convention interacts with saturation.** For a ceiling-saturated
   metric, `I(feasible) · M` collapses toward "did it run", so flips are driven by feasibility
   rather than performance. Two-part reporting stays primary; the flip count is a sensitivity.
5. **Rate constants remain uncalibrated** and landscapes are synthetic. Comparisons are
   internally consistent; absolute values are not field-validated.
6. **The `policy` column was wrong for every override-bearing run** before Stage 2. No
   published number changes because nothing groups on it, but it is recorded as an erratum.

---

## 12. Addendum — two arms added after the main programme

Added to close the analysis brief's supplementary figures S4 and S7, which the
original design did not cover: every manifest above holds disturbance at its
baseline, and none varies the propagation formulation.

### Disturbance mechanisms · `paper_g_disturbance`

| Factor | Levels | n |
|---|---|---|
| platform | static, uav, ugv, ugv_array | 4 |
| disturbance | `masking_only`, `behaviour_only`, `both_mechanisms` | 3 |
| context | the nine core contexts | 9 |
| duration | d1, d7 | 2 |

**216 cells × 30 reps = 6,480 replications.** Master seed `20260903`.

Three design constraints, each of which would have made a naive version wrong:

- `disturbance.enabled: false` is a **master switch that also silences platform
  self-noise**. In the corrected pilot that moved UAV detections ~8× while the
  suppressed-call fraction moved 0.035, so almost all of it was rotor noise
  being deleted rather than animals calling. The baseline is therefore
  masking-on at zero suppression amplitude, **not** disturbance-off.
- The behavioural arms use `trajectory_state`. The `legacy_impulse` kernel
  inverts the approach direction — a wider approach radius gives the caller
  more recovery and so *reduces* suppression — and pins the effective-recording
  fraction to 1.0 regardless of amplitude.
- The suppression amplitude (0.7, with radius 100 m, approach 200 m, recovery
  600 s) is lifted verbatim from the corrected programme and is **exploratory,
  not calibrated**. The ordering of the two mechanisms is far more robust than
  their sizes.

Static is retained as a **negative control**: an immobile platform has neither
self-noise nor an approach, so movement there would be a defect, not a finding.

### Propagation formulation · `paper_h_propagation`

| Factor | Levels | n |
|---|---|---|
| platform | static, uav, ugv, ugv_array | 4 |
| propagation | shared zero + {midpoint, path-integrated} × {0.005, 0.01, 0.02, 0.04, 0.08} | 11 |
| context | four area × traversability contexts at fixed community | 4 |
| duration | d1, d7 | 2 |

**352 cells × 30 reps = 10,560 replications.** Master seed `20260903`.

A **structural** swap, not a coefficient perturbation: both branches carry the
same `veg_attenuation_db_per_m` and differ only in whether the canopy is
evaluated at the source-receiver midpoint or integrated along the path. Zero
attenuation appears **once**, because the two formulations are identical there
by construction and running both would double a row that must count once.

### Pre-registered expectations

- **H-G1.** Masking dominates the UAV's deficit; behavioural suppression is the
  smaller channel. Static shows no effect on either.
- **H-H1.** Platform ordering is largely insensitive to the formulation swap,
  with any changes concentrated at high attenuation where the paths diverge most.

### Quality control added

- The disturbance sweep reached the model: the realized model matches per level,
  **and** `suppressed_call_fraction` is exactly zero in `masking_only` and
  non-zero in both behavioural arms. The configured flag alone is insufficient —
  it records the config, not whether any call was suppressed.
- The formulation swap reached the model: at every matched non-zero coefficient
  the two formulations give *different* detection counts. They coincide on
  homogeneous canopy, so agreement would mean the swap was inert.

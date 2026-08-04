# Generated manuscript figures

Source results: `results/corrected_v2`  
Generated: 2026-08-04 11:02 UTC  
Command: `python scripts/make_paper_figures.py --results results/corrected_v2 --output figures/generated`

Regenerate with the same command; figures are deterministic given the
results tree and `--seed 0` (bootstrap resampling only).

## Metric policy

Platform-selection figures use only `support_richness_recall`,
`rare_species_detection_probability`, `false_absence_rate`, `source_recall`
and the absolute per-stratum recalls / false-absence rates.

`occupancy_map_rmse`, `support_occupancy_rmse`, the subset-scoped
`richness_recall`, `vertical_guild_bias` and `localization_capability_proxy_m`
are diagnostics only and appear solely in labelled supplementary figures.
This is enforced in code (`scripts/figures/data.py::assert_headline`), not by
convention, and it is deliberately stricter than the `headline_metric` column
in `analysis/*_comparison.parquet`.

## Uncertainty

Intervals are 95% percentile bootstrap intervals resampling `truth_id`
*blocks*, not rows: every platform in a comparison group observed the same
latent truth per replication, and resampling blocks preserves that pairing.
Bootstrap draws: 2000; seed: 0.

## Grouping

All grouping uses `factor_platform` (the manifest identity), never the engine
`platform` column, which reports `ugv_array` as `ugv`.

Infeasible replications are excluded from metric means (they carry no metric
values) but are always retained in infeasibility denominators, and every
exclusion is reported below.

---

## fig02_platform_preference — Platform-preference regimes (corrected core comparison)

- source: `analysis/c_t1_comparison.parquet` (corrected paired outcomes, not unpaired tier means)
- metrics shown: support_richness_recall, rare_species_detection_probability, false_absence_rate, source_recall — all headline-permitted
- factors exposed: traversability, area, community, temporal, budget; nothing is fixed to a single level and nothing is averaged
- tile colour = corrected winner; a cell inside its practical-equivalence threshold is drawn as a tie
- tile fill is fully opaque and purely categorical; probability best is a separate channel (white overlay dot, area proportional to the value rescaled from chance = 1/3 to 1.00), so shading can never be mistaken for an extra category
- platforms compared: static, uav, ugv; never preferred in any cell: uav, ugv
- outcome counts across all tiles: {'static': 169, 'tie': 23} (of which 23 ties)
- extended per-metric versions with numeric probability-best are written as `fig02_extended_<metric>` for Supporting Information
- files: `fig02_platform_preference.pdf`, `fig02_platform_preference.svg`, `fig02_platform_preference.png`, `fig02_extended_support_richness_recall.pdf`, `fig02_extended_support_richness_recall.svg`, `fig02_extended_support_richness_recall.png`, `fig02_extended_rare_species_detection_probability.pdf`, `fig02_extended_rare_species_detection_probability.svg`, `fig02_extended_rare_species_detection_probability.png`, `fig02_extended_false_absence_rate.pdf`, `fig02_extended_false_absence_rate.svg`, `fig02_extended_false_absence_rate.png`, `fig02_extended_source_recall.pdf`, `fig02_extended_source_recall.svg`, `fig02_extended_source_recall.png`
- plotted values: `data/fig02_platform_preference.csv` (192 rows)

## fig03_duration_attrition — Survey duration, static attrition, and the platform crossover

- source: `corrected_c_t2/replication_metrics.parquet` (replication level, not the summary values quoted in the report)
- metrics: support_richness_recall, rare_species_detection_probability
- budget conditions retained as facets (equal_total_cost, equal_human_labor); never pooled
- static attrition: high = 0.5 d⁻¹
- factors held fixed by the tier: area=large, traversability=low, community=balanced, sensor=payload
- means over completed replications; 95% bootstrap intervals resample `truth_id` blocks
- infeasible replications are excluded from the means and their share is annotated on the affected panels
- leading platform by duration (rare_species_detection_probability, equal_human_labor): d1: static → d7: static → d30: ugv
- leading platform by duration (rare_species_detection_probability, equal_total_cost): d1: static → d7: static → d30: ugv
- leading platform by duration (support_richness_recall, equal_human_labor): d1: static → d30: ugv → d7: static
- leading platform by duration (support_richness_recall, equal_total_cost): d1: static → d7: static → d30: ugv
- files: `fig03_duration_attrition.pdf`, `fig03_duration_attrition.svg`, `fig03_duration_attrition.png`
- plotted values: `data/fig03_duration_attrition.csv` (36 rows)

## fig04_traversability — Ground traversability: ecological degradation and operational infeasibility

- panel (a): `corrected_c_t5/replication_metrics.parquet`, Support richness recall, means over completed replications with 95% `truth_id`-block bootstrap intervals
- panel (a) is faceted by community, budget rather than averaging over them
- traversability is ordered high → low (stated on the axis)
- panel (b): infeasibility share per traversability level and platform, with infeasible replications retained in the denominator
- panel (b) tiers: c_propagation, c_t1, c_t2, c_t5, c_t6; the primary tier is drawn solid and the others hatched, because they differ in duration, attrition and community and must not be read as one pooled rate
- UAV invariance across traversability verified at runtime: spread = 0; the legend records it only when the check passes
- panel (b) draws only platforms that are infeasible somewhere; platforms at 0% everywhere are named on the panel rather than drawn as invisible bars
- panel (a) shows ecological degradation among deployed surveys; panel (b) shows complete inability to deploy — the two are deliberately not combined
- files: `fig04_traversability.pdf`, `fig04_traversability.svg`, `fig04_traversability.png`
- plotted values: `data/fig04_traversability.csv` (76 rows)

## fig05_ugv_payload_ablation — UGV dwell versus payload: sensor-regime ablation

- source: `corrected_c_t6/replication_metrics.parquet`
- metrics: support_richness_recall, rare_species_detection_probability; x-axis: sensor regime (equal, payload)
- faceted by community, temporal — not averaged, because the value of a payload advantage depends on both
- series: UGV and UGV array drawn prominently; static shown as a lighter secondary comparator
- means over completed replications; 95% `truth_id`-block bootstrap intervals
- Support richness recall under equal sensors: UGV vs UGV array identical across 120 matched replications
- Rare-species detection probability under equal sensors: UGV vs UGV array identical across 120 matched replications
- files: `fig05_ugv_payload_ablation.pdf`, `fig05_ugv_payload_ablation.svg`, `fig05_ugv_payload_ablation.png`
- plotted values: `data/fig05_ugv_payload_ablation.csv` (48 rows)

## figS1_disturbance_mechanisms — Acoustic masking versus behavioural disturbance

- source: `corrected_b_modules/replication_metrics.parquet` (Stage-B module matrix)
- condition relabelling: `none` → masking only (self-noise on, suppression amplitude 0 — the condition the legacy programme ran); `no_masking` → behavioural only; `corrected` → masking + behavioural
- panel (a): mean detections per replication, log axis, 95% `truth_id`-block bootstrap intervals
- panel (b): the same means divided, within platform, by that platform's `none` (masking-only) value; the denominator is named on the axis
- faceted by area; pooled over traversability, temporal, sensor, budget — these change detection counts but not the ordering of the three conditions
- files: `figS1_disturbance_mechanisms.pdf`, `figS1_disturbance_mechanisms.svg`, `figS1_disturbance_mechanisms.png`
- plotted values: `data/figS1_disturbance_mechanisms.csv` (18 rows)

## figS2_winner_transitions — Corrected versus legacy preferred-platform transitions

- source: `analysis/{c_propagation,c_t1,c_t2,c_t5,c_t6}_comparison.parquet`, pooled across Stage-C subsets (tier composition listed here; the transition itself is a model effect measured at matched factor settings within each tier)
- headline metrics with a legacy counterpart: false_absence_rate, rare_species_detection_probability
- headline metrics with no legacy counterpart, therefore not shown: source_recall, support_richness_recall
- the corrected axis includes an explicit practical-equivalence (tie) column
- occupancy_map_rmse is drawn in its own panel and labelled diagnostic only
- headline cells whose preferred platform changed: 25 of 156
- files: `figS2_winner_transitions.pdf`, `figS2_winner_transitions.svg`, `figS2_winner_transitions.png`
- plotted values: `data/figS2_winner_transitions.csv` (40 rows)

## figS3_propagation — Structural robustness to the vegetation path model

- source: `corrected_c_propagation/replication_metrics.parquet`
- formulations compared: midpoint vs path_integrated
- vegetation attenuation coefficient: 0.02 dB m⁻¹
- means with 95% `truth_id`-block bootstrap intervals; the paired changes below compare each platform against itself on the same latent truths
- Static: mean paired change -0.00139 (support_richness_recall, n=60)
- UAV: mean paired change +0.00139 (support_richness_recall, n=60)
- UGV: mean paired change -0.00565 (support_richness_recall, n=59)
- support_richness_recall: preferred platform unchanged (static)
- rare_species_detection_probability: preferred platform unchanged (static)
- n_detections: preferred platform unchanged (static)
- n_detections is included as an absolute-scale diagnostic, not as platform-selection evidence
- files: `figS3_propagation.pdf`, `figS3_propagation.svg`, `figS3_propagation.png`
- plotted values: `data/figS3_propagation.csv` (18 rows)

## figS4_occupancy_diagnostic — Occupancy estimator diagnostic against a constant-prevalence null

- source: `corrected_c_t1/replication_metrics.parquet` (support_occupancy_rmse)
- the constant-prevalence null is sqrt(p(1-p)) with p the true occupancy prevalence, rebuilt from the latent truth because no output column stores it (`5` replications per comparison group; cached to `data/occupancy_null_prevalence.csv`)
- rebuilding the truth executes no survey, propagation or detection and writes nothing into the results tree
- platform means worse than the null: 6 of 6
- labelled in-figure as diagnostic only; this metric is excluded from every platform-selection figure by `data.assert_headline`
- error bars are the between-replication standard deviation, not a paired interval: the comparison of interest here is against the null, not between platforms
- files: `figS4_occupancy_diagnostic.pdf`, `figS4_occupancy_diagnostic.svg`, `figS4_occupancy_diagnostic.png`
- plotted values: `data/figS4_occupancy_diagnostic.csv` (8 rows)

## figS5_vertical_strata — Vertical-stratum outcomes by platform

- source: `corrected_c_t1/replication_metrics.parquet`
- absolute per-stratum richness recall and false-absence rate; no canopy-to-ground ratio is used anywhere (the ratio is undefined when ground detections are zero and takes an infinite fallback)
- guild-to-stratum assignment is by mean true source height, a property of the shared truth, so it is identical across platforms within a comparison group
- means over completed replications with 95% `truth_id`-block bootstrap intervals
- pooled over the tier's remaining factors (area, traversability, budget, community, temporal regime); the stratum contrast is the subject here and Figure 2 carries the factor-resolved view
- files: `figS5_vertical_strata.pdf`, `figS5_vertical_strata.svg`, `figS5_vertical_strata.png`
- plotted values: `data/figS5_vertical_strata.csv` (24 rows)

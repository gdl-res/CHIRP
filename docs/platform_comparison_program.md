# Platform-comparison experiment program

This document describes the platform-selection study built on top of the core
simulator: the modeling capabilities added to make the static-vs-UAV-vs-UGV
comparison meaningful, the tiered experiment program that maps the trade-off
surface, how to reproduce it, and the findings the tooling produced. It
documents the *software and experiments*, not a manuscript; scientific
statements here are summaries of what the tooling computes, each reproducible
from the committed manifests.

See also: `docs/configuration.md` (the new config knobs), `docs/assumptions.md`
(first-order models and their limitations), `docs/experiment_execution.md`
(the runner), and `docs/output_schema.md` (output tables).

---

## 1. Motivation

A naive comparison makes the static network win trivially and uninformatively:
it is cheap, persistent, perfectly reliable, and omnipresent, and the coarse
metrics saturate. Making the comparison honest required representing the real
costs and capabilities that differentiate the platforms, then mapping *where*
each is preferable rather than declaring a single winner. Every capability
below is config-gated with a default that preserves prior behavior, so the
Milestone-2..8 pipeline and its determinism are unchanged unless a knob is set.

---

## 2. Modeling capabilities added

| Capability | Config knob(s) | Module | Tested in |
|---|---|---|---|
| Repeated sorties + coverage-pass relocation (mobile platforms redeploy across the calendar window; K = n_passes occasions; effort/coverage scale with area) | `UAVCfg/UGVCfg.turnaround_time_s`, `max_sorties` | `simulation/sortie.py`, `uav_survey.py`, `ugv_survey.py` | `tests/unit/test_sortie.py`, `tests/integration/test_priority1_build.py` |
| Survey-area factor + area-scaled mobile candidate pool (mobile `n_waypoints` grows with survey width; static hardware count does not) | `experiment.area_ref_width_m` | `platforms/budget.apply_area_scaling` | `tests/integration/test_priority1_build.py` |
| Richer 12-guild communities across four vertical strata, with a cryptic (premium-sensor-only) variant | `community.species_config` → `configs/species/{balanced,ground_dominated,canopy_dominated,cryptic}.yaml` | (configs) | `tests/unit/test_edge_case_features.py` |
| Temporal calling regime (common vs rare/concentrated) | `community.temporal_regime` | `ecology/calling.py` | `tests/integration/test_priority1_build.py` |
| `equal_labor` budget (static station count limited by area × terrain field-labour; mobile reaches sites autonomously) | `experiment.budget_type: equal_labor` | `platforms/budget.apply_labor_budget` | `tests/unit/test_edge_case_features.py` |
| Static attrition (loss/theft/failure of deployed recorders over the campaign) | `StaticStationCfg.attrition_rate_per_day`, or `experiment.static_attrition_rate_per_day` | `simulation/survey.py` | `tests/unit/test_edge_case_features.py` |
| Sensor regime (equal reference vs native payload) + premium UGV microphone-array payload | `experiment.sensor_regime`; `configs/platforms/ugv_array.yaml` | `platforms/budget.apply_sensor_regime` | `tests/integration/test_priority1_build.py`, `tests/unit/test_edge_case_features.py` |
| Landscape-scale occupancy-map RMSE (breadth-rewarding: fitted vs true occupancy over the whole covariate range, not just visited sites) | (always computed) | `metrics/ecological.occupancy_map_rmse` | `tests/unit/test_edge_case_features.py` |
| Source-localization error (array-aware: error ≈ source-to-sensor distance / array_size) | (always computed) | `metrics/localization.py` | `tests/unit/test_edge_case_features.py` |
| First-order animal movement (source drift + nearest-site call attribution) | `community.movement_speed_m_per_day` | `ecology/movement.py` | `tests/unit/test_edge_case_features.py` |
| Graceful "UGV cannot deploy" outcome (impassable base → zero-site result, not a crash) | (automatic) | `platforms/ugv.UGVBaseUnplaceableError`, `ugv_survey.py` | `tests/integration/test_ugv_survey.py` |

New operational/ecological metric columns: `occupancy_map_rmse`, `localization_error_m`,
`stations_lost`, `n_sorties`, `n_passes`, `sorties_per_pass`.

---

## 3. The experiment program (tiers)

Six independent, checkpoint-resumable tier manifests under `configs/experiments/`.
Each writes its own `results/program/<tier>/` (gitignored). All run at 100
replications. `traversability` mostly held at `medium` unless it is the axis
under study; `sensor` levels `equal`/`payload`; budgets `equal_time`,
`equal_cost`, `equal_labor`.

| Tier | Manifest | Cells | Design | Purpose |
|---|---|---|---|---|
| T1 core | `t1_core.yaml` | 216 | Platform × Budget(3) × Area(3) × Community(balanced/cryptic) × Sensor × Temporal, 1-day | platform-selection phase diagrams; sensitivity + ablation base |
| T2 dynamics | `t2_dynamics.yaml` | 36 | Platform × Budget(cost/labour) × Duration(1/7/30 d) × Attrition(0/0.5) × large × low-trav | the mobile crossover (attrition compounding over duration) |
| T3 capability | `t3_capability.yaml` | 32 | Platform(+ugv_array) × Community(balanced/cryptic) × Sensor × Area(small/large) | localization + cryptic-guild story |
| T4 robustness | `t4_robustness.yaml` | 12 | Platform × Movement(still/moving) × Disturbance(off/on), 7-day | robustness (movement/disturbance) |
| T5 UGV terrain | `t5_ugv_terrain.yaml` | 36 | Platform(static/uav/ugv_array) × Traversability(3) × Budget(cost/labour) × Community, large/rare/attrition/7-day | the traversability switch (UGV vs UAV vs static) |
| T6 UGV payload | `t6_ugv_payload.yaml` | 32 | Platform(+ugv_array) × Sensor(equal/payload) × Community × Temporal, high-trav/large/labour/attrition/7-day | causal ablation: *why* the UGV wins (array vs dwell) |

Also `configs/experiments/priority1_full.yaml` (648-cell Priority-1 factorial) and
several probe manifests (`features_probe`, `mobile_regime`, `priority1_area_probe`)
used during development.

---

## 4. Running and analysing

```bash
# run a tier (parallel, prune per-cell dirs after aggregation)
forest-acoustics run-experiment configs/experiments/t1_core.yaml \
    -o results/program/t1_core -j 18 --prune-cells

# ... repeat for t2_dynamics, t3_capability, t4_robustness, t5_ugv_terrain, t6_ugv_payload

# analysis: phase diagrams + causal-ablation tables + sensitivity indices
python scripts/analyze_program.py
```

Outputs under `results/program/`:

- `<tier>/{aggregated_metrics,replication_metrics,scenario_table,platform_comparison}.parquet`
- `figures/` — platform-selection phase diagrams (`<tier>_<metric>_<fx>-x-<fy>.png`)
- `analysis/<tier>_sensitivity_eta2.parquet` — first-order variance-share (η²)
  per factor per metric. For a balanced factorial this equals the Sobol
  first-order index.
- `analysis/ablation_<tier>_<metric>.parquet` — 2-level factorial main effects +
  pairwise interactions (`experiments.ablation.factorial_effects`).
- `README.md` — per-tier summary.

`scripts/analyze_priority1.py` is the analogous analysis for the Priority-1 run.

---

## 5. Findings

Reproducible from the manifests above. Ranked per metric (no single composite);
the K=1-style mobile-occupancy caveat is in `docs/assumptions.md`.

### 5.1 Which factor decides the outcome (sensitivity)

First-order variance share (η²) from T1: **platform choice dominates every
metric** (0.42 richness → 0.85 localization) — it matters more than any
environmental factor. Then **temporal rarity** (~0.24–0.27) and **community**
(cryptic guilds, ~0.24 for richness). Traversability and sensor-regime have
near-zero *first-order* effect; they act through interactions and via the
capability tiers.

### 5.2 Where each platform wins

- **Static** is the default winner across the broad easy operating envelope
  (small/short/cheap/accessible, and under `equal_cost` where cheap dense ARUs
  blanket the area): it wins nearly all of T1.
- **UAV** wins the hard-logistics regime — large, remote, **low-traversability**,
  long campaigns with sensor attrition, under a labour budget — on rare-species
  detection and landscape occupancy-mapping (T2: e.g. 30-day/equal-labour
  rare-detection UAV 0.85 vs static 0.41). It is the mobile platform of choice
  exactly where the ground robot cannot go.
- **UGV** wins in large, **ground-traversable** landscapes under a labour budget
  on tasks that reward its **array payload** (source localization; cryptic/faint
  species) or its **long quiet dwell** (rare, disturbance-sensitive species).
- **No universal winner** (there are regimes where each of the three is
  preferable), so the deliverable is a preference *map*, not a ranking.

### 5.3 The ground robot: when and why (T5/T6)

**Traversability is the switch between the two mobile platforms** (T5, large /
cryptic+rare / attrition):

- richness and localization: `ugv_array` wins at *every* traversability (array
  capability), localization degrading 5.3 m → 10.5 m as terrain worsens;
- rare-detection under a labour budget: `ugv_array` wins at high/medium
  traversability but **flips to the UAV at low traversability** (the UGV can no
  longer traverse);
- under `equal_cost`, dense cheap static wins rare-detection at all terrains.

**Why it wins — the payload ablation (T6, equal vs payload sensor)** cleanly
separates two independent mechanisms:

1. **Payload / microphone array** → the **richness (cryptic) and localization**
   wins. Stripping the array (`sensor_regime: equal`) collapses `ugv_array` back
   to the mono UGV: richness 0.96 → 0.85, localization 5.3 m → 19.7 m.
2. **Deep quiet dwell + endurance** → the **rare-species detection** win, which
   is *sensor-independent* (UGV ≈ 0.82 with either sensor vs static 0.55, UAV
   0.63) — it comes from 30-min motors-off recording across many sites, not the
   microphone.

### 5.4 Honest negatives

- **Animal movement does not favour mobile platforms.** Passive-acoustic
  detection of a moving source needs space-time coincidence, which always-on
  static sensors achieve better than intermittent mobile visits (T4: UAV
  richness 0.93 → 0.53 with movement; static ~unchanged). The "mobile tracks
  moving animals" intuition is a visual/active-tracking advantage, not a
  passive-acoustic one.
- **`canopy_ground_detection_ratio` is `inf`-prone** (division by zero ground
  detections); the vertical-sampling difference is reported via a bounded
  high-detection fraction instead (see `scripts/analyze_priority1.py`).

---

## 6. Assumptions and limitations

All new models are first-order and documented in `docs/assumptions.md`
(labour-cost model, attrition hazard, movement drift + nearest-site
attribution, occupancy-map uniform covariate grid, array-localization
`1/array_size` proxy, coverage-pass sortie model, area-scaling). Two open
items flagged for later work: the disturbance approach-radius direction is
currently opposite to the design intent (a Priority-2 decision), and platform
comparison is reported per metric rather than via a composite utility.

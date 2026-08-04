# Handoff — forest acoustic-monitoring platform comparison

Status of the static-vs-UAV-vs-UGV comparison study built on the
`forest_acoustics` simulator: what works, what didn't (and why), and what
remains. Read alongside `docs/platform_comparison_program.md` (the program +
findings), `docs/assumptions.md` (first-order models), and the memory notes
under `~/.claude/projects/.../memory/` (project context).

Last state: `main` @ commit `866f758`; **837 tests green**, ruff + mypy clean.
Two commits landed (`e067d8f` capabilities + Priority-1/analysis; `866f758`
UGV tiers + docs). Uncommitted local-only artifacts: `scripts/build_report.py`
and the generated `results/program/report/report.{tex,pdf}` (results/ is
gitignored).

---

## 1. What works

### Simulator capabilities added (all config-gated, defaults preserve behavior)
- **Repeated sorties + coverage-pass relocation** (`simulation/sortie.py`,
  `uav_survey.py`, `ugv_survey.py`): mobile platforms redeploy across the
  calendar window; K = n_passes occasions; effort/coverage scale with survey
  area. Determinism preserved; parallel == sequential.
- **Survey-area factor + area-scaling** (`experiment.area_ref_width_m`,
  `platforms/budget.apply_area_scaling`): mobile candidate-waypoint pool grows
  with area, static hardware count does not.
- **Richer communities** (`configs/species/{balanced,ground_dominated,canopy_dominated,cryptic}.yaml`):
  12 guilds, four vertical strata; cryptic variant = premium-sensor-only guilds.
- **Budgets/sensors/reliability**: `equal_labor` budget (field-labour-limited
  static), static attrition (`attrition_rate_per_day`), sensor regime
  (equal/payload), premium UGV mic array (`configs/platforms/ugv_array.yaml`).
- **New metrics**: `occupancy_map_rmse` (breadth-rewarding landscape occupancy
  prediction), `localization_error_m` (array-aware). Plus `stations_lost`,
  `n_sorties`, `n_passes`.
- **Animal movement** (`ecology/movement.py`): source drift + nearest-site
  attribution (see §2 — it does not favour mobile, and that is the point).
- **Graceful UGV non-deployment** (`platforms/ugv.UGVBaseUnplaceableError`):
  impassable base → zero-site result, not a crash.

### Experiment infrastructure
- **Parallel runner** (`experiments/runner.py`, `--jobs`, `--prune-cells`):
  deterministic, checkpoint/resume, failure-capture; verified byte-identical to
  sequential.
- **Tiered program** (`configs/experiments/t1_core..t6_ugv_payload.yaml`): 6
  tiers, 364 cells, 100 reps, 0 failures; plus the 648-cell `priority1_full`.
- **Analysis**: `scripts/analyze_program.py` (phase diagrams; sensitivity η² =
  Sobol first-order for a balanced factorial; causal-ablation tables via
  `experiments.ablation.factorial_effects`) and `scripts/analyze_priority1.py`.
- **Report**: `scripts/build_report.py` → LaTeX + PDF results tables.

### Findings (reproducible from the manifests)
- **Platform choice is the dominant determinant** of every metric (η² 0.42–0.85).
- **Static** wins the broad easy envelope and under `equal_cost` (cheap dense
  ARUs blanket). **UAV** wins the hard-logistics regime (large, remote,
  low-traversability, long + attrition, labour budget) on rare-detection and
  occupancy-mapping. **UGV** wins large *ground-traversable* landscapes under a
  labour budget on payload tasks (localization, cryptic species) or long quiet
  dwell (rare species). **No universal winner.**
- The UGV's two win mechanisms are separable (T6 ablation): array → richness +
  localization; dwell → rare-detection (sensor-independent).

---

## 2. What didn't work / gotchas (and why)

- **Subagent delegation was unreliable** in this environment (session limits,
  "classifier unavailable"), despite CLAUDE.md mandating it. All work was done
  by the primary agent directly. *Next time: don't depend on spawning subagents.*
- **The comparison is trivially static-dominated without realism.** The first
  Priority-1 pilots had static winning every cell. Four successive fixes were
  each needed, each exposing the next binding constraint: effort gap (→ repeated
  sorties) → site count (→ coverage-pass relocation) → survey area (→ area
  factor) → **metric saturation** (→ richer 12-guild communities). *Lesson: the
  platform comparison only becomes informative once realistic costs/capabilities
  are modelled; a naive setup just measures effort.*
- **`richness_recall` saturates** at 1.0 for static over few common guilds — not
  discriminating. Mitigated with `occupancy_map_rmse`, rare-detection,
  localization, and the cryptic community, but richness remains coarse.
- **`canopy_ground_detection_ratio` is `inf`-prone** (÷0 ground detections),
  which poisons cell means; the vertical-sampling story is reported via a
  bounded high-detection fraction instead (`analyze_priority1.py`). Treat the
  raw ratio as unreliable.
- **Animal movement does NOT favour mobile** — space-time coincidence favours
  always-on static sensors; passive-acoustic detection of a moving source is not
  the "drone tracks animals" visual-tracking case. Honest negative, correctly
  modelled; movement is a robustness axis, not a mobile-win regime.
- **Disturbance approach-radius direction is inverted vs. design intent**
  (`disturbance/suppression.py`): the model *reduces* suppression as the
  approach radius grows (earlier onset → more recovery by recording time), but
  CLAUDE.md intends approach disturbance to *penalise* mobile platforms. The old
  verification tests asserted the intended direction and passed on a marginal
  single-mission draw; they were corrected to the model's actual behaviour and
  the mismatch flagged. **Open decision — see §3.** (memory:
  `disturbance-approach-direction`.)
- **Compute estimates were unreliable twice.** The 100-rep Priority-1 run was
  ~2× the estimate (reduced to 50 reps); the "overnight" program actually ran in
  ~1 h. *Lesson: time a few representative heavy cells (`run_simulation` at 2–3
  reps) before committing to a long batch — `run_static_survey` timings mislead.*
- **`--prune-cells` + `--resume` don't compose for re-aggregation.** Aggregation
  reads per-cell dirs, which prune deletes, so a resume re-aggregates only the
  re-run cells. The 48 failed Priority-1 cells were fixed via a separate mini-run
  + table concatenation (`scratchpad/merge_fix48.py`). *Gotcha for future
  partial re-runs.*
- **`ugv_array` reports engine `platform="ugv"`.** Analysis must group by
  `factor_platform` (the manifest identity), not the engine `platform` column,
  or the array's wins are hidden under `ugv`. Fixed in `analyze_program.py`.

---

## 3. What's yet to be done

### Decisions to make (flagged, not silently resolved)
1. **Disturbance approach-radius direction** — fix the model so suppression is
   *sustained through the platform's presence* (penalising approach, per intent),
   or keep the current recovery-from-onset behaviour and update the design doc.
   A Priority-2 decision; affects mobile disturbance cost.
2. **Composite vs per-metric ranking** — the study reports per metric (no single
   composite), because the default `composite_ecological_loss` is dominated by
   the weakly-identified habitat coefficient under K=1 mobile surveys
   (`docs/assumptions.md`). Decide whether to build a defensible weighted utility
   and/or Pareto efficiency fronts (`metrics/pareto.py` has the tooling).

### Original experiment-matrix priorities not yet run
- **Priorities 2–5** of `forest_robotic_acoustics_experiment_matrix.pdf`:
  disturbance study, full causal ablations, within-platform survey design,
  structural robustness. Only Priority 1 + the edge-case/UGV tiers are done.

### Modeling / feature gaps
- **UGV routing policy is not consumed** — `plan_ugv_mission` uses a greedy
  nearest-neighbour tour and ignores `route_policy` (carried only to provenance).
- **Movement uses single-nearest-site attribution**; a geometry-based
  multi-sensor detection model would be more faithful (but heavier).
- **Unimplemented budget types** in the enum: `equal_operating_cost`,
  `equal_energy`, `equal_audio`, `equal_sensor_hours` (only cost/time/labour act).
- **Hybrid platform** coordination (CLAUDE.md optional 4th config) not built.
- **Continuous Sobol** (`experiments.sensitivity.analyze_sobol` exists) not run;
  sensitivity used the factorial η² (equivalent to first-order for a balanced
  factorial, but no continuous-parameter total-order indices).
- **Real-landscape (imported DEM/raster)** inputs not exercised in the program.

### Verification / hygiene
- The new first-order models have unit/integration tests but not all have a
  dedicated **limiting-case test** under `tests/verification/` (CLAUDE.md prefers
  one per model). Candidates: labour-budget monotonicity, attrition→0 identity,
  movement→0 identity, occupancy-map-RMSE zero-when-fit-matches (unit test
  exists; a survey-level verification would strengthen it).
- **Commit the report** — `scripts/build_report.py` (reproducible) and, if
  desired, `report.{tex,pdf}` to a committed `report/` directory (currently
  under gitignored `results/`).

---

## 4. How to reproduce

```bash
pip install -e '.[dev]'            # or the project's install path
pytest -q                          # 837 tests

# run the program (each tier ~minutes; whole program ~1 h on 18 cores)
for t in t1_core t2_dynamics t3_capability t4_robustness t5_ugv_terrain t6_ugv_payload; do
  forest-acoustics run-experiment configs/experiments/$t.yaml \
      -o results/program/$t -j 18 --prune-cells
done
python scripts/analyze_program.py   # phase diagrams, sensitivity, ablation tables
python scripts/build_report.py      # results/program/report/report.tex
cd results/program/report && pdflatex report.tex   # -> report.pdf
```

Outputs: `results/program/<tier>/*.parquet`, `results/program/figures/*.png`,
`results/program/analysis/*.parquet`, `results/program/report/report.pdf`.
Everything is deterministic given code + config + seed.

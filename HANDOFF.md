# Handoff — forest acoustic-monitoring platform comparison

State of the static-vs-UAV-vs-UGV simulation study for the next agent. Read
alongside:

- `docs/corrected_model_report.md` — **the primary document**: the corrected (v2)
  model, its design rationale, the validation program, full results, and
  limitations. Read this before changing scientific behaviour.
- `CORRECTIVE_IMPLEMENTATION_PLAN_REVISED.md` — the specification being
  implemented (work packages, phase gates).
- `docs/platform_comparison_program.md` — the legacy (v1) tiered program.
- `docs/assumptions.md` — first-order model assumptions.

---

## 1. Repository state (verified)

| | |
|---|---|
| branch | `corrective-model-v2` (branched from `main`) |
| latest commit | `225548b` "Add the manuscript figure pipeline and render it from the corrected results" |
| previous | `7054fa2` "Add corrected simulation model (v2) and its reduced validation program" |
| `main` | `866f758`, unchanged |
| uncommitted | none |
| tests | **1159 passed** (`python -m pytest -q`) |
| lint / types | `ruff check src tests scripts` clean; `mypy src` clean (99 files) |

`results/` is gitignored, so the run outputs under `results/corrected_v2/`
(123 MB) and `results/program/` (4.8 MB) exist locally but are **not** in Git.
That includes the working records
`results/corrected_v2/{baseline_audit,wp2_notes,wp3_notes,wp8_notes}.md` and the
generated `results/corrected_v2/README.md`. Everything needed to evaluate the
work is in the committed `docs/corrected_model_report.md`.

To put the branch on `main`:

```bash
git checkout main && git merge --ff-only corrective-model-v2
```

---

## 2. Session goal and what was completed

**Goal.** Finish the corrective pass: WP8, the reduced corrected validation
program, and stop at Gate 7 (human review) before the full rerun.

**Completed and verified.**

- WP0–WP7 were already implemented (uncommitted) when this session started;
  WP8 was executed here, and the whole pass is now committed as `7054fa2`.
- Stage A smoke: 3 cells × 2 reps. Deterministic on rerun; the exhaustive
  `match_reference` reproduces the production matcher's detections, `y` and
  `p_detect` exactly at the pilot configuration.
- Stage B module matrix: 288 cells × 10 reps, 0 failures.
- Stage C: T1 (144×30), T2 (18×50), T5 (48×30), T6 (32×30), propagation (12×30),
  each with a matched legacy-reference grid. 0 failures; 34 UGV replications
  reported `infeasible` with reasons (not crashes).
- Budget caps calibrated from Stage B and written into
  `configs/experiments/corrected_base.yaml` with provenance.
- `docs/corrected_model_report.md` written as the single evaluation document.

**Headline result** (verified, tables in `results/corrected_v2/analysis/`). The
corrected model changes the winner in **100 of 234** headline contrasts where
both models report the metric (42.7%), concentrated in `occupancy_map_rmse`
(86% of its 78 contrasts change, mostly static → uav). 180 of 780 corrected
contrasts (23%) are practical ties. Static still wins most cells (470/780); the
legacy conclusion that no platform dominates survives. **Read this together with
the occupancy caveat in §6.**

---

## 3. Files changed, and why

New modules (the corrected model, under `src/forest_acoustics/`):

| path | why |
|---|---|
| `simulation/truth.py` | one platform-independent latent truth per replication; `truth_id` from a config-digest allowlist so separate processes rebuild it identically |
| `simulation/receivers.py` | one `ReceiverIntervals` primitive per platform, so there is one matcher instead of three detection loops |
| `simulation/matching.py` | reference + indexed pair matchers, required to agree by exact equality |
| `simulation/pair_rng.py` | counter-based per-pair draws, which is what makes pruning and chunking bit-exact |
| `simulation/history.py` | J-axis rule, support-scope and per-stratum metrics |
| `simulation/survey_v2.py`, `simulation/adapters/` | corrected per-replication pipeline and platform adapters |
| `disturbance/trajectory.py` | disturbance driven by the realized presence timeline, so approach accumulates |
| `platforms/resources.py`, `platforms/budget_v2.py` | realized cost/labour/audio, with hard caps enforced by an effort scan |
| `acoustics/range.py` | conservative prune radius as a declared model parameter |
| `experiments/paired.py` | paired contrasts, bootstrap intervals, probability-best, equivalence |

Modified (new behaviour gated on `experiment.science_model_version`; the legacy
path is unchanged): `config/models.py` (new configuration),
`simulation/engine.py` (dispatch), `simulation/records.py` (new records, chunked
`site_index_at`), `simulation/seeds.py` (string-keyed RNG namespaces),
`acoustics/{attenuation,detection}.py` (path-integrated vegetation),
`routing/*` (graph-cost-aware policy interface), `metrics/localization.py`
(renamed to a capability proxy),
`experiments/{matrix,runner,aggregation}.py` (comparison groups, output schema).

Manuscript figures (`225548b`):

- `scripts/make_paper_figures.py` + `scripts/figures/` — four main-text and five
  supporting figures rendered from `results/corrected_v2` to
  `figures/generated/` (PDF, SVG, PNG), with the plotted values as CSV and a
  provenance README. `scripts/figures/data.py::assert_headline` enforces the
  metric allowlist in code, and it is stricter than the `headline_metric` column
  in `analysis/*_comparison.parquet`, which marks the occupancy metrics as
  headline.
- Regenerate with
  `python scripts/make_paper_figures.py --results results/corrected_v2 --output figures/generated`.

Tooling and configuration:

- `scripts/gen_corrected_manifests.py` — generates every `corrected_*` / `legacyref_*` manifest
- `scripts/run_corrected_pilots.sh [ab|c|all]` — executes the program
- `scripts/calibrate_budget_caps.py` — derives Stage-C caps from Stage B
- `scripts/compare_corrected.py` — builds the corrected-vs-legacy tables
- `configs/experiments/corrected_base.yaml`, `corrected_legacy_base.yaml`, and
  the ten Stage-A/B/C manifests

---

## 4. Key decisions and assumptions

Decisions (rationale in `docs/corrected_model_report.md` §3 and §5):

1. **Legacy runs were re-executed** on the identical reduced grids rather than
   compared against `results/program`, whose T1 held traversability fixed and
   used different budget proxies. A winner change is therefore attributable to
   the model, not the scenario.
2. **`disturbance: none` means masking ON, amplitude 0** — not
   `disturbance.enabled: false`, which is a master switch that also silences
   platform self-noise (~8× UAV detections). Stage C holds this level.
3. **Budget caps calibrated from Stage B** (`max_cost: 2200`, `max_labor_h: 19`)
   because the schema defaults (12000 / 40) bind nothing at pilot scale. This
   calibrates the caps, not the rate constants.
4. **Headline metrics are the support-scope ones.** `richness_recall` and
   `occupancy_rmse` are scoped to each platform's own sampled cells and are kept
   as diagnostics; `vertical_guild_bias` is `-inf`-prone and likewise demoted;
   `localization_capability_proxy_m` is excluded by construction (dividing by
   the microphone count is an assumption, not a result).

Assumptions that materially affect results — all **exploratory and
uncalibrated**:

- `veg_attenuation_db_per_m = 0.0` in every subset but the propagation one, at
  the project owner's direction (2026-08-04). **Not platform-neutral**: measured
  at 0.1 dB/m the UGV retains 15% of its detections and the UAV 37%, so 0.0 is
  the most UGV-favourable setting the model offers. Any UGV-favourable result
  must be reported with this assumption.
- Resource rate constants (`PlatformResourceRatesCfg`), the disturbance
  amplitude / radii / τ, and the mode-exposure weights are plausible orderings,
  not measurements.
- Practical-equivalence thresholds (0.02 recall-like, 0.01 RMSE-like) are
  judgements set in `scripts/compare_corrected.py`.

---

## 5. Tests and checks run (results)

```
python -m pytest -q                     ->  1159 passed
ruff check src tests scripts            ->  All checks passed
mypy src                                ->  no issues in 99 source files
```

Program execution, measured on 20 cores / 31 GB:

```
Stage A + B   46 min    (-j 16)          ->  3 + 288 cells, 0 failures
Stage C       9 h 37 m  (-j 16, T2 -j 8) ->  254 corrected + 254 legacy cells, 0 failures
```

Gate coverage is tabulated in `docs/corrected_model_report.md` §10.

---

## 6. Known issues and blockers

**Blocker (process).** WP9 — the full 100-replication corrected program — must
**not** start before the human owner reviews the pilot (corrective plan Gate 7,
§22). That review is the next milestone.

**Read alongside the figures.** Under the four permitted headline metrics, the
corrected core comparison (T1) prefers **static in 169 of 192 cells, with the
remaining 23 practical ties**; the UAV is never preferred and the UGV leads on
the mean in 3 cells, all of them ties (`figures/generated/data/fig02_platform_preference.csv`).
That is much starker than the 42.7% winner-change headline below, which is
dominated by `occupancy_map_rmse` — a metric excluded from platform-selection
claims for the reason in the next paragraph.

**Highest-priority scientific issue (verified).** The occupancy metrics are
worse than a trivial baseline. In a representative T1 cell the true occupancy
rate is 0.478, so a constant predictor at the base rate scores RMSE **0.500**;
the fitted models score 0.618 (static), 0.567 (uav), 0.605 (ugv). Every platform
is worse than predicting the base rate, so `occupancy_map_rmse` — which drives
86% of the corrected-vs-legacy winner changes — is not measuring mapping
quality, and the UAV "wins" it by being least-bad. **Do not report the
static → uav flips as better occupancy mapping** until the estimator or the
metric is fixed.

Other known issues:

- Static stations receive **no deployment disturbance** in the corrected
  adapter, though CLAUDE.md specifies one — an asymmetry in a mobile-vs-static
  comparison.
- `support_richness_recall` saturates at 1.0 in easy configurations; the cryptic
  community and rare temporal regime exist to break that, and do so in T5/T6.
- `canopy_ground_detection_ratio` and `vertical_guild_bias` are `inf`/`-inf`
  prone; use the per-stratum recalls instead.
- `--prune-cells` and `--resume` do not compose for re-aggregation: aggregation
  reads the per-cell directories that prune deletes.
- `ugv_array` reports engine `platform="ugv"`; group analyses by
  `factor_platform` (the manifest identity), never the engine column.
- Runtime estimates have been wrong twice historically. Time 2–3 representative
  heavy cells before committing to a long batch.
- Unimplemented budget types remain in the enum (`equal_operating_cost`,
  `equal_energy`, `equal_sensor_hours`); `equal_recorded_audio` now binds but is
  unused in Stage C.
- Hybrid platform coordination is not built; real (imported DEM/raster)
  landscapes are not exercised; continuous Sobol indices are not computed.
- *Reported in an earlier session, not verified here:* subagent delegation was
  unreliable in this environment. All work in this session was done by the
  primary agent directly.

---

## 7. Prioritized next steps

1. **Obtain the Gate-7 review.** The seven open questions are listed in
   `docs/corrected_model_report.md` §9. Nothing below #2 should start first.
2. **Fix the occupancy story** (§6): either improve the occupancy estimator so
   it beats a base-rate predictor, or replace `occupancy_map_rmse` as a headline
   metric. This currently qualifies the largest reported effect.
3. **Decide the propagation assumption** — keep `veg = 0` for legacy
   comparability, or enable attenuation and accept that the corrected and legacy
   programs then differ in physics as well as in model.
4. **WP9**, only after #1: corrected T1–T6 at 100 replications, rebuild the
   analysis and report, preserve the legacy outputs.
5. **WP10**: fold the per-topic documents the plan lists (§20) into or beside
   `docs/corrected_model_report.md`, and correct stale statements in
   `docs/assumptions.md` about mobile occasion count, budget enforcement,
   approach disturbance, localization, and UGV routing.
6. Lower priority: static deployment disturbance; continuous Sobol; real
   landscapes; the remaining budget types; hybrid platform.

---

## 8. Exact commands to resume

```bash
cd /home/gdlres/Desktop/CHIRP
git checkout corrective-model-v2          # latest work; main is at 866f758

pip install -e '.[dev]'                   # only if the environment is fresh
python -m pytest -q                       # expect 1159 passed
ruff check src tests scripts && mypy src

# Re-read the results without re-running any simulation:
python scripts/compare_corrected.py
python scripts/make_paper_figures.py --results results/corrected_v2 --output figures/generated
less results/corrected_v2/README.md
less docs/corrected_model_report.md

# Re-run the pilot from scratch (~10.5 h total on 20 cores):
python scripts/gen_corrected_manifests.py
bash   scripts/run_corrected_pilots.sh ab
python scripts/calibrate_budget_caps.py
bash   scripts/run_corrected_pilots.sh c

# One cell only, for debugging:
forest-acoustics run-experiment configs/experiments/corrected_a_smoke.yaml -j 3
```

Do **not** run `configs/experiments/t*.yaml` (the legacy tiers) expecting
corrected behaviour: those are `legacy_v1` and are frozen so `results/program`
stays reproducible.

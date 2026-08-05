# Handoff — forest acoustic-monitoring platform comparison

State of the static-vs-UAV-vs-UGV simulation study for the next agent. Read
alongside:

- `analysis/platform_sensitivity_v1/results_summary.md` — **read this first**:
  what the sensitivity programme found, and which of the corrected model's
  claims it supports, weakens or contradicts.
- `docs/corrected_model_report.md` — the corrected (v2) model, its design
  rationale, the validation program, results and limitations. Read before
  changing scientific behaviour.
- `analysis/platform_sensitivity_v1/analysis_plan.md` — the sensitivity
  programme's design, factor grids, measured costs, and every deviation from
  its specification.
- `CLAUDE_CHIRP_NEW_EXP.md` — the specification the sensitivity programme
  implements.
- `CORRECTIVE_IMPLEMENTATION_PLAN_REVISED.md` — the corrective-pass
  specification (work packages, phase gates).
- `docs/assumptions.md` — first-order model assumptions.

---

## 1. Repository state (verified)

| | |
|---|---|
| branch | `corrective-model-v2` (branched from `main`) |
| latest commit | `8d3dbee` "Add the platform-sensitivity and decision-boundary programme" |
| previous | `55e1ffe` "Add platform-parameter overrides and realized-parameter reporting" |
| before this session | `8176838` "Rewrite the handoff for the corrected-model state" |
| `main` | `866f758`, unchanged |
| uncommitted | none |
| tests | **1203 passed** (`python -m pytest -q`), ~4m45s |
| lint / types | `ruff check src tests scripts` clean; `mypy src` clean (99 files) |
| pre-flight | `python scripts/validate_sensitivity_manifests.py` → 80/80 |
| analysis QC | `python scripts/analyze_sensitivity.py` → 37/37 |

`results/` is gitignored. Locally: `results/platform_sensitivity_v1/` (324 MB),
`results/corrected_v2/` (123 MB), `results/program/` (4.8 MB). Everything needed
to evaluate the work is committed — the analysis tables under
`analysis/platform_sensitivity_v1/data/` and the figures under
`figures/platform_sensitivity_v1/`.

To put the branch on `main`:

```bash
git checkout main && git merge --ff-only corrective-model-v2
```

---

## 2. Session goal and what was completed

**Goal.** Plan and execute the platform-selection sensitivity and
decision-boundary analyses specified in `CLAUDE_CHIRP_NEW_EXP.md`.

**Completed and verified.**

- **Code.** `platforms.<p>.overrides` makes platform-internal fields sweepable
  from a manifest; all three adapters report the swept parameters as applied.
  Both are no-ops when unused: a corrected-programme cell re-run under the
  changed code reproduces **bit-identically across all 90 rows**
  (`scripts/check_sensitivity_baseline.py`).
- **Programme.** 16 batches, **55,280 paired replications**, 1,844 cells,
  **0 failures**, 956 infeasible runs retained rather than discarded. ~11.7 h of
  compute at `-j 16`. Includes the Analysis-2 adaptive refinement, which
  brackets every Static-UGV crossover to 0.025 or finer.
- **Outputs.** 12 analysis tables, 13 figures (PDF/SVG/PNG plus plotted-value
  CSVs), and the written synthesis: `results_summary.md`,
  `manuscript_implications.md`, `manuscript_insertions.tex`,
  `parameter_mapping.md`, `quality_control.md`, `run_manifest.csv`.

**Headline result.** The corrected model's "Static preferred nearly everywhere"
splits into two claims of very different strength. Against the **UAV** it is
robust — no boundary exists anywhere in the tested range. Against the **UGV** it
is not — a near-tie whose direction is set by the payload sensor advantage, an
uncalibrated parameter, with the nominal configuration sitting on the boundary.
Two scenario properties outrank every platform parameter tested: survey
duration, and vegetation-attenuation magnitude.

---

## 3. Files changed, and why

New modules (`scripts/`):

| path | why |
|---|---|
| `sensitivity/design.py` | one definition of factor grids and scenario contexts, imported by both the manifest generator and the analysis so they cannot drift |
| `sensitivity/core.py` | family loaders, the reference join, paired/feasibility summaries; keeps infeasible runs, which `compare_corrected.py` drops |
| `sensitivity/qc.py` | the pre-flight and post-hoc checks, as assertions rather than prose |
| `gen_sensitivity_manifests.py` | writes every `sens_*.yaml` |
| `validate_sensitivity_manifests.py` | 80 pre-flight checks; run after any manifest edit |
| `run_sensitivity_program.sh` + `record_sensitivity_run.py` | staged execution and per-batch provenance |
| `check_sensitivity_baseline.py` | the baseline-reproduction gate |
| `probe_sensitivity_runtime.py` | runtime and memory measurement |
| `analyze_sensitivity.py` | the 12 analysis tables and `quality_control.md` |
| `make_sensitivity_figures.py` + `figures/sensitivity/` | the 13 figures |

Modified (`src/`), all behaviour-preserving when unused: `config/models.py`
(`PlatformCfg.overrides`), `config/loading.py` (`deep_merge` made public),
`platforms/budget.py` (`apply_platform_overrides` + the sensor-regime guard),
`simulation/adapters/{static,uav,ugv}.py` (realized-parameter columns),
`simulation/engine.py` (those columns registered in the v2 row schema).

---

## 4. Key decisions and assumptions

1. **Every cell runs at 30 replications** (50 feasibility, 20 for the 30-day
   tier), not the specification's screen-at-10-then-refine. Measured cost was
   ~3× lower than the estimate the programme was scoped against, so the whole
   grid is affordable at the refinement count. This avoids missing a crossover
   that a low-power screen failed to flag.
2. **Scenario contexts are one factor, not five.** The full cross is 72 cells
   before any platform parameter is swept. `CONTEXT_ATTRIBUTES` recovers the
   attributes for faceting.
3. **Comparators are simulated once and joined on `truth_id` plus every shared
   scenario factor.** `truth_id` alone is *not* sufficient — the digest excludes
   vegetation attenuation, so one truth is observed at both of its levels and a
   truth-only join silently duplicates every comparator.
4. **Vegetation attenuation is an outer factor** at 0.0 and 0.02 dB/m across
   Analyses 1, 2 and 4, at the project owner's direction.
5. **Payload interpolation holds payload mass fixed** so sensing is not
   confounded with mobility cost, and `array_size` is treated as a gate on array
   gain — which is all this model represents. Nothing here supports a
   beamforming claim.
6. **Static effort is run under grid and random placement.** Under grid
   placement, count and array geometry are one factor and the response is not
   monotone; the random arm shows this is a geometry artefact.

Assumptions inherited unchanged from the corrected model, all **exploratory and
uncalibrated**: resource rate constants, disturbance amplitude/radii/τ, and the
budget caps (calibrated to a 1-day pilot survey scale, not to real budgets).

---

## 5. Tests and checks run (results)

```
python -m pytest -q                          -> 1203 passed
ruff check src tests scripts                 -> All checks passed
mypy src                                     -> no issues in 99 source files
python scripts/validate_sensitivity_manifests.py -> 80/80 checks passed
python scripts/analyze_sensitivity.py        -> 37/37 quality-control checks passed
python scripts/check_sensitivity_baseline.py -> bit-identical, 90/90 rows
```

Measured cost on 20 cores / 31 GB: **~5.4–13 core-seconds per replication**,
~1.1–1.3 GB resident per worker including the 30-day cells, so `-j 16` fits.

**The per-replication figures quoted in the previous handoff (17 s at 1 day,
110–180 s at 7 days) were wrong** — they were derived from file mtimes as
`span × workers ÷ cells`, which assumes perfect packing across a span that
contained idle gaps. They are inflated roughly 3×, and survey duration is *not*
the dominant cost driver: 30× the window costs about 2× the time. Size new
programmes from `scripts/probe_sensitivity_runtime.py` or a measured batch.

---

## 6. Known issues and blockers

**Two defects were found by the quality-control checks during this session, both
fixed, both now pinned by tests.** They are recorded because each produced
plausible-looking wrong numbers rather than an error:

1. Swept parameters were dropped before reaching the output — the v2 row schema
   is a union of *named* keys and the new adapter keys were not registered in
   it. A sweep that silently fails to take effect looks exactly like a sweep
   whose parameter has no effect.
2. The reference join duplicated every comparator row, because `truth_id` alone
   does not disambiguate factors outside the truth digest (§4.3).

**Unchanged from before, and still open:**

- **The occupancy metrics remain worse than a base-rate predictor.** They are
  excluded from every sensitivity result for that reason. Fixing the estimator
  or replacing the metric is still the highest-priority scientific issue.
- Static stations receive **no deployment disturbance**, an asymmetry in a
  mobile-vs-static comparison.
- `support_richness_recall` saturates at 1.0 in easy configurations; the easy
  contexts sit at exactly zero difference in several analyses for this reason.
  Faceting handles it; pooling would not.
- `ugv_array` reports engine `platform="ugv"`. Group on `factor_platform`.
- `--prune-cells` and `--resume` do not compose for re-aggregation.
- Unimplemented budget types remain in the enum.
- Hybrid platform coordination is not built; real imported landscapes are not
  exercised; continuous Sobol indices are not computed.

**New, specific to this programme:**

- The deliberately tight resource caps (`max_cost` 800, `max_labor_h` 6)
  **never made any platform infeasible** at these scenario scales. All observed
  infeasibility was UGV base placement on the traversability graph, so Analysis
  4 supports terrain-driven claims only.
- `experiments/runner.py` drains futures in **submission order**, so
  `checkpoint.json` lags actual completion; a stalled count usually means one
  slow early cell, not a hang. Cell directories are created when a cell
  *starts*, so counting them overstates progress.
- The programme's scenario contexts are chosen to isolate main effects against a
  common anchor. **Interactions among context factors are not identified.**

---

## 7. Prioritized next steps

1. **Human review of `results_summary.md` and `manuscript_implications.md`.**
   The implications document lists four decisions only the authors can take —
   principally whether to report the UGV comparison as a located boundary or to
   withdraw the directional claim. Nothing below should start first.
2. **Decide the attenuation baseline.** Above 0.02 dB/m the platform *ordering*
   changes, so the zero-attenuation core comparison is not a neutral baseline.
   Either re-run the core comparison at a defensible attenuation, or state the
   limitation explicitly.
3. **Fix the occupancy story** — unchanged in priority from the previous
   handoff, and still the largest qualification on the corrected results.
4. **Consider duration.** At 30 days the UGV leads at zero attrition; the core
   comparison is a 1-day survey. Either report more than one duration or make
   the 1-day framing explicit in the claim.
5. **WP9** (corrected T1–T6 at 100 replications) if still wanted. Note the
   corrected cost model above: it is cheaper than previously believed.
6. Lower priority: static deployment disturbance; continuous Sobol; real
   landscapes; remaining budget types; hybrid platform.

---

## 8. Exact commands to resume

```bash
cd /home/gdlres/Desktop/CHIRP
git checkout corrective-model-v2          # latest work; main is at 866f758

pip install -e '.[dev]'                   # only if the environment is fresh
python -m pytest -q                       # expect 1203 passed
ruff check src tests scripts && mypy src

# Re-read the results without re-running any simulation:
less analysis/platform_sensitivity_v1/results_summary.md
less analysis/platform_sensitivity_v1/manuscript_implications.md
less analysis/platform_sensitivity_v1/quality_control.md
open figures/platform_sensitivity_v1/          # 13 figures + README

# Rebuild tables and figures from the existing results (minutes, no simulation):
python scripts/analyze_sensitivity.py
python scripts/make_sensitivity_figures.py

# Re-run the sensitivity programme from scratch (~12 h on 20 cores):
python scripts/gen_sensitivity_manifests.py
python scripts/validate_sensitivity_manifests.py     # gate: 80/80 must pass
python scripts/check_sensitivity_baseline.py         # gate: must be bit-identical
bash   scripts/run_sensitivity_program.sh            # a1 a2 a3 a4 a2_long

# One manifest only, for debugging:
forest-acoustics run-experiment configs/experiments/sens_a1_reference.yaml -j 16
```

Do **not** run `configs/experiments/t*.yaml` (legacy tiers) expecting corrected
behaviour: those are `legacy_v1` and are frozen so `results/program` stays
reproducible. The `corrected_*` manifests remain valid and unchanged.

**If you change a manifest, run `validate_sensitivity_manifests.py` before any
batch.** The programme's compute saving rests on sweeps borrowing their
comparators from a reference manifest by `truth_id`; a manifest edited with its
own master seed or a different replication count produces a disjoint truth set,
and the join then empties silently rather than failing.

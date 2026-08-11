# Handoff — forest acoustic-monitoring platform comparison

State of the static-vs-UAV-vs-UGV simulation study for the next agent. Read:

- `analysis/paper_v1/results_summary.md` — **read this first**: the final
  manuscript programme's results, quality control and limitations.
- `analysis/paper_v1/manuscript_implications.md` — what those results mean for
  each manuscript section, including the one claim that must be revised.
- `analysis/paper_v1/analysis_plan.md` — the programme's design, factor grids,
  cell counts and pre-registered hypotheses.
- `docs/corrected_model_report.md` — the corrected (v2) model. Read before
  changing scientific behaviour.
- `docs/assumptions.md` — first-order model assumptions.

Earlier programmes, superseded but not deleted: `analysis/core_v3/` and
`analysis/platform_sensitivity_v1/`.

---

## 0. Where this stands

**The `paper_v1` programme is complete.** 20 batches, 2,040 scenario cells,
62,160 replications, **zero failed cells**, 52 of 52 quality-control checks
passing, ~60 h of simulation. Sixteen figures, Tables S1–S12 and the three
manuscript documents are written and committed.

Three defects that invalidated parts of the previous programme are fixed:

1. the stratified route policy, which cost `core_v3` 90 of 324 Analysis-D cells;
2. `resolved_policy` ignoring platform overrides, which made the `policy`
   column constant across a route-policy sweep;
3. the missing realized-attenuation column, without which the attenuation
   sweep could not be audited.

**The headline scientific result is that one of the draft's claims does not
survive.** "Static and standard UGV performance overlap substantially" holds on
species richness recall (42% of replications at ceiling) and largely dissolves
on source recall (8% at ceiling): ties fall from 37 to 7 of 81 and the static
network's wins rise from 28 to 49. See `manuscript_implications.md`.

---

## 1. Repository state (verified)

| | |
|---|---|
| branch | `corrective-model-v2` (branched from `main`) |
| latest commit | `93e9a36` |
| `main` | `866f758`, unchanged |
| tests | **1234 passed** (`python -m pytest -q`), ~6 min |
| lint / types | `ruff check src tests scripts` clean; `mypy src` clean (99 files) |
| pre-flight | `python scripts/validate_paper_v1_manifests.py` → **88/88** |
| analysis QC | `python scripts/analyze_paper_v1.py` → **52/52** |
| reproduction gates | `python scripts/check_paper_v1_reproduction.py` → 6/6 bit-identical vs `core_v3` |

`results/` is gitignored. Locally: `results/paper_v1/` (~340 MB),
`results/core_v3/` (~200 MB), `results/platform_sensitivity_v1/` (365 MB),
`results/corrected_v2/` (123 MB). Everything needed to evaluate the work is
committed — the analysis tables under `analysis/paper_v1/data/`, the figures
under `figures/paper_v1/`, and Tables S1–S10 under `analysis/paper_v1/tables/`.

**The 295 MB of batch output is the only copy** and is not backed up. It is
reproducible from the committed manifests and seeds, but reproducing it costs
~55 h.

To put the branch on `main`:

```bash
git checkout main && git merge --ff-only corrective-model-v2
```

---

## 1a. The paper_v1 programme

| batch group | cells | result |
|---|---|---|
| B core comparison | 324 | bit-identical to `core_v3`; all six provisional preference counts reproduce exactly |
| C microphone ladder (+2 references) | 224 | realized-array quality control now **passes**, which `core_v3` could not run at all |
| D UGV opportunity (+reference) | 348 | **324/324 cells**, all three route policies complete (was 234 with 90 failures) |
| A attrition (6 batches + 4 refinement) | 204 | 22 Static–UGV crossovers, every bracket ≤ 0.025 after two automated rounds |
| E feasibility stress | 48 | 524 of 2,400 replications infeasible — enough variation to answer the question |
| F seed stability | 324 | platform ordering agrees in **94.2%** of contrasts at a second seed |
| G disturbance mechanisms | 216 | masking costs the UAV **81%** of detections, behaviour a further **21%**; static flat to machine precision |
| H propagation formulation | 352 | the midpoint/path-integrated swap changes the preferred platform in **7 of 1200** matched contrasts |

Deliverables: 26 analysis tables, 16 figures (PDF/SVG/PNG + plotted-value CSV),
Tables S1–S12 (CSV + LaTeX), `results_summary.md`,
`manuscript_implications.md`, `manuscript_insertions.tex`.

Arms G and H close the analysis brief's S4 and S7. They are numbered S11 and
S12 by order of addition rather than renumbered into those slots, to avoid
disturbing references already written against S1–S10; the mapping is stated in
`manuscript_insertions.tex` and the figures README.

Reproduce end to end:

```bash
python scripts/gen_paper_v1_manifests.py
python scripts/validate_paper_v1_manifests.py     # gate: 71/71
bash   scripts/run_paper_v1.sh                    # ~60 h at -j 18
python scripts/check_paper_v1_reproduction.py     # gate vs core_v3
python scripts/paper/refine.py --round 1          # adaptive attrition refinement
python scripts/analyze_paper_v1.py                # tables + quality control
python scripts/make_paper_v1_tables.py
python scripts/make_paper_v1_figures.py
python scripts/make_paper_v1_results_doc.py
```

---

## 1b. What to do next

The single blocking item is **human review of
`analysis/paper_v1/manuscript_implications.md`**, which recommends revising an
abstract claim. That is an authors' decision, not a computational one, and
nothing else should start before it.

Everything still open is in §6.2; the ordered plan is §7.

---

## 2. The core_v3 programme (superseded by paper_v1)

**Goal.** Three follow-on questions the sensitivity programme left open:

- **B** — does the core comparison hold at a defensible attenuation, and across
  survey windows longer than a day? (This is next-step 2 and 4 of the previous
  handoff, now executed.)
- **C** — does the UGV array's advantage survive giving static stations the
  same microphones, and how much is count versus per-microphone quality?
- **D** — what can the UGV do where terrain is not the binding constraint, and
  is more spatial coverage worth the temporal replication it costs?

**Execution.** Six batches, master seed `20260902`, 30 replications per cell,
`-j 16` on 20 cores.

| batch | cells | completed | failed | wall |
|---|---|---|---|---|
| `core_b_comparison` | 324 | 324 | 0 | 3.4 h |
| `core_c_reference` | 32 | 32 | 0 | 9 min |
| `core_c_mobile_reference` | 32 | 32 | 0 | 9 min |
| `core_c_static_mics` | 160 | 160 | 0 | 41 min |
| `core_d_reference` | 24 | 24 | 0 | 6 min |
| `core_d_ugv_opportunity` | 324 | **234** | **90** | 20.6 h (resumed pass only) |

`core_d_ugv_opportunity` was interrupted by a host reboot partway through its
first pass and resumed the next day; its recorded `wall_clock_s` covers only
the resumed pass, so true elapsed compute is higher.

**Findings** (full detail, with every table, in
`analysis/core_v3/results_summary.md`):

1. **The UAV is dominated.** It loses to the UGV in 80 of 81 cells and to
   static in 69 of 81 on richness recall. No context, attenuation or duration
   in the tested range rescues it.
2. **Static and UGV are close** — 37 of 81 cells practically equivalent,
   static preferred in 28, UGV in 16.
3. **The UGV array's edge is microphone count, not mobility.** Walking static
   stations up the same 1→2→4 microphone ladder migrates the preference from
   the array to static, monotonically (0→27 static wins against
   `ugv_array_opti`; 2→32 against `ugv_array_phys`). Per-microphone quality
   (14 vs 20 dB self-noise) moves almost nothing. **Subject to the §0 caveat
   that this sweep is not independently verified.**
4. **More UGV waypoints do not buy more sampling.** On the large landscape the
   sites × passes product is conserved at ~1070–1080 (45 sites × 23.8 passes,
   90 × 12.0, 180 × 6.0): the lever re-allocates a fixed budget from revisits
   to spatial spread. On the 400 m landscape it **saturates completely** —
   `wx2` and `wx4` are numerically identical because no more sites fit.
5. **Richness recall saturates** (1.000 in 24% of Analysis B rows, and entirely
   by 7 d in the anchor context). Duration-dependent conclusions must be read
   off `source_recall` or `false_absence_rate`, which span their full ranges.

**Two engine defects were found and fixed** (commit `0b08fe7`), both about
recovering an interrupted batch rather than about scientific behaviour:

1. `resolved_manifest.yaml` was written *after* the cell loop, but it is the
   only record `resume` can rebuild the scenario matrix from — so a batch
   killed on its first pass stranded every completed cell with no way to resume
   against them. Now written before the loop. Pinned by a test that injects a
   `KeyboardInterrupt` mid-loop; verified to fail against the old ordering.
2. `forest-acoustics resume` passed no job count, forcing sequential recovery
   of batches originally run in parallel. Now takes `-j`, matching
   `run-experiment`.

---

## 2a. Previous session — the sensitivity programme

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

### 3.0 paper_v1 (all committed)

| path | why |
|---|---|
| `scripts/paper/design.py` | one definition of the programme's factor grids, contexts and seeds, imported by the generator, the validator and the analysis so the three cannot drift |
| `scripts/paper/attrition.py` | the attrition table both the refinement loop and the final analysis read, so they cannot disagree about where a crossover sits |
| `scripts/paper/refine.py` | closed-loop adaptive refinement: bisects measured crossover brackets and writes its own manifests |
| `scripts/paper/labels.py` | internal level -> manuscript label, plus the token-level guard against internal experiment identifiers |
| `scripts/paper/tables.py` | dependency-free CSV + LaTeX emitters |
| `scripts/gen_paper_v1_manifests.py` | writes the 14 base manifests |
| `scripts/validate_paper_v1_manifests.py` | 71 pre-flight checks; run after any manifest edit |
| `scripts/run_paper_v1.sh` | staged execution and per-batch provenance |
| `scripts/check_paper_v1_reproduction.py` | the bit-identity gates against `core_v3` |
| `scripts/analyze_paper_v1.py` | 21 analysis tables and `quality_control.md` |
| `scripts/make_paper_v1_{figures,tables,results_doc}.py` | figures, Tables S1-S10, and the generated results document |
| `scripts/figures/paper_v1/` | 14 figure builders |
| `configs/experiments/paper_*.yaml` | 14 base manifests + 4 generated refinement manifests |
| `analysis/paper_v1/` | 21 data tables, Tables S1-S10, quality control, `label_map.csv` (internal-to-published names), and the three manuscript documents |
| `figures/paper_v1/` | 14 figures x PDF/SVG/PNG plus plotted-value CSVs |

### 3.1 Source changes

| path | change |
|---|---|
| `routing/stratified_policy.py` | `strata_fn`, resolved inside `order()` against the coordinates it receives |
| `simulation/adapters/base.py` | `route_policy_for` supplies that closure instead of a precomputed array |
| `platforms/base.py` | `resolved_policy` applies `platforms.<p>.overrides` |
| `simulation/engine.py` | records `realized_veg_attenuation_db_per_m` |
| `scripts/sensitivity/core.py` | hoisted `classify_equivalent` / `attach_platform_summaries` / `contrast_table`; added `paired_ranking_uncertainty`; fixed the `n_blocks` merge collision |
| `scripts/sensitivity/qc.py` | six new checks (categorical sweeps, monotonic sweeps, UGV-array separation, pooled factors, denominators, failure-vs-infeasibility) |
| `scripts/figures/data.py` | `FigureContext.analysis_dir` |

### 3.2 Earlier sessions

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

Verified on the final tree:

```
python -m pytest -q                              -> 1234 passed  (~6 min)
ruff check src tests scripts                     -> All checks passed
mypy src                                         -> no issues in 99 source files
python scripts/validate_paper_v1_manifests.py    -> 88/88
python scripts/analyze_paper_v1.py               -> 52/52 quality-control checks
python scripts/check_paper_v1_reproduction.py    -> 6/6 bit-identical vs core_v3
python scripts/check_sensitivity_baseline.py     -> bit-identical, 90/90 rows
```

Measured cost on 20 cores / 31 GB: **~5.4-13 core-seconds per replication**,
~1.1-1.3 GB resident per worker including the 30-day cells, so `-j 18` fits.
Analysis D dominates the programme at 43 h for 324 cells; everything else
together is under 12 h.

---

## 6. Known issues

### 6.1 Resolved by paper_v1

| was | now |
|---|---|
| Stratified route policy raised on any routed subset; cost `core_v3` 90 of 324 Analysis-D cells | fixed; 324/324 cells, all three policies complete, 21 tests |
| Analysis C's microphone sweep could not be verified — `realized_sensor_array_size` was null | verified at all five rungs, gain 0.00/3.01/4.50/6.02/9.00 dB |
| `resolved_policy` ignored platform overrides, so a route-policy sweep logged one constant value | fixed; quality control now checks it |
| No realized-attenuation column, so the attenuation sweep was unauditable | added and checked |
| `resolved_manifest.yaml` written after the cell loop, so a batch killed on its first pass was unresumable | written before the loop, pinned by a test |
| `forest-acoustics resume` ran sequentially | takes `-j` |

### 6.2 Still open

- **The occupancy metrics remain worse than a base-rate predictor**, and are
  excluded from every reported result. Unchanged in priority across four
  handoffs and still the largest standing qualification on the model.
- **Static stations receive no deployment disturbance**, an asymmetry in a
  mobile-versus-static comparison.
- **Species richness recall saturates** in 42% of replications. Handled here by
  reporting source recall as co-primary and marking saturated cells, but the
  underlying metric is unchanged.
- **Rate constants are uncalibrated** and landscapes synthetic.
- `--prune-cells` and `--resume` do not compose for re-aggregation.
- Hybrid platform coordination is not built; real imported landscapes are not
  exercised; continuous Sobol indices are not computed.
- **`experiments/runner.py` writes `resolved_manifest.yaml` before the cell loop
  and everything else after it.** That ordering is what makes an interrupted
  batch resumable; a test pins it. Do not move it back.
- The runner drains futures in submission order, so `checkpoint.json` lags
  actual completion. A stalled count usually means one slow early cell, not a
  hang. Cell directories are created when a cell *starts*, so counting them
  overstates progress.

---

## 7. Prioritized next steps

1. **Human review of `analysis/paper_v1/manuscript_implications.md`.** It
   recommends revising an abstract claim — that static and standard UGV
   performance overlap substantially — because the overlap is largely a
   censoring artefact. That is an authors' decision. Nothing below should start
   before it.
2. **Decide the primary metric.** The programme reports species richness recall
   and source recall as co-primary because they disagree. If the manuscript
   wants a single headline metric, the choice needs to be made and justified
   rather than inherited.
3. **Fix the occupancy story** — unchanged in priority across four handoffs.
4. **Consider static deployment disturbance**, the remaining asymmetry in the
   mobile-versus-static comparison.
5. Lower priority: continuous Sobol; real landscapes; remaining budget types;
   hybrid platform.

---

## 8. Exact commands to resume

```bash
cd /home/gdlres/Desktop/CHIRP
git checkout corrective-model-v2          # main is at 866f758

pip install -e '.[dev]'                   # only if the environment is fresh
python -m pytest -q                       # expect 1234 passed
ruff check src tests scripts && mypy src

# --- read the results, no simulation ----------------------------------------
less analysis/paper_v1/results_summary.md          # everything, generated
less analysis/paper_v1/manuscript_implications.md  # what it means per section
less analysis/paper_v1/quality_control.md          # 38/38
open figures/paper_v1/                             # 14 figures + README
open analysis/paper_v1/tables/                     # Tables S1-S10, CSV + LaTeX

# --- rebuild the derived outputs (minutes, no simulation) -------------------
python scripts/analyze_paper_v1.py
python scripts/make_paper_v1_tables.py
python scripts/make_paper_v1_figures.py
python scripts/make_paper_v1_results_doc.py

# --- re-run the programme from scratch (~55 h at -j 18) --------------------
python scripts/gen_paper_v1_manifests.py
python scripts/validate_paper_v1_manifests.py     # gate: 88/88 must pass
bash   scripts/run_paper_v1.sh                    # b c d a e f
python scripts/check_paper_v1_reproduction.py     # gate vs core_v3
python scripts/paper/refine.py --round 1          # then --round 2, until exit 3

# --- the raw batch outputs -------------------------------------------------
# results/ is gitignored; 295 MB archived on a dedicated branch:
git checkout results-paper-v1 -- results/paper_v1
```

**Do not merge `results-paper-v1` into the working branch.** It exists to be
checked out selectively; merging drags 295 MB of derived data into the history
of a branch people read.

**If you change a manifest, run `validate_paper_v1_manifests.py` before any
batch.** The programme's compute saving rests on sweeps borrowing comparators
from a reference manifest by `truth_id`; a manifest edited with its own master
seed or a different replication count produces a disjoint truth set, and the
join then empties silently rather than failing.

Do **not** run `configs/experiments/t*.yaml` (legacy tiers) expecting corrected
behaviour: those are `legacy_v1` and are frozen so `results/program` stays
reproducible.

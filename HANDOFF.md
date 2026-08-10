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

**The `paper_v1` programme is complete.** 18 batches, 1,472 scenario cells,
~48,000 replications, **zero failed cells**, 38 of 38 quality-control checks
passing, ~55 h of simulation. Figures, Tables S1–S10 and the three manuscript
documents are written and committed.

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
| pre-flight | `python scripts/validate_paper_v1_manifests.py` → **71/71** |
| analysis QC | `python scripts/analyze_paper_v1.py` → **38/38** |
| reproduction gates | `python scripts/check_paper_v1_reproduction.py` → 6/6 bit-identical vs `core_v3` |

`results/` is gitignored. Locally: `results/paper_v1/` (295 MB),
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

Deliverables: 21 analysis tables, 14 figures (PDF/SVG/PNG + plotted-value CSV),
Tables S1–S10 (CSV + LaTeX), `results_summary.md`,
`manuscript_implications.md`, `manuscript_insertions.tex`.

Reproduce end to end:

```bash
python scripts/gen_paper_v1_manifests.py
python scripts/validate_paper_v1_manifests.py     # gate: 71/71
bash   scripts/run_paper_v1.sh                    # ~55 h at -j 18
python scripts/check_paper_v1_reproduction.py     # gate vs core_v3
python scripts/paper/refine.py --round 1          # adaptive attrition refinement
python scripts/analyze_paper_v1.py                # tables + quality control
python scripts/make_paper_v1_tables.py
python scripts/make_paper_v1_figures.py
python scripts/make_paper_v1_results_doc.py
```

---

## 1b. Open items

1. **Human review of `manuscript_implications.md`.** It recommends revising an
   abstract claim; that is an authors' decision, not a computational one.
2. **The occupancy metrics remain worse than a base-rate predictor** and are
   excluded from every reported result. Unchanged in priority across four
   handoffs and still the largest standing qualification on the model.
3. **Static stations receive no deployment disturbance**, an asymmetry in a
   mobile-versus-static comparison.
4. **Rate constants are uncalibrated** and landscapes synthetic.
5. `--prune-cells` and `--resume` do not compose for re-aggregation.
6. Hybrid platform coordination is not built; real imported landscapes are not
   exercised; continuous Sobol indices are not computed.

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

### 3.0 core_v3 (current, mostly uncommitted)

| path | why | state |
|---|---|---|
| `configs/experiments/core_v3_base.yaml` + `core_{b,c,d}_*.yaml` | the seven programme manifests | untracked |
| `scripts/gen_core_v3_manifests.py` | writes them | untracked |
| `scripts/run_core_v3.sh` | staged execution + provenance append | untracked |
| `scripts/analyze_core_v3.py` | the four analysis tables and `quality_control.md` | untracked |
| `scripts/make_core_v3_results_doc.py` | renders `results_summary.md`; every number computed, not transcribed | untracked |
| `scripts/make_core_v3_figures.py` + `scripts/figures/core_v3/` | the 6 figure builders | untracked |
| `figures/core_v3/` | 6 figures x PDF/PNG/SVG + plotted-value CSVs + `README.md` | untracked, **not** gitignored |
| `analysis/core_v3/` | data tables, QC, run manifest, results summary | untracked |
| `simulation/adapters/{base,ugv}.py` | supply habitat strata to the route policy (`route_policy_for`) — **the stratified defect lives here** | modified |
| `simulation/adapters/static.py` | report `realized_sensor_array_size`/`_gain_db` | modified |
| `src/forest_acoustics/cli.py` | `resume` takes `-j` | **committed** `0b08fe7` |
| `src/forest_acoustics/experiments/runner.py` | `resolved_manifest.yaml` written before the cell loop | **committed** `0b08fe7` |

### 3.1 Previous session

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

Verified this session:

```
python -m pytest -q                          -> 1213 passed  (5m05s)
ruff check src tests scripts                 -> All checks passed
mypy src                                     -> no issues in 99 source files
python scripts/analyze_core_v3.py            -> 11/13 QC checks passed (2 documented failures)
```

Carried over from the previous session, not re-run:

```
python scripts/validate_sensitivity_manifests.py -> 80/80 checks passed
python scripts/analyze_sensitivity.py        -> 37/37 quality-control checks passed
python scripts/check_sensitivity_baseline.py -> bit-identical, 90/90 rows
```

The `core_v3` QC failures are **expected and documented**, not noise: one is the
90 lost cells (§6.0), the other the unverified array sweep (§6.0b). Treat a
return to 13/13 as the exit condition for both.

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

### 6.0 OPEN — the stratified route-policy defect (blocks Analysis D)

**Status: diagnosed, not fixed. 90 of 324 `core_d_ugv_opportunity` cells fail.**

```
ValueError: strata must have shape (len(x_m),)
  src/forest_acoustics/routing/stratified_policy.py:112
```

`simulation/adapters/ugv.py` builds the route policy **once**, against the full
site layout, so `StratifiedPolicy.strata` has length `layout.n_sites`. The
sortie loop then calls `plan_mission` with a *sublayout* of the remaining sites,
and `platforms/ugv.py::_policy_order` passes coordinates for only the reachable
candidates of that sublayout. As soon as that subset is smaller than the full
layout — a second sortie, or any unreachable site — the shapes disagree.

`open_large × wx1` is the only surviving combination (18 of 108 stratified
cells): there every site is reachable and one sortie covers them all, so the
subset equals the full layout on the only call. The failure is deterministic and
data-dependent — **not** a race, and **not** a code difference between the two
execution passes.

**Fix direction.** Align strata to the coordinates actually handed to
`policy.order`, most robustly by having the stratified policy derive strata from
the `x_m, y_m` it receives rather than caching an array built in a different
index space. Note `tests/unit/test_route_policy_strata.py` is untracked and
looks like in-flight work on exactly this — read it before choosing a direction.

**Recovery is cheap.** Failed cells are never checkpointed, so after the fix:

```bash
forest-acoustics resume results/core_v3/core_d_ugv_opportunity -j 16
```

retries **precisely those 90** and leaves the 234 good cells untouched.
Roughly 8–12 h. Then re-run `analyze_core_v3.py` and
`make_core_v3_results_doc.py`.

### 6.0b OPEN — Analysis C's sweep is unverified

`realized_sensor_array_size` is null for all 160 `core_c_static_mics` cells, so
the QC check that `factor_static_array` reaches the observation model cannot
run. The static adapter gained that reporting at 21:30 on 5 Aug; the batch had
finished at 20:49. `realized_cost` does vary across array levels, consistent
with the sweep applying, but that is indirect. **Analysis C's headline result
rests on it.** Re-running the batch (~41 min) under current code resolves it.

### 6.1 Fixed in the previous session

**Two defects were found by the quality-control checks, both fixed, both now
pinned by tests.** They are recorded because each produced plausible-looking
wrong numbers rather than an error:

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
- **`experiments/runner.py` writes `resolved_manifest.yaml` before the cell
  loop and everything else after it.** That ordering is what makes an
  interrupted batch resumable; there is a test pinning it. Do not move it back.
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

1. **Fix the stratified route policy (§6.0), then resume.** Analysis D's
   route-policy axis is unanalysable until this lands, and it is one of the four
   levers the analysis exists to test. Everything else in D (the coverage /
   replication trade-off, which is the strongest quantitative result in the
   programme) is already complete and unaffected.
2. **Re-run `core_c_static_mics` (§6.0b), ~41 min.** Analysis C's headline
   claim — that the UGV array's edge is microphone count, not mobility — should
   not go into a manuscript resting on an unverified sweep when verifying it
   costs under an hour.
3. **Human review of `analysis/core_v3/results_summary.md`.** In particular
   whether the ceiling on `support_richness_recall` (24% of Analysis B rows at
   1.000) means the primary metric should change for the core comparison.
4. **Fix the occupancy story** — unchanged in priority across three handoffs,
   and still the largest qualification on the corrected results. The occupancy
   metrics remain worse than a base-rate predictor and are excluded from every
   reported result for that reason.
5. **Commit the uncommitted core_v3 work** (§1). It is currently the only copy
   of the programme's configs, analysis scripts and adapter changes.
6. **Consider a second master seed.** All six batches share `20260902`.
   Bootstrap quantifies Monte Carlo error within that seed; seed-to-seed
   stability of the platform ordering has never been tested.
7. Lower priority: static deployment disturbance; continuous Sobol; real
   landscapes; remaining budget types; hybrid platform.

---

## 8. Exact commands to resume

```bash
cd /home/gdlres/Desktop/CHIRP
git checkout corrective-model-v2          # latest work; main is at 866f758

pip install -e '.[dev]'                   # only if the environment is fresh
python -m pytest -q                       # expect 1213 passed
ruff check src tests scripts && mypy src

# --- core_v3 (current programme) --------------------------------------------
less analysis/core_v3/results_summary.md   # results, QC, limitations
less analysis/core_v3/quality_control.md   # 11/13, both failures explained

open  figures/core_v3/                     # 6 figures, PDF/PNG/SVG + README
less  figures/core_v3/README.md             # per-figure notes + completeness warning

python scripts/analyze_core_v3.py          # rebuild tables + QC (minutes)
python scripts/make_core_v3_results_doc.py # re-render results_summary.md
python scripts/make_core_v3_figures.py     # re-render the 6 figures

bash scripts/run_core_v3.sh                # re-run everything (~25 h at -j 16)
bash scripts/run_core_v3.sh b              # one stage: b | c | d

# After fixing the stratified policy — recovers exactly the 90 failed cells:
forest-acoustics resume results/core_v3/core_d_ugv_opportunity -j 16

# --- platform_sensitivity_v1 (previous programme) ---------------------------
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

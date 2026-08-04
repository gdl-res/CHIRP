# Corrected simulation model (v2) and reduced validation program — technical report

**Scope of this document.** This is the complete technical record of the
corrective pass applied to the forest acoustic-monitoring simulator
(`CORRECTIVE_IMPLEMENTATION_PLAN_REVISED.md`, work packages WP0–WP8): what was
wrong with the previous model, what replaced it and why, how the validation
experiments were designed and executed, what they produced, and what remains
uncertain. It is written to be sufficient on its own for (a) evaluating whether
the software does what it claims and (b) extracting a methods and results
account for academic writing.

It is **not** a manuscript and contains no manuscript sections. It also does not
substitute for reading the code: every claim below names the module, function
or test that implements or checks it.

**Status.** WP0–WP8 complete. The full corrected program (WP9, 100 replications)
is deliberately **not run**: the corrective plan gates it behind human review of
the pilot results reported here (Gate 7).

---

## Table of contents

1. [Provenance and reproducibility](#1-provenance-and-reproducibility)
2. [Why the model was changed](#2-why-the-model-was-changed)
3. [The corrected model](#3-the-corrected-model)
4. [Compatibility and versioning](#4-compatibility-and-versioning)
5. [Experimental design](#5-experimental-design)
6. [Results](#6-results)
7. [Defects found by the pilots](#7-defects-found-by-the-pilots)
8. [Limitations and threats to validity](#8-limitations-and-threats-to-validity)
9. [Open decisions requiring review](#9-open-decisions-requiring-review)
10. [Verification inventory](#10-verification-inventory)
11. [Artifact map](#11-artifact-map)

---

## 1. Provenance and reproducibility

### 1.1 Software and environment

| item | value |
|---|---|
| base commit | `866f758` ("Add UGV-focused experiment tiers…") |
| corrective work | uncommitted working tree on `main` |
| Python | 3.13.11 |
| numpy / pandas / pyarrow / pydantic | 2.4.4 / 3.0.1 / 22.0.0 / 2.12.4 |
| machine | 20 logical cores, 31 GB RAM, Linux 6.18.7 |
| test suite | **1159 passed**, ruff clean, mypy clean (99 source files) |

### 1.2 Determinism contract

A run is a pure function of (code, resolved configuration, master seed). Every
output tree carries `manifest.json`, `resolved_config.yaml`,
`software_environment.txt` and a `simulator_version` column.

Randomness is drawn from named, order-independent streams
(`simulation/seeds.py`). The corrected model adds a namespace family whose spawn
key is `(_NAMESPACE_TAG, replication_id, h1, h2)` with `h1,h2` the leading 64
bits of `sha256(namespace)`. Because the derivation depends on the namespace
*string* and not on registration order or position, **adding a stream cannot
perturb an existing one** — a property the previous positional scheme
(`STREAM_NAMES` indexed by position) could not offer, and the reason the
corrected model can introduce per-platform siting, disturbance, sensor,
classifier and traversability streams without invalidating recorded results.

Per-pair detection randomness is *counter-based*
(`simulation/pair_rng.py`): a `(receiver_id, call_index, slot)` triple maps
through a SplitMix64-style finalizer to its own draws. Consequences:

- results do not depend on evaluation order or batch composition;
- pair pruning is **bit-for-bit result-preserving**, so an optimized matcher can
  be checked against a reference matcher by exact array equality rather than by
  a statistical tolerance;
- memory can be bounded by chunking without changing any value.

The mixing constants are frozen; they are part of the reproducibility contract.

### 1.3 Reproducing the pilot

```bash
python scripts/gen_corrected_manifests.py     # regenerate all manifests
bash   scripts/run_corrected_pilots.sh ab     # Stage A smoke + Stage B modules
python scripts/calibrate_budget_caps.py       # derive Stage-C caps from Stage B
bash   scripts/run_corrected_pilots.sh c      # Stage C + comparison
python scripts/compare_corrected.py           # rebuild tables only (no simulation)
```

Measured wall-clock on the machine above: Stage A+B **46 min** (`-j 16`),
Stage C **9 h 37 min** (`-j 16`, T2 at `-j 8`). Stage C's cost is dominated by
T2's 30-day × 2 km × common-regime cells.

---

## 2. Why the model was changed

The previous model (now `science_model_version: "legacy_v1"`, frozen) produced
the recorded `results/priority1` and `results/program` trees. An audit
identified structural problems that no amount of replication could fix, because
they were properties of the generative model rather than of sampling noise. The
four that dominate everything downstream:

**2.1 Platform-specific latent truth.** Each platform built its own site layout
and *then* drew occupancy, sources and calls over that layout. The same master
seed therefore produced a different ecological realization per platform — and,
more seriously, the platform configuration determined **how many animals
existed**. Measured on one scenario (2 km, 7 days, rare regime): legacy call
counts were 20 662 (static), 6 860 (UAV), 3 747 (UGV) — a 5.5× spread caused
entirely by platform configuration. Cross-platform comparison under those
conditions is not a comparison of sampling designs.

**2.2 Site-bound observation.** A call was offered only to the receiver at its
own home site. This suppressed overlapping detection spaces, any effect of
station density, and all multi-receiver geometry — by construction, not by
assumption. Corrected, the same static configuration records **3.41 receivers
per detected call** and 1 036 detections where the site-bound model found 425.

**2.3 Budget labels stronger than the constraints they enforced.**
`equal_cost` priced a "unit" identically for a reusable robot and a single
waypoint visit; `equal_labor` constrained static deployment labour only, so
mobile per-sortie labour — launch, supervision, battery service, recovery — was
free in precisely the budget meant to price it.

**2.4 Inverted approach disturbance.** Approach was represented by moving a
single exponential's onset *earlier*. Since the exponential decays in elapsed
time, an earlier onset left the caller **more** recovered by the start of
recording: a wider approach radius or a slower approach *reduced* suppression.
The model rewarded a platform for approaching slowly from far away.

Further confirmed issues (localization treated as a measured accuracy; UGV route
policy carried but never consumed; ratio-based vertical metrics returning
`inf`; propagation robustness varying only coefficients) are addressed in §3.

---

## 3. The corrected model

Selected by `experiment.science_model_version: "v2"`. Each subsection states the
design choice, its rationale, and where it lives.

### 3.1 Shared latent truth over a platform-independent support

`simulation/truth.py` builds one `LatentTruth` per (non-platform scenario
combination, replication):

```
Y_p = O_p(T, Π_p, Θ_p),   p ∈ {static, uav, ugv}
```

where `T` is the shared truth and `O_p` is platform *p*'s observation operator.
The ecological analysis unit is an `EcologicalSupport` lattice defined by
`experiment.support.spacing_m` (100 m in the pilot), **not** by any platform's
site layout. Pitch is fixed in metres rather than as a cell count so caller
density stays constant as the survey-area factor grows the landscape; otherwise
abundance would vary inversely with area and confound the headline factor.

*Reconstructibility.* Experiment cells run in separate processes, so truth
cannot be shared in memory. `build_latent_truth` is a pure function of the
truth-relevant configuration, master seed and replication id.
`truth_config_digest` hashes an **allowlist** of configuration subtrees, so the
digest cannot accidentally acquire a dependency on a platform, budget or
disturbance setting. Two cells differing only in platform therefore yield the
same `truth_id` and byte-identical truth.

*Immutability.* Every array on a `LatentTruth` is marked read-only. Disturbance
derives a new thinned call set; it cannot mutate the shared baseline.

*Consequence for analysis.* Replication *r* becomes a matched block — same
animals, same places, same call times, sampled three ways — so cross-platform
contrasts are **paired**, differencing out the between-replication ecological
variance that usually dwarfs the between-platform effect.

### 3.2 Multi-receiver observation

Three index spaces are kept distinct (`simulation/history.py`): *support cell*
(where `z_true` lives), *receiver* (a physical sensing position), *interval* (a
receiver × active window).

Every platform's design reduces to `ReceiverIntervals`
(`simulation/receivers.py`): a static station's scheduled occasion, a UAV hover
or landed dwell, and a UGV post-settling recording are all one row. Intervals
carry `is_recording`: a UGV settling with motors off is **present** (it disturbs)
but not **recording** (it cannot detect). This is what lets approach and settling
be real timeline segments rather than a shifted timestamp.

Matching (`simulation/matching.py`) pairs each call with every plausible active
receiver. Two implementations exist and are required to agree exactly:
`match_reference` (exhaustive, auditable) and `match_indexed` (production:
time-sorted, binary-searched windows, vectorized radius test).

*Pruning is a declared model parameter, not an optimization.* Detection
probability is logistic and propagation adds an unbounded Gaussian, so **no
finite radius makes detection impossible**. `acoustics/range.py` therefore
computes a conservative bound under deliberately optimistic assumptions (loudest
guild, quietest noise floor, best sensor, no vegetation), controlled by
`detection_prune_p_epsilon` (0.0 = exact, the pilot default),
`detection_prune_n_sigma` and `max_detection_range_m`.

*The J-axis rule.* `y[s,j,k] = 1` iff some interval targeting sampled cell *j*
in occasion *k* produced a detection classified as species *s*, **regardless of
which cell the animal occupied**. This deliberately admits spatial spillover —
`y = 1` where `z_true = 0` — which is the occupancy inflation the site-bound
model concealed. Mapping detections back onto the true source cell is explicitly
forbidden by the plan (§7.6).

*Cost.* Expected receivers within range of a call is `M_concurrent · π r²/area`
≈ 1 for the pilot's configurations, so pair count scales with **calls**, not
calls × receivers: 43 522 pairs for 27 179 calls. The corrected pipeline is
~100× *faster* than the legacy per-occasion Python loop it replaces.

### 3.3 Disturbance (behavioural) — trajectory state

`disturbance/trajectory.py`. A disturbance state driven by the platform's
realized presence timeline:

```
dD/dt = u(t) − D/τ            λ(t) = λ₀(t) · exp(−D(t))
```

`u` combines `suppression_amplitude`, an operating-mode weight, horizontal and
vertical exposure kernels, and per-guild sensitivity. Linearity gives an exact
superposition over presence segments — no integrator, no timestep, no
discretization to tune:

```
D(t) = Σᵢ uᵢ [ exp(−(t − min(bᵢ,t))/τ) − exp(−(t − aᵢ)/τ) ]
```

Two implementation corrections were needed and are worth recording:

- **`u` carries a 1/τ normalization.** Treated as a rate, the steady state is
  `A·τ`: at `A = 0.5, τ = 300 s` that is `D = 150`, i.e. total silence from any
  nearby platform (a 20 s approach measured `D = 9.7`, 99.99% suppression). With
  the normalization, sustained full exposure drives `D → A` and the retained rate
  to `exp(−A)` independent of τ, so `suppression_amplitude` means "asymptotic
  log-suppression under sustained full exposure" and τ sets only the *shape*.
  The same 20 s approach then gives `D = 0.032`.
- **`1 − exp(−D)` reaches exactly 1.0 in floating point** for `D ≳ 745`.
  Mathematically the model is bounded in `[0,1)`. Total suppression is a
  legitimate outcome; tests assert `≤ 1.0`.

Approach is now a real presence-only segment of length `approach_radius/speed`.
The required directions hold **by construction**: a wider radius both raises `u`
and lengthens the segment; a slower approach lengthens it. One function drives
call thinning, `effective_recording_fraction`, `effective_recording_time_s` and
recovery curves, which removes the *class* of analytic/simulated discrepancy the
legacy diagnostics had (they assumed exposure = 1, ignored the approach offset,
were time-weighted where the realized fraction was call-weighted, and
extrapolated one window across all passes). A 200 000-call Monte Carlo matches
the analytic expectation to within 0.005.

**Behavioural disturbance and acoustic masking are separate mechanisms** and
toggle independently (`disturbance.behavioral_suppression`, `disturbance.masking`).
Note that `disturbance.enabled: false` is a *master* switch that disables both —
see §7.3.

### 3.4 Realized resources and enforced budgets

`platforms/resources.py` prices what the platform actually did (realized
sorties, active time, recorded hours, stations lost); `platforms/budget_v2.py`
reduces effort until the cap holds.

The structural distinction driving the comparison is not numeric: **static
labour scales with the number of sites, mobile labour with the number of
sorties, and a robot's capital is amortized while a recorder's is consumed.**

*Why a scan, not a bisection.* Resource use is **not monotone in effort**.
Cutting a UAV's waypoints shortens a coverage pass, so more passes fit the
calendar window, so the platform may fly *more* sorties and consume *more*
supervision labour. A bisection would land in a local pocket. The scan evaluates
a descending ladder and takes the largest feasible rung — conservative in the
honest direction: it may leave budget unspent, but it cannot report a survey
that exceeds its cap. A platform that cannot fit at any rung is reported
`infeasible` with a reason, never silently over budget.

Budget names say what is held equal: `equal_calendar_time` (no realized cap),
`equal_total_cost`, `equal_human_labor`, `equal_recorded_audio`, plus
`legacy_cost_proxy` / `legacy_static_labor_proxy` naming the old behaviour for
what it was.

**The rate constants are exploratory placeholders**, labelled as such in
`PlatformResourceRatesCfg`. They were chosen so the platforms' structural
economics differ in the documented direction, not calibrated against quotes or
field data. Any result sensitive to their magnitudes is a sensitivity, not a
finding.

### 3.5 Routing and provenance

A common `RoutePolicy` interface returns a visit *order*; endurance truncation
stays with the platform. `RouteCosts` lets one policy serve both platforms: a
UAV flies straight lines (costs derivable from coordinates), a UGV pays
graph-routed cost around obstacles — which can rank two candidates in the
**opposite** order to their straight-line distance. The UGV adapter now
consults the configured policy (`simulation/adapters/ugv.py`), closing the gap
where `route_policy` was carried into provenance but never consumed.

### 3.6 Metrics

*Support-scope versus subset-scope.* Metrics computed over each platform's own
sampled cells are **not comparable across platforms**, because the denominator
is a property of the sampling design. This affects `occupancy_rmse` and, more
sharply, `richness_recall` — whose numerator counts every guild detected
anywhere while its denominator counts only guilds occupying sampled cells, so it
**can exceed 1** (measured maximum 4.0 for a UGV). The comparable replacements
are `support_occupancy_rmse`, `support_richness_recall` and the fixed-grid
`occupancy_map_rmse`. The legacy metrics are unchanged and still reported.

*Vertical structure.* Reported as absolute per-stratum outcomes
(`{ground,understory,mid_canopy,high_canopy}_{richness_recall,false_absence_rate}`)
rather than through a canopy/ground ratio. `vertical_guild_bias` is a difference
of two ratios with zero-denominator fallbacks and returned `−inf` in 0.8% of
corrected UGV replications; one infinity decides a cell mean by itself, so it is
demoted to a diagnostic.

*Localization is a proxy, and named as one.*
`localization_capability_proxy_m = d(source, receiver) / M` with `M` the
microphone count. There is no geometry, aperture, synchronized timing,
SNR-dependent TDOA uncertainty or triangulation covariance: **dividing by M is
an assumption, not a result.** It is excluded from headline platform-selection
claims and best-platform counts (`paired.HEADLINE_EXCLUDED_METRICS`), because
ranking platforms on it would report the premise back as a finding.

*Paired uncertainty.* `experiments/paired.py` reports, per contrast, the mean
paired difference, a percentile bootstrap interval, probability-best over
matched blocks (ties split evenly), and an explicit practical-equivalence
verdict against a stated threshold. A cell where two platforms are
indistinguishable is reported as such rather than awarded to whichever won by
0.3%.

### 3.7 Alternative propagation structure

Received level is decomposed as

```
received = source_level − spreading − atmospheric − vegetation + ε,  ε ~ N(0, σ²)
```

with detection `p = sigmoid(β₀ + β₁·SNR)`. `acoustics/attenuation.py` provides
two genuinely different vegetation-path formulations, selected by
`acoustics.vegetation_path_model`:

- `midpoint_canopy_attenuation` — cover sampled at the path midpoint;
- `path_integrated_vegetation` — cover averaged over quadrature points along the
  path (`path_sample_spacing_m`, capped at `path_max_samples`).

They agree exactly on a homogeneous landscape and diverge as cover becomes
spatially structured, which is what makes swapping them a structural check
rather than a coefficient perturbation. **Both are identical when
`veg_attenuation_db_per_m = 0`** — see §7.6.

---

## 4. Compatibility and versioning

`science_model_version: "legacy_v1"` is the default and is **frozen**: it must
not gain new behaviour. It was re-verified bit-identical after each work package
(20 662 / 6 860 / 3 747 calls and 425 / 41 / 39 detections on the reference
probe, unchanged from the WP0 baseline). `results/priority1` and
`results/program` are untouched and remain reproducible.

New configuration is additive with behaviour-preserving defaults:
`disturbance.model` defaults to `legacy_impulse`;
`GuildCfg.disturbance_sensitivity` defaults to 1.0; corrected budgets and
`experiment.support` are ignored by the legacy path. Legacy column meanings are
unchanged; corrected outputs add `science_model_version`, `truth_id`,
`comparison_group_id`, realized-resource columns, source/receiver identities and
the support-scope metrics.

---

## 5. Experimental design

### 5.1 Structure

Three stages, per the plan's reduced validation program (§17).

| stage | manifest(s) | cells | reps | purpose |
|---|---|---|---|---|
| A smoke | `corrected_a_smoke` | 3 | 2 | pipeline runs end to end, deterministically |
| B modules | `corrected_b_modules` | 288 | 10 | every corrected module exercised across regimes |
| C / T1 | `corrected_c_t1` + `legacyref_c_t1` | 144 | 30 | core platform comparison |
| C / T2 | `corrected_c_t2` + `legacyref_c_t2` | 18 | 50 | duration crossover with static attrition |
| C / T5 | `corrected_c_t5` + `legacyref_c_t5` | 48 | 30 | UGV terrain sensitivity |
| C / T6 | `corrected_c_t6` + `legacyref_c_t6` | 32 | 30 | UGV payload ablation (array vs dwell) |
| C / prop. | `corrected_c_propagation` + `legacyref_c_propagation` | 12 | 30 | structural propagation robustness |

Manifests are generated by `scripts/gen_corrected_manifests.py`, so the factor
grids are code, not hand-edited YAML.

### 5.2 Why the legacy runs were re-executed

The plan asks for "legacy winner vs corrected winner". The recorded legacy tiers
in `results/program` are **not** a valid control: legacy T1 held traversability
at medium while the corrected T1 subset varies it, and the budget levels are the
legacy proxies at different cell counts. Each Stage-C grid was therefore re-run
under `legacy_v1` at *identical* factor settings
(`corrected_legacy_base.yaml`), so a winner change is attributable to the model
rather than to the scenario. `results/program` was not modified.

### 5.3 Factor levels

| factor | levels |
|---|---|
| platform | static, uav, ugv, ugv_array (T5/T6) |
| area | small (400 m), large (2000 m) |
| traversability | high (int. 3.0 / thr. 0.40 / obs. 0.05), medium (2.4/0.47/0.08), low (1.8/0.55/0.12) |
| community | balanced (12 guilds, 4 strata), cryptic (premium-sensor-only guilds) |
| temporal | common, rare |
| sensor | equal (common reference mic; UGV payload gain zeroed), payload |
| budget | equal_calendar_time, equal_total_cost, equal_human_labor |
| duration | d1 (86 400 s), d7, d30 |
| attrition | none (0.0/day), mod (0.3), high (0.5) |
| disturbance | none, corrected, no_masking |
| propagation | midpoint, path_integrated |

Base scenario: 400 m landscape at 20 m resolution, one day, support pitch 100 m,
`stochastic_sd_db = 2`, `area_ref_width_m = 400`, master seeds 20260810–20260816
by manifest.

### 5.4 The disturbance factor, defined carefully

- **`none`** — masking **on**, `suppression_amplitude = 0`. This is what the
  legacy program actually ran, and is the Stage-C baseline. It is *not*
  `disturbance.enabled: false`, which would also silence platform self-noise
  (§7.3).
- **`corrected`** — trajectory-state model, `A = 0.7` (sustained full exposure
  retains `exp(−0.7) ≈ 0.5`), `radius_m = 100`, `approach_radius_m = 200`,
  `τ = 600 s`, `vertical_scale_m = 20`. **Exploratory values.**
- **`no_masking`** — behavioural disturbance on, masking off; present so the
  pilot itself demonstrates the two mechanisms separating.

Stage C holds disturbance at `none`, which keeps the corrected-vs-legacy
contrast about the model rather than about self-noise; the disturbance model's
effect is carried by Stage B.

### 5.5 Budget cap calibration

`equal_total_cost` and `equal_human_labor` are hard caps on realized resources.
A cap no platform reaches constrains nothing. The schema defaults
(`max_cost = 12000`, `max_labor_h = 40`) were never approached at pilot scale —
Stage B's largest realized use was 3 574 and 43 h — so `equal_total_cost` was
completely inert and `equal_human_labor` bound only a few static cells.

Caps for Stage C were therefore derived from Stage B's own native (uncapped)
realized distributions via `scripts/calibrate_budget_caps.py`, taking the median
across platforms so at least one platform must cut effort and at least one need
not:

| | static | uav | ugv | cap set | cuts | fits natively |
|---|---|---|---|---|---|---|
| cost (median) | 2858 | 1338 | 2218 | **2200** | static, ugv | uav |
| labour h (median) | 22.5 | 20.7 | 10.8 | **19** | static, uav | ugv |
| audio h (median) | 96.0 | 11.0 | 17.3 | 15 (unused) | static, ugv | uav |

The two budgets order the platforms **differently** — the UAV is cheap in money
and expensive in pilot hours, the UGV the reverse — which is what keeps them
from being the same comparison twice. This calibrates the *caps* (a scenario
choice, recorded with provenance in `corrected_base.yaml`); it does not change
the underlying rate constants.

Feasibility was spot-checked before the run: both budgets × 3 platforms ×
small/large all completed with utilisation 0.55–1.00.

### 5.6 Analysis

`scripts/compare_corrected.py` produces, per cell × metric: legacy winner,
corrected winner, paired effect (winner vs runner-up), bootstrap CI,
probability-best, practical-equivalence verdict, infeasibility shares, and a
`reason_for_change` diagnostic naming the platform whose metric moved most
between models.

Two asymmetries are deliberate: the corrected winner is a **paired** contrast
over matched blocks; the legacy winner is a comparison of **cell means**, which
is all the legacy model supports (its platforms observed independent
realizations). Non-finite values are dropped *before* averaging.

Practical-equivalence thresholds (explicit judgements, not derived): 0.02 for
recall/probability metrics, 0.01 for RMSE metrics.

---

## 6. Results

All numbers below come from `results/corrected_v2/`; per-cell tables are in
`analysis/*.parquet`.

### 6.1 Stage A — smoke and matcher equivalence

3 cells × 2 replications, 400 m, one day, shared truth, no behavioural
disturbance, equal sensors, deterministic propagation (`stochastic_sd_db = 0`).

- All platforms complete; one `truth_id` per replication is shared across
  platforms (static/uav/ugv all report `68e08a6e1483a691` at replication 0).
- Rerun reproduces `replication_metrics.parquet` exactly.
- **Reference-matcher agreement at the pilot configuration**: every cell and
  replication re-run with `use_reference_matcher=True` gives identical
  detections, identical `y`, identical `p_detect` — static 8011/6973 detections
  over 37 744/44 112 pairs, uav 818/779, ugv 1555/1044.

### 6.2 Stage B — module matrix (288 cells × 10 reps, 0 failures)

**The two disturbance mechanisms separate cleanly.** Mean detections:

| platform | `none` (masking only) | `no_masking` (behavioural only) | `corrected` (both) |
|---|---|---|---|
| static | 8598 | 8598 | 8598 |
| uav | 148 | 857 | 121 |
| ugv | 1988 | 1994 | 1927 |

Platform self-noise costs the UAV ~86% of its detections; behavioural
suppression a further ~18%. For the UGV the behavioural term is ~3% and masking
~0%. The static network is untouched by either. `suppressed_call_fraction` is
0.035 (uav), 0.019 (ugv), 0.000 (static) — the behavioural channel is the
smaller one at these exploratory amplitudes, which is exactly why the two must
not be toggled together.

**Realized resources** (native, uncapped): see §5.5. `realized_recorded_audio_h`
became non-zero only after the WP8 fix in §7.4.

**`richness_recall` reached 4.0** for a UGV against a maximum of 1.0 for
`support_richness_recall` — the subset-scope defect at full scale.

### 6.3 Stage C — corrected model, platform means

Completed replications only. `support_richness_recall` (SRR, higher better),
`rare_species_detection_probability` (RARE, higher), `occupancy_map_rmse` (OMR,
lower), `false_absence_rate` (FAR, lower), `source_recall` (SR, higher).

| tier | platform | SRR | RARE | OMR | FAR | SR |
|---|---|---|---|---|---|---|
| **T1** | static | 0.835 | 0.797 | 0.456 | 0.195 | 0.572 |
| | uav | 0.583 | 0.473 | **0.395** | 0.729 | 0.216 |
| | ugv | 0.739 | 0.697 | 0.436 | 0.371 | 0.428 |
| **T2** | static | 0.966 | 0.939 | 0.522 | 0.111 | 0.388 |
| | uav | 0.806 | 0.753 | **0.447** | 0.673 | 0.123 |
| | ugv | 0.964 | **0.969** | 0.557 | **0.024** | 0.420 |
| **T5** | static | 0.727 | 0.830 | 0.450 | 0.489 | 0.129 |
| | uav | 0.522 | 0.444 | **0.403** | 0.907 | 0.023 |
| | ugv | 0.752 | 0.869 | 0.463 | 0.585 | 0.238 |
| | ugv_array | **0.871** | **0.987** | 0.515 | 0.463 | **0.487** |
| **T6** | static | 0.806 | 0.911 | 0.473 | 0.331 | 0.332 |
| | uav | 0.572 | 0.567 | **0.417** | 0.866 | 0.050 |
| | ugv | 0.856 | 0.961 | 0.467 | 0.429 | 0.459 |
| | ugv_array | **0.902** | **0.972** | 0.493 | 0.382 | **0.568** |

**T2 — the duration crossover.** With static attrition at 0.5/day, the static
network degrades with survey length while the UGV does not:

| duration | static SRR | uav SRR | ugv SRR | static RARE | uav RARE | ugv RARE |
|---|---|---|---|---|---|---|
| d1 | 0.994 | 0.767 | 0.970 | 0.997 | 0.713 | 0.972 |
| d7 | 0.967 | 0.825 | 0.960 | 0.973 | 0.757 | 0.969 |
| d30 | 0.938 | 0.826 | 0.963 | 0.847 | 0.790 | **0.965** |

At 30 days the UGV overtakes static on rare-species detection (0.965 vs 0.847) —
a redeployable platform outlasts an attriting fixed network.

**T6 — the UGV's two advantages are separable.** Under `sensor: equal` the
`ugv` and `ugv_array` are *identical* (SRR 0.840, RARE 0.944), confirming the
array advantage is entirely sensor-borne; under `payload` they diverge (0.872 vs
0.965; 0.978 vs 1.000). Both UGV variants beat static (0.806) even at equal
sensors, so the mobility/dwell advantage is real and independent of payload.

**T5 — terrain.** UGV `support_richness_recall` falls 0.805 → 0.636 from high to
low traversability while the UAV is *exactly* invariant (0.522 at every level),
as a platform that flies over obstacles must be.

**Infeasibility is reported, not hidden.** 34 corrected replications reported
`infeasible`, all UGV: 24 because the base could not be placed on the
traversability graph, 10 because no candidate site was reachable. Legacy runs
report zero — the legacy model recorded a one-site "survey" at the base cell
instead, an artifact of lattice alignment rather than a real sample.

### 6.4 Corrected versus legacy

234 headline cell × metric contrasts have a counterpart in both models (the
support-scope and per-stratum metrics exist only in v2).

**The corrected model changes the winner in 100 of 234 contrasts (42.7%).**

| metric | contrasts | winner changed |
|---|---|---|
| `occupancy_map_rmse` | 78 | **86%** |
| `rare_species_detection_probability` | 78 | 22% |
| `false_absence_rate` | 78 | 21% |

Most common flips: `occupancy_map_rmse` static → uav (34 T1 cells, plus 3 T2,
1 T5, 2 propagation); `occupancy_map_rmse` ugv → uav (7 T5, 1 T6);
`false_absence_rate` ugv_array → static (6 T5, 6 T6);
`rare_species_detection_probability` static → ugv_array (6 T5).

Corrected headline winners across all 780 contrasts: static 470, uav 149,
ugv_array 129, ugv 32. The corrected model does **not** overturn the legacy
conclusion that no platform dominates and static holds the broad easy envelope;
it moves a specific, interpretable class of cells.

**180 of 780 corrected contrasts (23%) are practical ties** — margins the legacy
analysis would have awarded outright. This is the paired design working: with a
shared truth, a small margin can be shown to be indistinguishable rather than
merely small.

**Effect sizes and where they concentrate.** For `occupancy_map_rmse` in T1 the
mean |paired effect| is 0.040 (IQR 0.011–0.069), but it is strongly structured:
large-area **low**-traversability cells show effects of 0.06–0.08 with
probability-best 0.87–0.97, while **high**-traversability cells show 0.001–0.010
and are frequently ties with probability-best 0.43–0.50. A mean-based winner
with probability-best below 0.5 means the platform wins on average while losing
in most individual blocks — such cells should be read as ties, and the tie
column marks them.

### 6.5 Structural propagation robustness

Within the corrected model, swapping `midpoint_canopy_attenuation` for
`path_integrated_vegetation` at 0.02 dB/m leaves the winner **unchanged in every
cell** of the subset for `support_richness_recall`,
`rare_species_detection_probability` and `occupancy_map_rmse`. The
path-integrated model is systematically harsher in absolute terms (static
detections 13 126 → 12 700 at 0.02 dB/m; 4 904 → 4 578 at 0.1 dB/m) but does not
reorder platforms. Gate 6's ranking-stability requirement is met at that
attenuation.

---

## 7. Defects found by the pilots

Six defects were found by running the validation program. Four would have
silently biased the comparison rather than failing loudly, which is the argument
for running a pilot at all.

### 7.1 Quadratic memory in nearest-site attribution

`EcologicalSupport.site_index_at` built a dense (positions × support-cells)
distance matrix: **21.4 GiB in one allocation** for the plan's own T2 30-day
2 km cells (7.17M calls × 400 cells), OOM-killed at ~30 GB. Fixed by batching
(`records._SITE_INDEX_CHUNK`); results are unchanged by construction and that
independence is pinned by `test_site_index_at_is_independent_of_the_chunk_size`.
Peak RSS 1.6 GB, ~33 s/replication. Operational consequence: T2 runs at `-j 8`.

### 7.2 `richness_recall` not comparable across platforms

Reported values **above 1** (uav 1.10, ugv up to 4.0). Numerator landscape-scope,
denominator subset-scope; the platform visiting fewest cells gets the largest
ratio. Added `support_richness_recall` (§3.6); legacy metric untouched.

### 7.3 The "no disturbance" baseline also silenced platform self-noise

`disturbance.enabled: false` is a master switch that gates masking as well
(`cfg.disturbance.enabled and cfg.disturbance.masking` in the adapters). The
first Stage-B run measured UAV detections of 938 with the switch off versus 121
with it on — an ~8× swing — while `suppressed_call_fraction` was only 0.035.
Read naively that looks like devastating behavioural disturbance; it was almost
entirely rotor noise being deleted from the baseline. Had Stage C run that way,
every subset would have compared platforms with the UAV's self-noise removed and
the legacy reference would not have matched what the legacy program ran. The
baseline was redefined as §5.4's `none`.

### 7.4 Mobile platforms were not billed for time spent recording

`plan_within_budget` prices a plan from `PlatformPlan.operational`, but
`nominal_recording_time_s` was added by `survey_v2` *after* pricing. The UAV was
charged 0.62 h of active time against 11 h of recording (realized labour 9.6 h;
22.5 h once corrected), and `realized_recorded_audio_h` was identically **0.0
for every platform and cell**, so `equal_recorded_audio` could never bind. The
resource model's own specification says recording time counts ("a hovering UAV
is still flying, and a supervising pilot is still present"), so this was a
wiring defect. Fixed on `PlatformPlan.__post_init__`; pinned by two tests; an
audio cap now binds (utilisation 0.7–0.8).

### 7.5 `support_richness_recall` crashed on a platform that sampled nothing

12 of 144 T1 cells failed with a zero-size reduction — all UGV, large + low
traversability, where the platform reaches no site and `y` has a zero-length
site axis. Now scores `0.0` (an outcome, not missing data), matching
`stratum_guild_metrics`. The runner captured all 12 with tracebacks and
completed the other 132, which is the specified failure behaviour.

### 7.6 The propagation subset was vacuous

The base config leaves `veg_attenuation_db_per_m` at **0.0** (as the legacy
program did), so the canopy-cover term is multiplied by zero and the two
vegetation path formulations are identical by construction — the first subset
returned `p_detect` agreeing to 12 significant figures. A structural check that
could not fail. The subset now runs at 0.02 dB/m (a level already defined in
`configs/experiments/priority5_robustness.yaml`).

---

## 8. Limitations and threats to validity

Ordered by how much they qualify the results.

### 8.1 The occupancy metrics are worse than a trivial baseline

This qualifies the single largest reported effect. In a representative T1 cell
the true occupancy rate is 0.478, so a **constant predictor at the base rate has
RMSE 0.500**. The fitted models achieve:

| platform | `support_occupancy_rmse` (T1) |
|---|---|
| static | 0.618 |
| uav | 0.567 |
| ugv | 0.605 |

**Every platform is worse than predicting the base rate everywhere.** The
occupancy-mapping metric that drives 86% of the winner changes is therefore not
measuring successful mapping; the UAV "wins" it by being least-bad, and a
platform with fewer detections regressing toward an uninformative prediction can
score better than one with more. The static → uav flips in §6.4 must not be read
as "the UAV maps occupancy better" without first fixing the estimator or
replacing the metric. This is the highest-priority open item.

### 8.2 Propagation runs with no vegetation or atmospheric attenuation

All subsets except the propagation one use `veg_attenuation_db_per_m = 0.0` and
`air_absorption_db_per_m = 0.0`; propagation is pure spherical spreading. This
is inherited from the existing defaults (the legacy program ran the same way)
and was kept low at the project owner's direction on 2026-08-04.

**The setting is not neutral between platforms.** Measured on one shared truth,
3 replications, 2 km landscape — detections retained relative to `veg = 0`:

| | 0.02 dB/m | 0.1 dB/m |
|---|---|---|
| static | 0.55 | 0.22 |
| uav | 0.69 | **0.37** |
| ugv | 0.47 | **0.15** |

Attenuation costs the **UGV most and the UAV least**, because a ground vehicle's
source–receiver paths run under full canopy and a UAV's do not; altitude is a
propagation advantage that only exists once vegetation attenuates anything. On
headline richness the direction is the same but muted (static holds 1.00; ugv
0.94 → 0.83; uav 0.78 → 0.75).

Consequences: (a) `veg = 0` is the most UGV-favourable and least UAV-favourable
setting available in the model, and any UGV-favourable result here must be
reported with that assumption; (b) the corrected model's shifts toward the UAV
occur *despite* this, so they are conservative in the UAV's direction.

### 8.3 Exploratory constants

The resource rates (`PlatformResourceRatesCfg`), the budget caps (§5.5), the
disturbance amplitude/radii/τ (§5.4) and the mode-exposure weights are plausible
orderings chosen to make the structural economics differ in the documented
direction. **None is calibrated against quotes, field measurements or
literature.** Every result sensitive to their magnitudes is a sensitivity, not a
finding.

### 8.4 Static stations are never disturbed

The corrected static adapter models no deployment disturbance, though CLAUDE.md
specifies a one-time deployment disturbance for static stations. Small at the
amplitudes used, but it is an asymmetry in a mobile-versus-static comparison and
should be stated rather than assumed negligible.

### 8.5 Metric coverage and saturation

`support_richness_recall` saturates at 1.0 in easy configurations (all Stage-A
cells), so it discriminates only in the harder regimes. The cryptic community and
rare temporal regime exist to break that saturation and do so in T5/T6.
`localization_capability_proxy_m` is excluded from headline claims by
construction (§3.6). `vertical_guild_bias` is `−inf`-prone and demoted.

### 8.6 Design coverage not exercised

- Only priorities 1 (core comparison) and parts of 2/3/5 are covered; the plan's
  within-platform survey-design priority is untouched.
- Continuous-parameter Sobol indices were not computed; sensitivity here is
  factorial.
- No real (imported DEM/raster) landscapes were used.
- Classifier error is available but not varied in the pilot (perfect classifier).
- Animal movement is present in the truth but was not varied as a factor here.
- `equal_recorded_audio` and `equal_sensor_hours` are implemented/partially
  implemented but not used in any Stage-C manifest.
- Hybrid platform coordination is not built.

### 8.7 Statistical scope

30–50 replications per cell is a pilot, not the 100 the full program calls for.
Bootstrap intervals are percentile intervals on paired differences with no
multiplicity correction across the 780 contrasts; with ~5% nominal error rates
some flips will be noise. The practical-equivalence thresholds are judgements
(§5.6) and every "tie" verdict depends on them.

---

## 9. Open decisions requiring review

These are the questions the pilot exists to put in front of a human reviewer
before the full corrected program (WP9) runs.

1. **The occupancy estimator or the occupancy metric must change** (§8.1). As it
   stands the metric that produces the largest corrected-vs-legacy effect cannot
   support a claim about mapping quality.
2. **Propagation assumption** (§8.2): keep `veg = 0` for comparability with the
   legacy program, or enable attenuation and accept that the corrected and
   legacy programs then differ in physics as well as in model.
3. **Headline metric set**: is `support_richness_recall` the right primary
   richness measure, and is demoting `richness_recall`, `occupancy_rmse` and
   `vertical_guild_bias` to diagnostics correct?
4. **Practical-equivalence thresholds** (0.02 / 0.01): defensible, or should they
   be derived from a stated effect size of interest?
5. **Exploratory constants** (§8.3): acceptable for a pilot, and which need
   calibration before any published claim?
6. **Budget caps** (§5.5): accept the Stage-B-derived values, or set them from an
   external cost model?
7. **Static deployment disturbance** (§8.4): model it, or document the asymmetry?

WP9, once approved, would run the corrected T1–T6 at 100 replications, rebuild
the analysis and report, and preserve the legacy outputs.

---

## 10. Verification inventory

**Suite: 1159 tests, ruff clean, mypy clean.** Gate-relevant coverage:

| gate | property | where |
|---|---|---|
| 0 | legacy path bit-identical after every change | re-verified per WP (20 662/6 860/3 747 calls; 425/41/39 detections) |
| 1 | one `truth_id` per comparison group; identical realized truth; truth digest cannot depend on platform/budget/disturbance | `tests/integration/test_paired_truth.py`, `tests/unit/test_truth.py` |
| 2 | reference and indexed matchers agree by exact equality, pruned and unpruned; inactive receivers never detect | `tests/unit/test_matching.py`, `tests/integration/test_survey_v2.py` |
| 3 | approach cannot weaken suppression (UAV and UGV); slower approach cannot reduce exposure; zero amplitude is the identity; masking and behaviour toggle independently; analytic = Monte Carlo to 0.005; legacy inversion pinned | `tests/verification/test_disturbance_v2_limits.py`, `tests/unit/test_trajectory*.py` |
| 4 | realized use ≤ cap or explicitly infeasible, every platform × capped budget; tight cap reduces effort; plan priced for recording time; mobile active time includes recording | `tests/integration/test_budget_v2.py` |
| 5 | paired differences, probability-best, equivalence; headline exclusions | `tests/unit/test_paired.py` |
| 6 | path-integrated propagation limiting behaviour | `tests/verification/test_path_integrated_propagation.py` |
| — | chunking independence (memory fixes) | `tests/unit/test_truth.py`, `tests/unit/test_matching.py` |
| — | zero-site platform scores 0.0, does not crash | `tests/unit/test_history_v2.py` |
| — | determinism; parallel == sequential | `tests/integration/test_priority1_build.py` |

---

## 11. Artifact map

```
docs/corrected_model_report.md          this document
CORRECTIVE_IMPLEMENTATION_PLAN_REVISED.md   the specification being implemented

configs/experiments/
  corrected_base.yaml                   v2 base (support pitch, calibrated caps)
  corrected_legacy_base.yaml            legacy_v1 base, same scenario
  corrected_a_smoke.yaml                Stage A
  corrected_b_modules.yaml              Stage B
  corrected_c_{t1,t2,t5,t6,propagation}.yaml    Stage C, corrected
  legacyref_c_{t1,t2,t5,t6,propagation}.yaml    Stage C, legacy reference

scripts/
  gen_corrected_manifests.py            regenerates every manifest above
  run_corrected_pilots.sh [ab|c|all]    executes the program
  calibrate_budget_caps.py              derives Stage-C caps from Stage B
  compare_corrected.py                  builds the comparison tables + README

src/forest_acoustics/
  simulation/truth.py                   shared latent truth, support, truth_id
  simulation/receivers.py               ReceiverIntervals per platform
  simulation/matching.py                reference + indexed pair matchers
  simulation/history.py                 J-axis rule, support/stratum metrics
  simulation/pair_rng.py                counter-based per-pair draws
  simulation/survey_v2.py               corrected per-replication pipeline
  simulation/adapters/                  platform adapters (plan/disturb)
  disturbance/trajectory.py             corrected disturbance state
  platforms/resources.py                realized cost/labour/audio
  platforms/budget_v2.py                effort scan under a hard cap
  acoustics/range.py                    conservative prune radius
  acoustics/attenuation.py              both vegetation path models
  experiments/paired.py                 paired contrasts, probability-best

results/corrected_v2/
  baseline_audit.md                     WP0 frozen baseline
  wp2_notes.md, wp3_notes.md            multi-receiver / disturbance findings
  wp8_notes.md                          pilot findings (superseded by this doc)
  README.md                             generated per-tier comparison summary
  analysis/*_comparison.parquet         per cell × metric comparison table
  analysis/*_platform_shift.parquet     per-platform legacy→corrected shift
  {corrected,legacyref}_*/              per-run standard output trees
```

Standard per-run outputs: `manifest.json`, `resolved_config.yaml`,
`software_environment.txt`, `scenario_table.parquet`,
`replication_metrics.parquet`, `aggregated_metrics.parquet`,
`platform_comparison.parquet`, `failures.parquet`, `cells/`, `logs/`.

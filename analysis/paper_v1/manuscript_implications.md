# Manuscript implications — paper_v1

What the final programme means for each section of *"On Which Platform Should
an Acoustic Sensor Be Deployed? Comparing Static, Aerial, and Ground-Robotic
Forest Surveys"*.

Written by hand, because deciding what a result *means* for a paper is a
judgement, not a computation. Every numeric claim below traces to a named table
in `analysis/paper_v1/data/`; the factual record is `results_summary.md`.

**Nothing here has been applied to the manuscript.** These are recommendations
for the authors to accept, adapt or reject.

---

## The one finding that should change the paper

The draft reports that **static and standard UGV performance overlap
substantially**. That claim survives on species richness recall and does not
survive on source recall.

| Static vs UGV | Static | UGV | Practically equivalent |
|---|---|---|---|
| Species richness recall (42.1% of replications at ceiling) | 28 | 16 | **37** |
| Source recall (7.8% at ceiling) | **49** | 25 | **7** |

Source: `core_comparison.csv`, `metric_saturation.csv`.

The mechanism is not subtle. Species richness recall is bounded above by 1 and
sits at that bound in 42% of replications. A paired difference between two
platforms that both saturate is necessarily near zero, so a ±0.02 tolerance
classifies the cell as "practically equivalent" for a reason that has nothing
to do with the platforms. Source recall spans its range, and there the ties
mostly disappear and the static network wins substantially more often.

The same applies to the array contrast: `UGV vs UGV array` is 44/37 equivalent
on richness recall and **76 array / 5 equivalent** on source recall.

**Recommendation.** Report both metrics as co-primary. Where they disagree,
prefer the uncensored one and say why. Do not present the overlap as a property
of the platforms without stating the metric it depends on.

---

## ABSTRACT

### Claims supported

- UAVs are strongly disadvantaged relative to ground platforms. Robust: the UAV
  loses to the UGV in 80 of 81 cells on richness recall and 78 of 81 on source
  recall, at every attenuation and every survey window.
- Platform ordering changes little across vegetation attenuation from 0 to
  0.05 dB/m. Supported on both primary metrics.
- Increasing UGV waypoints reallocates a finite sampling opportunity rather
  than increasing it. Supported and now quantified: sites × passes is conserved
  at ~1070–1080 on the large landscape.

### Claims needing revision

- **"Static and standard UGV performance overlap substantially."** Rewrite to
  name the metric, or drop. See above.
- **"The array-equipped UGV often improves further."** True but understated on
  the uncensored metric, where it wins 76 of 81 rather than 44.
- **"The UGV-array advantage may largely be a microphone-count effect."**
  Directionally supported, but "largely" is doing real work: matching four
  microphones does not reliably close the gap (§Analysis C below). Suggest
  "predominantly a microphone-count effect, though matching four microphones
  does not eliminate it".

### Claims to remove

- Any statement implying a single best platform across scenarios. Pairwise
  preferences are not transitive and this programme never computes a
  four-platform winner. If the abstract needs an overall statement, it must be
  scoped to a named pairwise comparison.

---

## METHODS

Required additions, in rough order of importance:

1. **Metric definition.** State that richness recall is computed against the
   species present anywhere in the shared support grid — bounded in [0,1] and
   comparable across platforms. The repository also carries a
   platform-relative variant that can exceed 1; it is excluded from every
   platform claim and should not be described in the paper as though it were
   the same quantity. The phrase "support-weighted" should not be used: the
   denominator is the support grid, and nothing is weighted.

2. **Pairing and bootstrap.** Platforms observe the same latent truth within
   each scenario-replication block. Intervals are 2,000-resample percentile
   bootstraps over matched truth blocks — a draw takes or leaves a whole block,
   never an individual platform row.

3. **The equivalence band is an effect-size tolerance**, not a test of
   statistical equivalence, and should never be described as one. State the
   0.02 value, and cite the sensitivity analysis (Table S9, Figure S7).

4. **Estimation, not testing.** The programme reports ~12,400 paired
   differences with intervals and performs no null-hypothesis tests. Say so
   explicitly, so a reader does not assume family-wise error was controlled or
   wonder why it was not.

5. **Feasibility.** Operational infeasibility and computational failure are
   distinct and never pooled; a software failure leaves the feasibility
   denominator, an undeployable platform stays in it.

6. **Analysis C is a capability comparison at equal hardware.** Microphones are
   unpriced in the cost model, which charges for stations and waypoints. This
   belongs in the Methods *and* in Figure 3's caption, not only one of them.

7. **Route policy.** Habitat-stratified routing interleaves habitat classes
   within each sortie over the remaining reachable sites, so it is
   sequential-greedy rather than globally balanced.

---

## RESULTS — suggested hierarchy

1. **The UAV is dominated by both ground platforms**, in every context,
   attenuation and window tested. This is the most robust result in the
   programme and holds on both primary metrics.
2. **Static versus UGV depends on survey duration and on the metric.** Static
   leads at 1 day everywhere; by 30 days the UGV leads in most contexts. On the
   uncensored metric the static network's advantage at short windows is larger
   than the draft reports.
3. **The UGV array's advantage is predominantly microphone count.** Walking the
   static network up the same ladder narrows the gap substantially — but not
   reliably to equivalence within four microphones.
4. **More UGV waypoints redistribute sampling rather than adding it**, and the
   lever saturates entirely once the site set is exhausted.
5. **Station attrition reverses the ordering only over long surveys.** No
   crossover exists at 1 day at any level tested up to 0.5/day.
6. Supporting: feasibility, tolerance sensitivity, seed stability.

---

## DISCUSSION

### Interpretations supported

- Persistent temporal coverage is what makes static networks competitive at
  short windows; mobile revisit economics take over as the window lengthens.
- Sensing hardware, not mobility, explains most of the array's advantage. This
  is a design implication: a cheaper static network with more microphones
  recovers much of what an array-equipped robot buys.
- Spatial coverage and temporal replication trade against each other at a fixed
  total, so "visit more sites" is not free and should not be presented as a
  pure gain.

### Interpretations weakened

- **That static and UGV are broadly interchangeable.** Weakened substantially;
  it holds mainly where the metric is saturated.
- **That matching microphone count neutralises the array.** It narrows the gap
  but does not close it within the tested ladder.

### Interpretations contradicted

- **Any implication that habitat-stratified routing is straightforwardly
  better.** It visits the same sites as coverage routing but travels ~2.4x
  further. Its cost is travel, not coverage. It was pre-registered that it
  would route *worse* than coverage; it does travel further, but it is
  **cheaper than random routing**, which the pre-registration did not
  anticipate. Report as a partial contradiction of the prediction.

### New material the discussion should carry

- Metric censoring as a methodological caution for the field: recall-type
  metrics saturate in easy scenarios, and a tolerance rule applied to a
  saturated metric manufactures ties.
- Operational feasibility changes the preferred platform in 123 cells, almost
  all under terrain and resource stress. A comparison run only in benign
  conditions will systematically understate this.

---

## CONCLUSIONS — safest final claims

1. Under the conditions modelled, UAV-based acoustic survey is dominated by
   both ground-based alternatives on every ecological metric examined.
2. The choice between a static network and a ground robot depends on survey
   duration: static networks lead over short windows, ground robots over long
   ones, with the crossover shifted earlier by station attrition.
3. Most of the array-equipped robot's advantage is attributable to microphone
   inventory rather than to mobility, though matching four microphones does not
   fully eliminate it.
4. Increasing robot waypoint counts redistributes sampling between space and
   time rather than increasing it, and saturates on small landscapes.

Each is stated for the modelled system. Rate constants are uncalibrated and
landscapes synthetic; comparisons are internally consistent but absolute values
are not field-validated.

---

## Two results added after the main programme

These close the last two gaps against the analysis brief. Both needed data the
main programme never generated: every earlier manifest held disturbance at its
baseline, and none varied the propagation formulation.

### Masking is not disturbance, and for the UAV it is the larger effect

Mean detections, holding everything else fixed:

| platform | masking only | behaviour only | both |
|---|---|---|---|
| Static | 5197 | 5197 | 5197 |
| **UAV** | 273 | **1160** | 215 |
| UGV | 4046 | 3967 | 3855 |
| UGV array | 11949 | 11898 | 11631 |

Source: `disturbance_mechanism_split.csv`, Figure S11, Table S11.

With behavioural disturbance held on, adding acoustic masking costs the UAV
**81%** of its detections (1160 → 215). With masking held on, adding behavioural
disturbance costs it **21%** (273 → 215). For the UGV the behavioural channel is
**4.7%** and masking is negligible. Static is flat to machine precision — the
negative control.

**Why this matters for the paper.** The two mechanisms act on different
processes. Masking changes the *observation*: rotor noise raises the detector's
noise floor. Behavioural disturbance changes the *latent* process: the animals
call less. Only the second is an effect on the ecology.

If the discussion attributes UAV underperformance to wildlife disturbance, that
is **wrong in this model** — it is overwhelmingly a sensing limitation. The
distinction also changes the remedy a reader would infer: a quieter airframe or
a decoupled microphone addresses most of the UAV's deficit, whereas flying
higher or slower to reduce disturbance addresses the smaller share.

**Recommendation.** State the split explicitly wherever UAV performance is
explained. If the manuscript currently uses "disturbance" as an umbrella term
for the UAV's disadvantage, separate the two words.

**Caveat that must travel with it.** The suppression amplitude (0.7) is the
corrected programme's exploratory value and is not calibrated. The *ordering* of
the two mechanisms is robust; the *sizes* are conditional on that constant. And
the masking-only column is the programme's baseline, not an undisturbed
control — switching disturbance off entirely would also silence the platform's
own noise.

### Platform ordering survives the propagation formulation

Swapping the vegetation-path model between midpoint evaluation and
path-integration, at matched attenuation coefficients, changes the preferred
platform in **7 of 1200 matched contrasts (0.6%)**, concentrated at the highest
attenuation tested. Source: `propagation_preference_changes.csv`, Figure S12,
Table S12.

**Why this matters.** This is a *structural* robustness check, not a parameter
sweep: both branches carry the same attenuation coefficient and differ only in
how the path through the canopy is evaluated. A reviewer asking "would a
different propagation model change your conclusions?" can be answered with a
number rather than an assurance.

**Recommendation.** One sentence in Methods naming the two formulations, and one
in Discussion giving the 0.6% figure. This is a claim the paper can make more
strongly than it currently does.

---

## Errata from earlier programmes

- The `policy` column in the previous programme's outputs recorded the platform
  file's default rather than the value a manifest override applied, so a sweep
  over three route policies logged one constant value. No published number
  changes — nothing grouped on that column — but the defect is fixed here and
  recorded for completeness.
- The previous programme's Analysis D lost 90 of 324 cells to a route-policy
  defect, so its route-policy axis was never analysable. Any statement about
  route policy predating this programme rests on 18 cells of a 108-cell arm.
- The previous programme's Analysis C could not verify that its microphone
  sweep reached the observation model. It is verified here at every rung.

# Results — platform-selection sensitivity and decision boundaries

What 55,280 paired replications say about whether the corrected model's platform
preferences survive changes to the mechanisms that produce them, and where the
preference boundaries lie.

Design, factor grids and deviations: `analysis_plan.md`. What each factor
actually changes: `parameter_mapping.md`. Checks and their outcomes:
`quality_control.md`. Per-batch provenance: `run_manifest.csv`. Every number
below is traceable to a CSV in `data/` and a figure in
`figures/platform_sensitivity_v1/`.

All results use the four ecological responses the specification names, reported
separately. Occupancy metrics are excluded throughout: in the corrected pilot
every platform's fitted occupancy model scored worse than a constant predictor
at the base rate, so those metrics cannot carry a platform claim.

---

## The short version

The corrected model's headline — Static preferred nearly everywhere — is
**partly robust and partly an artefact of one uncalibrated parameter**.

- Against the **UAV**, Static's advantage is robust. No amount of quieting or
  dwelling within the tested range brings the UAV level.
- Against the **UGV**, it is not. The preference turns on the payload sensor
  advantage, and the nominal configuration sits almost exactly on the boundary.
- **Survey duration** moves the picture more than any platform parameter: at 30
  days the UGV leads even with no station attrition at all.
- **Forest attenuation** changes the ordering, not merely the levels, above
  0.02 dB m⁻¹ — so the zero-attenuation baseline is UGV-favourable in ordering,
  not only in magnitude.
- **Operational feasibility reverses the UGV's conditional advantage entirely**
  in difficult terrain, which is the single largest effect in the programme.

---

## 1. How quiet and how long-dwelling must a UAV be?

**Quieter and longer than the tested range allows — there is no boundary.**

Across 10,800 replications spanning UAV self-noise offsets of −10 to +10 dB and
dwell from 0.5× to 4× nominal, in all nine scenario contexts and at both
vegetation-attenuation levels, the UAV never reaches the static network on
support richness recall. The paired difference is negative in every one of the
360 parameter cells.

The mechanism responds as expected — in the anchor context the gap narrows
monotonically from −0.48 at +10 dB to −0.06 at −10 dB — but it does not close.
Dwell contributes little: at fixed noise, quadrupling dwell changes the gap by
less than the noise offset does.

`fig_sensitivity_uav_noise_dwell` keeps the colour scale symmetric about zero so
that the unused half of the range is visible. This is the specification's
Outcome A: a regime robust across the tested parameter range.

## 2. How much UGV dwell or payload advantage is required?

**Payload weight ≈ 0.75–1.0, essentially independent of dwell — and the nominal
configuration is already there.**

The payload axis interpolates from an equal-quality single microphone (0) to the
nominal payload-realistic array (1); `t = 1` reproduces
`configs/platforms/ugv_array.yaml` exactly, verified bit-identically across 540
matched replications.

UGV minus Static on support richness recall, no attenuation:

| payload weight | anchor | rare calls | cryptic hard | cryptic rare hard |
|---|---:|---:|---:|---:|
| 0.00 | −0.017 | −0.130 | −0.127 | −0.090 |
| 0.50 | −0.002 | −0.050 | −0.063 | −0.027 |
| 0.75 | 0.000 | −0.012 | −0.009 | 0.000 |
| **1.00 (nominal array)** | 0.000 | **+0.017** | **+0.073** | **+0.024** |
| 1.50 | 0.000 | +0.037 | +0.190 | +0.126 |

The boundary contours in `fig_sensitivity_ugv_dwell_payload` are close to
vertical in every context: **sensor quality moves the preference; recording
dwell barely does.** Quadrupling dwell shifts the boundary by less than one
payload step.

This is the programme's most consequential result for the manuscript. The
corrected model's UGV-versus-Static comparison is not a robust regime — it is a
near-tie whose direction is set by `sensor_quality_gain_per_kg`,
`sensor.self_noise_db` and `sensor.array_gain_db`, all of which
`docs/corrected_model_report.md` lists as exploratory and uncalibrated. A
reader who disagrees with those values by one interpolation step gets the
opposite preference.

## 3. How does static station effort shift the boundary?

**Barely — and under grid placement the axis is confounded, which the
random-placement arm confirms directly.**

Across 8 to 24 stations (0.5× to 1.5× nominal) the contrast with every mobile
platform is close to flat in most contexts. Static effort within ±50 % of
nominal is not an effective lever in this model.

The grid arm alone would have suggested something stronger and wrong. Static's
own support richness recall in `cryptic_hard`, by placement policy:

| stations | grid | random |
|---:|---:|---:|
| 8 | 0.700 | 0.706 |
| 12 | 0.728 | 0.711 |
| 16 | **0.786** | 0.731 |
| 20 | **0.678** | 0.719 |
| 24 | 0.678 | **0.747** |

Under grid placement, station count and array geometry are one factor: 16
stations is a 4×4 lattice, 20 is 4×5, 24 is 5×5 less one. Measured recall
therefore *peaks* at 16 and collapses at 20 — a 16-station grid reaches 11 of 12
guilds in some replications while a 20-station grid never exceeds 9. Under
random placement the same ladder is monotone, rising steadily to 0.747.

So the non-monotonicity is a geometry artefact, and the controlled comparison is
what establishes that rather than leaving it as a suspicion. A second, smaller
result falls out of the same comparison: a regular lattice **outperforms** random
placement at counts that tile the landscape well (0.786 versus 0.731 at 16) and
underperforms at counts that do not (0.678 versus 0.719 at 20). Regular
placement is a good policy and a poor experimental axis.

Any statement about static effort in this model needs its placement policy
stated alongside it (`fig_sensitivity_static_effort`, grid and random as
separate facet rows).

## 4. At what attrition do Static–UGV crossovers occur?

**It depends on duration, strongly and monotonically — so there is no single
threshold to quote.** Static minus UGV, support richness recall,
`cryptic_rare_hard`, no attenuation:

| daily attrition | 1 day | 7 days | 30 days |
|---|---:|---:|---:|
| 0.00 | +0.079 | +0.023 | **−0.298** |
| 0.05 | +0.079 | +0.019 | −0.305 |
| 0.10 | +0.076 | +0.019 | −0.314 |
| 0.20 | +0.070 | +0.003 | −0.327 |
| 0.50 | +0.068 | −0.016 | −0.331 |

After adaptive refinement of every crossover to a bracket of 0.025 or finer
(23 sign changes located, widest bracket exactly 0.025):

| duration | response | crossover bracket |
|---|---|---|
| 1 day | false-absence rate | 0.200–0.225 |
| 7 days | false-absence rate | 0.010–0.025, 0.025–0.050 |
| 7 days | support richness recall | 0.075–0.100, 0.175–0.200, 0.225–0.250 |
| 7 days | source recall | 0.075–0.100, 0.175–0.200, 0.200–0.225 |
| 7 days | rare-species detection | 0.150–0.175, 0.475–0.500 |
| 30 days | — | no crossover: the UGV leads at zero attrition |

Several responses cross more than once because the contexts differ; the brackets
are reported per (duration, context, response) in `attrition_threshold.csv` and
are never collapsed into one number.

- **1 day**: Static holds throughout; the only crossover is on false-absence
  rate at 0.200–0.225.
- **7 days**: crossovers from as low as **0.010–0.025** (false-absence rate) to
  0.225–0.250, depending on response and context.
- **30 days**: no crossover exists — the UGV is already ahead at *zero*
  attrition, and attrition only widens the gap.

Attrition is a daily rate, so a longer survey compounds it while the UGV keeps
revisiting sites. Two consequences follow. First, realistic low attrition
preserves the static advantage only for short surveys. Second, the corrected
programme's `0.5` case is far beyond every inferred crossover and should be
presented as an upper stress-test endpoint, not as a principal result — as the
specification anticipated.

The easy contexts (`anchor`, `large_area`) sit at exactly zero for 1 and 7 days
because both platforms saturate at recall 1.0. That is why contexts are faceted
and never averaged; pooling them would dilute a real crossover with a ceiling.

## 5. Does attenuation magnitude alter platform ordering?

**Yes, above 0.02 dB m⁻¹, and in the direction that penalises the mobile
platform.**

All four platforms decline with attenuation, and the ordering
(UGV array > Static > UGV > UAV) holds from 0 through 0.02 dB m⁻¹. Above that,
in the large-area and low-access contexts, the **UGV array loses its lead to
Static at 0.04–0.08 dB m⁻¹** (`fig_propagation_magnitude`, dashed rules).

That is mechanistically coherent: the array's advantage is sensitivity, which
buys detection range, and attenuation penalises exactly the long paths that
range depends on. Receiver geometry therefore does make one architecture more
sensitive to forest attenuation than another.

The two path formulations — midpoint-canopy and path-integrated — are nearly
indistinguishable at every magnitude. **Attenuation magnitude matters;
the spatial path formulation does not.** The corrected programme varied the
formulation and held the magnitude at zero, which is the less informative of the
two axes.

The practical implication is that the zero-attenuation baseline is not merely
UGV-favourable in level — it is UGV-favourable in *ordering*, and the ordering
it produces does not survive a realistic forest.

## 6. Which preferences change when feasibility is included?

**The UGV's, completely — and this is the largest effect in the programme.**

The stress design worked: 508 of 2,400 replications (21 %) were infeasible,
against 34 in ~8,000 in the corrected pilot.

| context | P(feasible), UGV array | E[support richness recall \| feasible] | Static, same |
|---|---:|---:|---:|
| `stress_low_calibrated` | 1.00 | 0.998 | 0.988 |
| `stress_extreme_calibrated` | **0.22** | 0.977 | 0.984 |
| `stress_small_extreme` | **0.02** | 1.000 | 1.000 |

Conditional on deploying, the UGV array is the best or equal-best platform in
every stress context. It simply cannot be deployed in extreme terrain: in the
small extreme-terrain context it completes 2 % of missions.

Applying the effective-metric convention (an infeasible mission yields no
ecological information) reverses the comparison outright — Static beats the UGV
array by **+0.768** in `stress_extreme_calibrated` and **+0.980** in
`stress_small_extreme`, against a conditional difference of roughly zero. Static
and the UAV are feasible everywhere (P = 1.00).

This is the specification's Outcome C, and it requires the manuscript to
separate *ecological capability* from *operational suitability* explicitly.

Two honest qualifications. First, **every** infeasibility was UGV base
placement failing on the traversability graph; the deliberately tight resource
preset (`max_cost` 800, `max_labor_h` 6) never made any platform infeasible. The
manufactured variation came from terrain alone, so this analysis says nothing
about budget-driven infeasibility. Second, the effective metric is a decision
convention, not an ecological observation, and is labelled as such everywhere it
appears.

## 7. Are conclusions stable to equivalence thresholds from 0.01 to 0.05?

**Yes. Retain 0.02.**

| threshold | 0 | 0.005 | 0.01 | 0.02 | 0.03 | 0.05 |
|---|---:|---:|---:|---:|---:|---:|
| proportion equivalent | 0.074 | 0.091 | 0.111 | **0.147** | 0.173 | 0.219 |

The tie proportion rises smoothly across the grid with no discontinuity at or
near 0.02, and the per-platform winner proportions are essentially flat
(`fig_equivalence_threshold_sensitivity`). **85.6 % of all 16,152 contrasts keep
an identical verdict at every threshold from 0 to 0.05.**

The reason is visible in the effect-size distribution: the median absolute
paired difference is **0.194**, roughly ten times the threshold, and the lower
quartile is 0.063. The threshold only ever arbitrates a small minority of
near-zero contrasts.

This is the specification's recommendation 1: retain 0.02 as a transparent
two-percentage-point decision tolerance on 0–1 response scales, stated as a
convention rather than as a biological constant.

## 8. Which manuscript claims are supported, weakened, or contradicted?

**Supported**

- Static versus UAV. Persistence and simultaneous spatial replication dominate
  the UAV across the entire tested parameter range. If anything the corrected
  model understates this: the UAV does not close the gap even when made 10 dB
  quieter and given four times the dwell.
- The practical-equivalence convention. The 0.02 threshold is defensible and the
  reported tie frequency is not an artefact of it.
- "No platform dominates." Reinforced, and now with the boundaries located.

**Weakened**

- Static versus UGV as a robust preference. It is a near-tie at the nominal
  setting, decided by an uncalibrated sensor parameter. Any UGV-versus-Static
  claim should be stated together with the payload assumption it rests on.
- Static effort as an interpretable axis. Under grid placement, count and
  geometry are confounded and the response is not monotone.
- Any conclusion resting on the 1-day survey window. Duration changes the
  Static–UGV ordering outright by 30 days.

**Contradicted**

- That zero vegetation attenuation is a conservative or neutral baseline. It is
  neither: above 0.02 dB m⁻¹ the platform *ordering* changes, and the change
  goes against the UGV array.
- That varying the propagation path formulation tests propagation sensitivity.
  Formulation is nearly inert; magnitude is what matters, and the corrected
  programme held it at zero.
- Any reading of the corrected results as evidence that a UGV is preferable in
  difficult terrain. Conditional on deployment it is excellent there; it usually
  cannot deploy there at all.

---

## Limitations

- Every uncalibrated assumption of the corrected model is inherited: resource
  rate constants, disturbance amplitude and radii, and the budget caps, which
  are calibrated to a 1-day pilot survey scale rather than to real budgets.
- The payload interpolation holds payload **mass** fixed so that sensing is not
  confounded with mobility cost. It therefore measures the sensor mechanism, not
  the full consequence of carrying a heavier payload.
- `array_size` is a gate on array gain in this model, not modelled array
  physics. Nothing here supports a claim about beamforming.
- Static stations receive no deployment disturbance, an asymmetry in a
  mobile-versus-static comparison that predates this programme.
- Feasibility variation was manufactured through terrain only; the resource-cap
  lever proved inert at these scenario scales.
- Scenario contexts are a named fraction of the full factor cross, chosen to
  isolate main effects against a common anchor rather than to estimate
  interactions. Interactions among context factors are not identified.

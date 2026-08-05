# Manuscript implications

What these analyses mean for claims the current manuscript can make, stated as
decisions the human authors need to take rather than as prose to paste in.
Optional draft text is in `manuscript_insertions.tex`; the evidence is in
`results_summary.md`.

This document does not edit the manuscript and does not propose framing beyond
what the results support.

---

## 1. The headline needs splitting in two

The corrected model's finding is currently one claim — "Static is preferred in
169 of 192 core cells". These analyses show it is really two claims with very
different evidential status.

**Static versus UAV is robust.** It survives a ±10 dB swing in platform
self-noise and a fourfold change in dwell, in every context tested. This can be
stated more strongly than it currently is, and the sensitivity result is what
licenses the stronger statement.

**Static versus UGV is a near-tie decided by an uncalibrated parameter.** At the
nominal payload the two are within 0.02–0.07 on support richness recall
depending on context, and the sign flips between payload weights 0.75 and 1.0.
Presenting this alongside the UAV result, as though both were the same kind of
finding, would overstate the second.

**Decision needed:** whether to report the UGV comparison as a located boundary
("the preference turns at payload weight ≈ 0.8") or to withdraw the directional
claim and report the contrast as indistinguishable at the nominal setting. The
data support either; they do not support a confident directional claim.

## 2. The zero-attenuation baseline is not defensible as a neutral choice

The corrected programme sets `veg_attenuation_db_per_m = 0` everywhere except
its propagation subset, and `HANDOFF.md` already flags this as the most
UGV-favourable setting the model offers. These analyses sharpen that: above
0.02 dB m⁻¹ the platform **ordering** changes, not merely the levels, and the
change removes the UGV array's lead over Static in the large-area and
low-access contexts.

Separately, the corrected programme varied the propagation *path formulation*
while holding the magnitude at zero. The two formulations are nearly
indistinguishable at every magnitude tested, so that subset varied the axis that
does not matter and held fixed the one that does.

**Decision needed:** either re-run the core comparison at a defensible
attenuation, or state explicitly that the reported orderings hold only in the
zero-attenuation limit. The current framing — attenuation as a robustness check
that passed — is not supported.

## 3. Survey duration outranks every platform parameter tested

At 1 day Static leads the UGV; at 30 days the UGV leads at zero attrition, with
a paired difference of −0.298 in the hard context — larger than any effect
produced by sweeping UAV noise, UAV dwell, UGV dwell, UGV payload or static
effort.

The corrected programme's core comparison is a 1-day survey. That is a
legitimate scenario, but it is a *scenario*, and the manuscript should not read
as though the platform ranking were a property of the platforms.

**Decision needed:** whether the core comparison should be reported at more than
one duration, or whether the 1-day framing should be made explicit in the claim
itself ("for short-duration surveys, ...").

## 4. Ecological capability and operational suitability must be separated

The UGV array is the best or equal-best platform in every stress context
*conditional on deploying*, and completes 2–22 % of missions in extreme
terrain. Under the effective-metric convention the comparison reverses by up to
+0.98 in Static's favour.

Reporting only conditional performance would credit the UGV array with an
advantage it usually cannot realise. Reporting only the effective metric would
hide a genuine sensing capability. The specification's two-part reporting is the
right structure and should carry into the manuscript.

**Caveat that must travel with this result:** every infeasibility observed was
UGV base placement failing on the traversability graph. The deliberately tight
resource caps never made any platform infeasible. This analysis therefore
supports claims about *terrain-driven* infeasibility only, and says nothing
about budget-driven infeasibility.

## 5. Two reported quantities should be qualified

**Static station effort.** Under the default grid placement, station count and
array geometry are one factor, and measured recall is not monotone in count —
16 stations reach 11 of 12 guilds in some replications where 20 never exceed 9.
Any statement about static effort needs the placement policy stated with it, and
the random-placement arm is what separates the two.

**The 23 % practical-equivalence figure.** This one survives. Tie frequency
rises smoothly from 7.4 % to 21.9 % across thresholds 0 to 0.05 with no
discontinuity near 0.02, and 85.6 % of contrasts keep an identical verdict
across that whole range. The median absolute paired difference is 0.194, about
ten times the threshold. Retaining 0.02 as a stated decision tolerance is
defensible, and the sensitivity analysis is what makes it so.

## 6. What this programme does not license

- Any claim about beamforming or array processing. `array_size` gates array gain
  in this model; there is no array physics behind it.
- Any claim that a heavier payload is worth its mobility cost. The payload axis
  deliberately holds mass fixed to isolate sensing.
- Any claim about budget-driven platform infeasibility (see §4).
- Occupancy mapping claims of any kind. Those metrics remain excluded because
  every platform's estimator scores worse than a base-rate predictor.
- Interaction estimates among context factors. The contexts are a named
  fraction of the cross, chosen to isolate main effects against a common anchor.

## 7. Suggested reframing, if the authors want one

The strongest honest framing these results support is a **decision-support**
one: the study locates the parameter values at which the preferred architecture
changes, rather than establishing a fixed ranking. Three of the boundaries are
quantified and interpretable — payload sensor advantage, attrition-by-duration,
and attenuation magnitude — and a fourth mechanism (UAV noise and dwell) is
shown to have no boundary within a wide range.

That is the specification's Outcome B, and it is a stronger contribution than a
ranking, because it tells a reader designing a survey which of their own
conditions to check.

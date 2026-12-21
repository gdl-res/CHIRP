"""Figure captions, in the four-sentence form the brief specifies.

Each caption states the scientific conclusion first, then what is plotted, then
the statistical and graphical detail, then any symbol or band that needs
interpreting. They live here rather than in each builder so the whole set can be
read side by side and kept consistent in tense, direction convention and in how
the tolerance band is described.

Two wordings are load-bearing and must not drift:

* the shaded band is a **predefined effect-size tolerance**, never a statistical
  equivalence interval or a test;
* the large symbol is a **descriptive median across scenario cells**, never the
  manuscript's per-scenario paired-bootstrap estimate.

These are captions for the figure deliverable, not manuscript body prose.
"""

from __future__ import annotations

__all__ = ["CAPTIONS", "caption"]

CAPTIONS: dict[str, str] = {
    "fig01_simulation_schematic": (
        "The simulation resolves a forest survey into a latent ecological world, a "
        "platform-specific sampling geometry over that world, and an acoustic observation "
        "process that turns calls into detections. All panels show one seeded realization "
        "on a 400 m easy-terrain landscape over a one-day window, with both acoustic "
        "masking and behavioural suppression active. (a) The latent world every platform "
        "shares: canopy cover (shading), the 100 m ecological support lattice of 16 cells "
        "with each cell's circle sized by the number of guilds present in it (4 to 8 of "
        "12), and the 102 callers placed within it, with marker shape giving the vertical "
        "stratum a caller occupies. (b) What each platform's sampling realizes over that "
        "same world: static stations at all 16 support cells, against 12 UAV and 9 UGV "
        "waypoints, drawn as nested marks because all three platforms draw waypoints from "
        "the same lattice and their positions coincide exactly. The first pass of each "
        "mobile route is shown, the UGV constrained to the traversability graph and routed "
        "around impassable cells (grey), each returning to its base (star). (c) Every "
        "evaluated call-receiver pair, as received level against source-receiver distance, "
        "faint where the pair went undetected and solid where it was detected; horizontal "
        "lines mark each platform's median noise floor, which carries the platform's own "
        "self-noise and sits about 10 dB higher for the hovering UAV than for the two "
        "ground-level platforms. Inset: the model's detection probability as a function of "
        "signal-to-noise ratio. Routes are reconstructed rather than replayed, because no "
        "route geometry is stored in any result file; each reconstruction reproduces its "
        "own survey's reported travel distance exactly."
    ),
    "fig02_static_ugv_duration": (
        "Static and UGV survey performance shifted with survey duration, and the apparent "
        "overlap between them depended strongly on the response metric. Panels show "
        "scenario-level mean paired differences (Static - UGV) for (a) support richness "
        "recall and (b) source recall across 1-, 7- and 30-day survey windows. Points are "
        "the 27 ecological/operational-by-attenuation cells evaluated at each duration, "
        "jittered horizontally and shaded by vegetation attenuation; the large symbol is "
        "the descriptive median across those cells and carries no interval, because the "
        "cells are heterogeneous conditions rather than replicates of a single quantity. "
        "The horizontal line denotes no difference and the shaded region the predefined "
        "+/-0.02 practical-equivalence tolerance; counts below each window give cells "
        "preferring Static / practically equivalent / preferring UGV. Support richness "
        "recall reached its upper bound in 42.1% of completed replications against 7.8% "
        "for source recall, which is why the richness panel compresses toward the band."
    ),
    "fig03_microphone_ladder": (
        "Much of the UGV-array advantage was attributable to sensing inventory rather than "
        "to mobility: adding microphones to each static station closed most of the gap. "
        "Panels show mean paired differences (Static - UGV array) against the number of "
        "microphones per static station, for (a, b) support richness recall and (c, d) "
        "source recall, at 20 dB and 14 dB microphone self-noise. Faint points are "
        "individual scenario cells and the connected symbols their median; solid lines "
        "with filled markers use the physically modelled array gain and dashed lines with "
        "open markers the optimistic gain, in the same colour because both compare the "
        "same platform pair. The shaded region is the predefined +/-0.02 effect-size "
        "tolerance, not a statistical equivalence test. The number of contrasts is not "
        "constant across the axis (n = 16 / 32 / 32), because the static array's own gain "
        "assumption varies only at 2 and 4 microphones, and this experiment covers a "
        "reduced design of four scenario contexts, two attenuations and 1- and 7-day "
        "windows only."
    ),
    "fig04_space_time_allocation": (
        "Increasing UGV waypoints redistributed a finite sampling opportunity between "
        "space and time rather than adding to it. Panels show (a) sites visited, (b) "
        "passes per visited site, (c) their product and (d) travel distance against the "
        "waypoint multiplier, under coverage routing, for the 2 km and 400 m landscapes at "
        "7- and 30-day windows. Faint points are individual replications and the symbols "
        "their mean with a 95% percentile bootstrap interval over matched "
        "ecological-realisation blocks; several cells are deterministic across "
        "replications and are drawn without an interval rather than with a zero-width one. "
        "On the 2 km landscape at 30 days the product is approximately conserved (1071, "
        "1080, 1080 site-passes at 1x, 2x and 4x), while the 400 m landscape saturates "
        "spatially once its available site set is exhausted."
    ),
    "fig05_masking_behaviour": (
        "The UAV detection deficit was driven far more strongly by acoustic masking than "
        "by behavioural suppression. Panels show (a) detections per replication on a "
        "log10 scale and (b) source recall, for each platform under acoustic masking "
        "only, behavioural suppression only, and both mechanisms together. Faint points "
        "are individual replications and the large symbols their mean with a 95% "
        "percentile bootstrap interval over matched ecological-realisation blocks. Adding "
        "masking to an already-suppressed UAV survey reduced detections by about 81% "
        "(1160 to 215), whereas adding suppression to an already-masked survey reduced "
        "them by about 21% (273 to 215); the equivalent behavioural effect for the UGV was "
        "about 5%. Static values are identical across all three treatments because a "
        "static station introduces no disturbance, and the masking-only condition retains "
        "platform self-noise rather than representing an undisturbed survey."
    ),
    "fig06_deployability": (
        "Operational deployability and conditional ecological performance were distinct "
        "dimensions: terrain stress removed UGV surveys from the design entirely without "
        "degrading the surveys that did complete. Panels show (a) the probability that a "
        "platform could be deployed and (b) source recall among completed missions only, "
        "across four terrain and resource conditions. Faint points are scenario-level "
        "means and the large symbols platform summaries; deployability is computed over "
        "the full attempted denominator, so operationally infeasible runs count as "
        "failures rather than being dropped. Static and UAV surveys were feasible "
        "throughout, while UGV feasibility fell to 0.20 under extreme traversability and "
        "0.02 when short distances were also imposed; all 524 infeasible runs in the "
        "stress experiment belonged to UGV configurations. Panel (b) is conditional on "
        "deployment and should not be read as expected performance, since it summarises "
        "only the realisations a platform survived."
    ),
    "figS1_metric_saturation": (
        "Response metrics differed markedly in how often they sat at their upper bound, "
        "which governs how readily paired differences compress toward zero. Panels show "
        "the share of completed replications at the metric's bound against survey "
        "duration, one series per platform, for each of the four metrics. Shares are "
        "weighted by the number of completed replications in each scenario cell. Pooled "
        "across the design the ceiling frequency was 0.0% for false-absence rate, 49.7% "
        "for rare-species detection probability, 7.8% for source recall and 42.1% for "
        "support richness recall."
    ),
    "figS2_attrition_thresholds": (
        "Station attrition reversed the Static-UGV ordering at attainable loss rates, and "
        "did so sooner under longer surveys. Panels show the mean paired difference "
        "(Static - UGV) against the daily station-loss probability, for support richness "
        "recall (top row) and source recall (bottom row) at 1-, 7- and 30-day windows. "
        "Four conditions cross landscape accessibility with the budget-matching rule. The "
        "horizontal line denotes no difference and the shaded region the predefined "
        "+/-0.02 effect-size tolerance; the abscissa is a per-day probability, not a rate."
    ),
    "figS3_tolerance_sensitivity": (
        "The share of contrasts judged practically equivalent depended smoothly on the "
        "chosen tolerance, with no threshold effect near the reported value. The curve "
        "shows the proportion of contrasts with an absolute mean paired difference at or "
        "below each tolerance, computed as the empirical cumulative distribution of "
        "absolute differences, one line per metric. Markers overlay the six tolerance "
        "values reported in the supplementary tables and confirm the dense curve "
        "reproduces them. The dotted vertical line marks the 0.02 tolerance used "
        "throughout, which is an effect-size convention rather than a statistical test."
    ),
    "figS4_effect_size_ecdf": (
        "Most paired platform differences were small in absolute terms, which is the "
        "distribution against which any equivalence tolerance has to be read. The curve "
        "shows the empirical cumulative distribution of the absolute mean paired "
        "difference, one line per metric, across all evaluated contrasts. Vertical lines "
        "mark absolute differences of 0.01, 0.02 and 0.05. This is a diagnostic of the "
        "effect-size distribution and carries no platform-selection claim of its own."
    ),
    "figS5_route_policy": (
        "Route policy changed what a UGV survey cost far more than what it achieved. "
        "Panels show sites visited, passes per site, travel distance and sorties under "
        "coverage, random and habitat-stratified routing, separately for the 2 km and "
        "400 m landscapes. Faint points are individual scenario cells and the large "
        "symbols their median. Sites visited and sorties were near-identical across "
        "policies while travel distance differed strongly, so the cost of stratification "
        "appears as distance rather than as lost coverage."
    ),
    "figS6_seed_stability": (
        "The preferred platform was largely stable under an independent draw of latent "
        "ecological worlds. Points show the fraction of matched contrasts assigning the "
        "same preferred platform under two master seeds, by survey duration, one series "
        "per metric. Intervals are 95% Wilson score intervals on the agreement "
        "proportion, which is a between-seed quantity the analysis tables' truth-block "
        "bootstrap cannot address. Disagreement concentrated where paired differences "
        "were small, which is where a different draw of worlds should be able to change "
        "the ordering."
    ),
    "figS7_propagation_robustness": (
        "Substituting the vegetation-path formulation left the Static-UGV comparison "
        "essentially unchanged. Panels show the mean paired difference (Static - UGV) in "
        "source recall against the vegetation attenuation coefficient, for four "
        "ecological and access regimes, under midpoint-canopy and path-integrated "
        "attenuation. Faint points are individual scenario cells and the connected "
        "symbols the duration-pooled mean for each formulation. The horizontal line "
        "denotes no difference and the shaded region the predefined +/-0.02 effect-size "
        "tolerance. Across the full design the formulation changed the preferred platform "
        "in 7 of 1200 matched contrasts (0.6%)."
    ),
}


def caption(stem: str) -> str:
    """Caption for ``stem``, or a clearly marked placeholder if none is written."""
    return CAPTIONS.get(stem, f"[No caption written for {stem}.]")

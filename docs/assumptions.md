# Assumptions

CLAUDE.md requires that "every simplified model must expose its assumptions
through configuration, documentation, named equations or model classes, and
tests of limiting behavior," and that hidden correction factors be avoided.
This document is that register: a single place listing the explicit,
deliberate modeling simplifications currently in `forest_acoustics`, why each
one was made, and where it is tested. None of these are hidden — each is
also documented at its point of implementation (module or function
docstring) and, where CLAUDE.md names a specific limiting-case requirement,
covered by a test in `tests/verification/` (see `docs/verification.md`).

This document focuses on Milestone 6 (the disturbance study), the most
recent milestone, and briefly cross-references the main assumptions carried
over from Milestones 2-5. It is not a duplicate of `docs/architecture.md`'s
per-milestone "what is/isn't implemented" sections — those describe *scope*
(what exists); this document describes *simplifications within what exists*
(what a given implemented model deliberately does not capture).

## Milestone 6: disturbance and masking

### Behavioral suppression is modeled as independent call thinning

`forest_acoustics.disturbance.suppression.apply_suppression` does not reduce
a continuous calling *rate*; it thins an already-generated, deterministic-
given-seed set of discrete call events, dropping each independently with
probability `suppression_amplitude * exposure_factor(...) *
exp(-elapsed_s / recovery_time_s)` (clipped to `[0, 1]`). This is a
"paired-latent-truth" design: the undisturbed call set is always generated
first (from `forest_acoustics.ecology.generate_calls`), and disturbance is
applied as a downstream intervention on that fixed set, rather than by
re-parametrizing the underlying Poisson process's rate and redrawing. The
practical consequence is that disturbance can only ever *remove* calls from
what was generated, never add or reschedule them — verified by
`tests/verification/test_disturbance_limits.py`'s
`test_never_produces_more_calls_than_input` and the disturbance-study
extensions in `test_disturbance_study_limits.py`.

### Vertical disturbance sensitivity uses a single symmetric Gaussian kernel

`forest_acoustics.disturbance.exposure.vertical_sensitivity` treats a source
below the disturbing platform identically to one above it (a function of
`|source_z - platform_z|` only). A source exactly at an overhead UAV's
altitude and a source exactly at a ground-level UGV's mast height are
therefore exposed identically at zero relative height, even though the two
platforms plausibly disturb understory vs. canopy callers asymmetrically in
reality. Math-model doc §7.3 anticipates platform-specific (UAV vs. UGV)
asymmetric vertical forms as a later extension; only the shared MVP
symmetric kernel is implemented, so both platform types can be exercised
from the same code path until that extension lands.

### Approach disturbance uses a constant-speed, straight-line onset approximation

The disturbance-recovery clock for a mobile platform starts at
`t_enter_s = max(0, t_arrival - approach_radius_m / speed_ms)` — i.e. "when
would the platform have crossed the approach radius, assuming it travelled
the whole leg at its one configured transit speed in a straight line." This
is the same constant-speed transit-time model the mission planners
(`platforms.uav.transit_time_s`, the UGV's `effective_speed_ms`) already use
for scheduling, so it introduces no new kinematic assumption — but it means
the approach-radius crossing time is not computed from the platform's actual
routed path geometry (which may curve around obstacles, especially for the
graph-constrained UGV) or from any per-leg speed variation. For a UGV route
whose graph path deviates substantially from a straight line into the site,
this constant-speed approximation can under- or overestimate how long before
arrival the platform was actually within the approach radius.

### Acoustic masking is additive self-noise, not a full auditory masking model

"Masking," per CLAUDE.md's disturbance/masking distinction, changes the
*observation* process rather than the *calling* process. In this simulator
that is implemented narrowly: when `disturbance.masking` is enabled, the
platform's mode-dependent self-noise level is power-combined (correctly, not
by dB arithmetic — see `forest_acoustics.acoustics.attenuation.combine_levels_db`)
into the ambient/sensor noise floor that determines SNR and detection
probability. There is no frequency-dependent masking curve, no temporal
masking/forward-masking effect, and no interaction between the platform
noise spectrum and the call's own spectral content beyond the passband gate
already applied to every call. When `masking` is disabled, the platform
contributes `platform_noise_db = -inf` (silent) rather than a nonzero but
reduced masking contribution.

### Effective recording time is a closed-form integral of the *elapsed-time* recovery shape, not a resampled process

`effective_recording_time_s` (math-model doc §13, eq. 103) integrates the
recovery multiplier `R(t) = 1 - A*exp(-t/tau)` analytically over a fixed
recording window; it is a summary statistic, not a resimulation of the
underlying call process at reduced rate. Two related but distinct
quantities exist and must not be conflated: `effective_recording_fraction`
(the *window-averaged* recovered fraction, appropriate for "how much of this
recording captured near-baseline activity") and `min_settling_time_s` (an
*instantaneous* criterion, "how long until the recovery level *at the moment
recording starts* reaches a target," which does not by itself guarantee the
same fraction averaged over the whole window that follows — though since
`R` is monotonically increasing, the window-averaged fraction will be at
least as large). See `forest_acoustics.disturbance.effective_recording`'s
module and function docstrings for the precise distinction, and
`tests/verification/test_disturbance_study_limits.py` for both being tested
independently.

### Repeated-exposure suppression is summed and clamped, not a principled joint model

`forest_acoustics.disturbance.repeated.cumulative_suppression` combines
several disturbance passes' instantaneous suppression contributions by
simple summation, then clamps the total to `[0, 1]` so the retained-calling
fraction `1 - total` is never negative. This clamp is a numerical/physical
safety net (CLAUDE.md's explicit "repeated exposures do not create invalid
negative call rates" requirement), not a mechanistic model of how multiple
overlapping disturbance sources should jointly suppress calling (e.g. there
is no independence-based `1 - prod(1 - p_k)` combination rule implemented
instead). Whichever combination rule is used, near-simultaneous strong
passes will tend to saturate at or near total suppression; the simple-sum
clamp was chosen for simplicity and is documented, not hidden.

### Habituation is implemented as an analysis function, not wired into a survey's exposure history

`habituated_amplitude` (§7.6, eq. 51) computes a habituated suppression
amplitude given a prior-exposure count, and `DisturbanceCfg.habituation_rate`
exists as a validated config field, but neither `run_uav_survey` nor
`run_ugv_survey` currently tracks a per-caller (or per-site) count of prior
platform visits to feed into it. A survey's calling process is therefore
never actually habituated to repeated visits within a mission, even though
`habituation_rate` can be set to a nonzero value without error. This is a
scoped, documented gap (see `docs/architecture.md`'s "Milestone 6 status" —
"Repeated exposure and habituation"), not a silent no-op disguised as a
working feature: the function and its bounds/monotonicity are directly unit-
and verification-tested, just not yet exercised end-to-end.

### Only one mobile platform's disturbance is modeled per survey

Because combined multi-platform dispatch (running static + UAV + UGV
*within one run*) is not implemented (see `docs/architecture.md`), a single
survey replication only ever has one mobile platform's position/timing
feeding `apply_suppression`. `cumulative_suppression`'s multi-pass
combination rule is therefore currently exercised only by direct unit/
verification tests with synthetic pass data, not by any real multi-platform
survey scenario.

## Carried over from Milestones 2-5 (brief summary)

These predate Milestone 6 and are described in full where implemented (see
`docs/architecture.md`'s per-milestone "Assumptions and simplifications
recorded in code" / caveat sections); listed here only as a pointer so this
document is a complete register of what to check before trusting a result.

- **Flat terrain, shared vertical datum** — `build_environment` always uses
  flat ground elevation, so station/source heights share one absolute
  vertical datum without a separate elevation correction.
- **One caller per occupied site** — abundance beyond "occupied or not" is
  not modeled; each occupied (guild, site) pair places exactly one source.
- **`K = 1` mobile-platform occupancy** — each UAV/UGV-visited site is
  recorded exactly once per replication, so the constant-detection-
  probability single-season occupancy MLE is weakly identified for those
  platforms (by design, not a hidden defect).
- **Site-bound call attribution** — a call is only ever "offered" to the one
  station/waypoint its source is nominally associated with, not to every
  receiver within acoustic range.
- **Path-midpoint canopy cover** — vegetation attenuation uses canopy cover
  sampled at the source-sensor path midpoint, not a full path integral.
- **Budget type is a reported label, not an enforced constraint** — the
  `experiment.budget_type` / manifest `budget` factor records intent
  (`equal_cost`, `equal_time`, ...) but does not yet automatically constrain
  a scenario cell's resource use to match that budget across platforms;
  matched networks/missions must currently be constructed by hand (e.g. via
  `platforms.energy.match_budget_n_stations`).
- **Composite loss is sensitive to the weakly-identified habitat coefficient
  under mobile (K=1) surveys** — the default `composite_ecological_loss`
  (Milestone 7) sums `|habitat_effect_bias|`, and a single-occasion mobile
  survey can leave the occupancy MLE's habitat coefficient poorly identified,
  so that term can dominate and inflate a mobile platform's composite loss.
  For mobile-platform comparison prefer a robust primary metric
  (`richness_recall` or `occupancy_rmse`) via `platform_comparison` /
  `ranking_uncertainty`'s `metric=` argument, or down-weight
  `habitat_effect_bias` in the loss weights, rather than reading the raw
  default composite loss as a platform verdict.

## Platform-comparison program: first-order models

These models were added to make the static-vs-UAV-vs-UGV comparison meaningful
(see `docs/platform_comparison_program.md`). Each is config-gated with a default
that reproduces prior behavior, is documented at its implementation site, and is
covered by `tests/unit/test_edge_case_features.py` / `tests/unit/test_sortie.py`.
They supersede the "budget_type records intent but does not constrain" note
above: `equal_cost` and `equal_labor` now *do* scale a platform's effort (see
`platforms/budget.py`), as an explicit first-order model.

### Matched-budget models are first-order scalar proxies

`platforms.budget`: `equal_cost` scales each platform's primary unit count to a
shared cost target (`UNIT_COST + OP_COST_PER_HOUR * hours`); `equal_labor` scales
only the static station count by field-labour (`STATION_SETUP_H` plus an on-foot
round-trip whose length scales with survey width and whose effort scales with a
`terrain_slowdown` from the traversability params), leaving mobile `n_waypoints`
unchanged (mobile reaches sites autonomously). These equalise one scalar proxy;
they are not detailed logistics/procurement models. `equal_time` is a shared
calendar duration (a no-op on platform configs). Mean access distance is a
first-order `ACCESS_FRACTION * width` proxy, not a routed path from a real access
point.

### Coverage-pass sortie model

`simulation.sortie` + the mobile surveys: a mobile platform flies repeated
"coverage passes" over the calendar window, each pass a sequence of
endurance-limited battery sorties that greedily cover the candidate pool once;
`n_passes` becomes the number of sampling occasions. Assumes a fixed per-source
heading is irrelevant to routing, that every pass re-covers the same reachable
site set (so K is equal across sites), and that a servicing turnaround
(`turnaround_time_s`) fully restores endurance. It does not model partial-battery
opportunistic detours or crew scheduling.

### Area scaling of the mobile candidate pool

`platforms.budget.apply_area_scaling`: when `experiment.area_ref_width_m` is set,
mobile `n_waypoints` scales linearly with `width / area_ref` (a mobile platform
is time-limited, not hardware-limited, so its candidate targets span the region);
static hardware count does not scale. This is the modelled mobile-vs-static
asymmetry, not an optimised sampling design.

### Static attrition is an independent per-station exponential hazard

`simulation.survey`: with `attrition_rate_per_day > 0`, each station's loss time
is drawn ~Exponential(rate) over the calendar window (from the otherwise-unused
"movement" RNG stream, so default behavior is unchanged); occasions after loss
capture nothing. Losses are independent and memoryless; there is no spatial
correlation, recovery/replacement, or accessibility-dependent theft rate.

### Animal movement is first-order directional drift with nearest-site attribution

`ecology.movement`: with `movement_speed_m_per_day > 0`, each source drifts a
fixed random heading, displaced by `speed * emission_time` (clipped to the
landscape); calls are re-attributed to the nearest recording site by their
drifted position. A fixed heading (no home-range restoring force, correlated
turns, or habitat selection) and single-nearest-site attribution are deliberate
simplifications — the smallest change that lets movement affect the platform
comparison. Note the resulting finding is that movement favours *static*
(space-time coincidence), documented in `docs/platform_comparison_program.md`.

### Landscape occupancy-map RMSE uses a uniform covariate grid

`metrics.ecological.occupancy_map_rmse`: the fitted vs true occupancy-habitat
model is compared over a uniform grid on the covariate's natural `[0, 1]` range
(`_LANDSCAPE_COVARIATE_GRID`), not the true (possibly non-uniform) landscape
covariate distribution. This weights the whole gradient equally — a stronger
"predict across the range" test that rewards sampling breadth.

### Source localization is a first-order array-triangulation proxy

`metrics.localization`: a detection localizes the source to the recording
position with error = true source-to-sensor horizontal distance divided by the
array element count (`max(1, array_size)`). This is a documented proxy for array
aperture/SNR gain, not a beamforming/TDOA model, and assumes a single detecting
sensor per call (the home/nearest site), so it captures relative platform
differences rather than absolute localization accuracy.

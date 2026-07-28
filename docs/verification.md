# Verification

This document lists the limiting-case and invariant checks in
`tests/verification/`, what each one guarantees, and which `CLAUDE.md`
requirement it targets. It is a map from test to guarantee, not a
description of the underlying models — see `docs/architecture.md` for the
static-survey data flow and `docs/configuration.md` for the schema.

Run the full verification suite:

```bash
pytest tests/verification/
```

All 803 tests in the repository (unit, integration, regression,
verification) currently pass (`pytest`), as of this Milestone-8
documentation pass. Re-run `pytest -q` to confirm the current count for your
checkout — it changes as tests are added.

Note on test placement: the Milestone-3 UAV-mission and disturbance
limiting-case checks described below live in `tests/unit/test_platforms_uav.py`,
`tests/unit/test_disturbance.py`, and `tests/integration/test_uav_survey.py`,
not in `tests/verification/` — they were added alongside the modules they
exercise rather than as a separate `tests/verification/test_*_limits.py`
file. They are listed here (not just in the unit/integration suites)
because they satisfy specific CLAUDE.md Milestone-3 acceptance criteria and
belong in this map for that reason.

The Milestone-4 traversability and UGV-mission limiting-case checks live in
the dedicated verification files `tests/verification/test_traversability_limits.py`
and `tests/verification/test_ugv_mission_limits.py` (summarized in their own
sections below), and are additionally exercised at the unit/integration level
in `tests/unit/test_traversability.py`, `tests/unit/test_platforms_ugv.py`,
and `tests/integration/test_ugv_survey.py`.

The Milestone-7 ablation/sensitivity/Pareto limiting-case checks live in the
dedicated verification file `tests/verification/test_analysis_limits.py`
(summarized in its own section below), and are additionally exercised at the
unit/integration level in `tests/unit/test_ablation.py`,
`tests/unit/test_sensitivity.py`, `tests/unit/test_pareto.py`, and
`tests/integration/test_visualization.py`.

## `test_propagation_limits.py`

Targets CLAUDE.md's "received level decreases monotonically with distance"
verification requirement and the independent-testability of each acoustic
loss term.

- `test_received_level_strictly_decreases_with_distance` (parametrized over
  five spreading/atmospheric/vegetation-loss combinations) — with
  `stochastic_sd_db=0` (deterministic), `received_level_db` strictly
  decreases as source-sensor distance increases, for spherical and
  cylindrical spreading alone and combined with atmospheric/vegetation
  attenuation.
- `test_spreading_loss_monotone_non_decreasing_in_distance`,
  `test_atmospheric_loss_monotone_non_decreasing_in_distance`,
  `test_vegetation_loss_monotone_non_decreasing_in_distance` — each of the
  three independently-testable loss terms
  (`forest_acoustics.acoustics.attenuation`) is individually monotone
  non-decreasing in path length.
- `test_combine_levels_db_equal_levels_add_about_3_02_db`,
  `test_combine_levels_db_neg_inf_is_no_op`,
  `test_combine_levels_db_result_never_below_max_input` — guarantee that
  `combine_levels_db` performs a correct power-sum (two equal levels combine
  to `+3.0103 dB`, not `+level_db`), that `-inf` (a zero-power/silent
  contribution, e.g. static-station self-noise) is a no-op, and that the
  combined level is never below the louder input. Directly verifies
  CLAUDE.md's "combine acoustic power correctly... do not add decibel
  values arithmetically."
- `test_higher_canopy_cover_gives_more_vegetation_loss_and_lower_received_level`
  — more canopy cover strictly increases vegetation loss and strictly
  decreases received level, holding distance fixed.

## `test_detection_limits.py`

Targets CLAUDE.md's "detection probability increases with SNR" verification
requirement.

- `test_detection_probability_strictly_increasing_in_snr` (parametrized over
  four `(beta0, beta1)` logistic-model settings) — `detection_probability`
  is strictly increasing in SNR and stays strictly within `(0, 1)` over an
  SNR range chosen to avoid float64 sigmoid saturation.
- `test_detection_probability_approaches_zero_as_snr_to_minus_infinity`,
  `test_detection_probability_approaches_one_as_snr_to_plus_infinity` —
  confirm the logistic model's limiting behavior and that it never exceeds
  the `[0, 1]` bound at the numerical extremes.
- `test_closer_louder_call_has_higher_detection_probability_and_rate` — a
  closer, louder call has strictly higher received level, SNR, and
  detection probability than a farther, quieter one through the full
  `observe_calls` pipeline (not just the bare logistic function), and a
  higher *empirical* (sampled) detection rate over repeated identical
  calls — exercising `sample_detection`'s stochastic draw as well as
  `p_detect`.
- `test_out_of_passband_call_is_never_detected` — a call whose center
  frequency falls outside the sensor passband has `p_detect == 0.0` and is
  never detected, even at an extreme source level that would otherwise
  guarantee detection.

## `test_occupancy_recovery.py`

Targets the ecological-inference side of Milestone 2: more/better detection
effort must improve occupancy estimation, both for the estimator in
isolation and through the full survey pipeline.

- `test_higher_detection_probability_improves_occupancy_estimate` — on a
  synthetic detection history at a known `(psi, p)`, increasing the
  per-occasion detection probability `p` (occasion count fixed) strictly
  reduces both the occupancy-probability RMSE and the habitat-coefficient
  error of `fit_occupancy`'s MLE. Detection draws share one underlying
  uniform matrix across `p` settings, so the comparison is deterministic,
  not just usually true.
- `test_more_occasions_improves_occupancy_estimate` — the same coupling,
  varying occasion count `K` instead of `p`: more occasions strictly reduce
  occupancy RMSE.
- `test_louder_calls_and_more_occasions_reduce_occupancy_rmse_on_average` —
  end-to-end through `run_static_survey`: a quiet/short survey has a
  materially worse mean occupancy RMSE (averaged over 8 seeds) than a
  baseline survey, and a louder/longer survey is no worse than baseline.
  This is the closest existing check to CLAUDE.md's "equal platform
  parameters produce equal expected performance, within Monte Carlo error"
  for the static-survey path, generalized to "more effort helps, on
  average."

## `test_static_survey_limits.py`

Targets CLAUDE.md's "static stations do not move", "continuous recording
gives at least as much temporal coverage as a strict subset schedule",
"identical seeds produce identical outputs", and the Milestone-2 acceptance
expectation that denser station networks recover more of the true species
pool.

- `test_place_stations_positions_are_fixed_given_seed` — rebuilding a
  station layout from an identically-seeded generator reproduces identical
  `(x, y, z)` coordinates.
- `test_station_layout_has_one_coordinate_per_site_not_per_occasion` —
  `StationLayout` structurally carries exactly one coordinate triple per
  site (shape `(n_stations,)`); there is no occasion/time axis in the data
  model, so station immobility is a structural guarantee, not merely an
  observed behavior.
- `test_station_positions_are_invariant_to_number_of_recording_occasions` —
  changing `occasions` (same seed, same environment) never perturbs station
  coordinates: `StaticNetwork.build` places the layout once (consuming only
  the `"routing"` stream) and reuses it unmodified across every occasion.
- `test_continuous_recording_covers_at_least_as_much_time_as_duty_cycled`,
  `test_continuous_recording_covers_at_least_as_much_time_as_fewer_occasions`
  — continuous recording's `total_recording_time_s()` is strictly greater
  than a duty-cycled (`duty_cycle < 1`) or fewer-occasion schedule with
  otherwise identical parameters. Directly verifies CLAUDE.md's "continuous
  recording gives at least as much temporal coverage as a strict subset
  schedule."
- `test_more_stations_gives_higher_mean_richness_recall` — averaged over 20
  seeds each, mean richness recall at 49 stations is not worse (within a
  0.05 tolerance) than at 16, which is not worse than at 4, and is strictly
  higher at 49 than at 4. A short, low-effort occasion schedule is used
  deliberately so the trend does not saturate at 1.0 for every network
  size.
- `test_equal_seed_gives_identical_detection_history_and_metrics` —
  two `run_static_survey` calls built from the same `SeedManager`
  replication produce bit-identical detection histories, true occupancy
  state, station layout, call/detection counts, and operational metrics.
  Directly verifies CLAUDE.md's "identical seeds produce identical outputs"
  for the static-survey path.

## `tests/unit/test_platforms_uav.py`

Targets CLAUDE.md's Milestone-3 UAV acceptance criteria: "UAV returns before
reserve violation" and "mode-dependent noise is visible in outputs" (the
self-noise-ordering half), plus math-model doc §11 (payload-power model,
eq. 85–86).

- `test_plan_mission_small_battery_returns_before_reserve_violation`,
  `test_plan_mission_large_battery_visits_all_waypoints`,
  `test_plan_mission_reserve_never_violated_across_battery_sizes` (swept
  over seven battery sizes) — the acceptance-critical invariant: whatever
  the battery size, `plan_mission` always sets `returned_to_base=True` and
  `reserve_violated=False`, and the energy remaining after the mission is
  never less than the configured reserve (`reserve_fraction * battery_wh`,
  within float tolerance). Directly verifies CLAUDE.md's "UAV mission ends
  before violating return reserve."
- `test_payload_increases_power_and_decreases_endurance`,
  `test_plan_mission_payload_reduces_waypoints_visited` — heavier payload
  strictly increases `flight_power_w`, strictly decreases `max_endurance_s`,
  and (holding battery/route fixed) strictly reduces the number of
  waypoints an energy-constrained mission actually visits.
- `test_self_noise_db_mode_ordering` — `self_noise_db(cfg, mode)` returns
  `transit >= hover >= landed` for the bundled default configuration,
  reading back each configured field exactly. Verifies CLAUDE.md's
  "mode-dependent noise is visible in outputs."
- `test_plan_mission_skips_infeasible_landed_waypoints`,
  `test_plan_mission_landed_visits_all_in_low_canopy_env` — a `"landed"`
  waypoint above the configured `landing_canopy_cover_max` is skipped
  (not visited, no energy/time spent), while every waypoint is visited when
  the threshold accepts any cover — exercises `is_landing_feasible`'s
  canopy-cover gate through the full mission planner.
- `test_plan_mission_is_deterministic` — two `plan_mission` calls with
  identical `(cfg, env, route)` (a pure function — no injected random
  generator) produce an identical `MissionLog` and identical visited
  waypoints.
- `test_plan_mission_distance_nonnegative_and_zero_for_empty_route`,
  `test_plan_mission_recording_time_matches_dwell_times_visited`,
  `test_plan_mission_uses_route_base_when_cfg_base_is_none` — energy/time/
  distance bookkeeping sanity checks (recording time equals
  `dwell_s * waypoints_visited`; an empty route costs zero distance/time;
  the mission falls back to the route's own base position when
  `cfg.base_x_m`/`base_y_m` are unset).

## `tests/unit/test_disturbance.py`

Targets CLAUDE.md's Milestone-3 disturbance acceptance criteria directly:
"zero disturbance amplitude leaves calling unchanged", "recovery approaches
baseline at long elapsed time", "larger recovery time slows return to
baseline", "disturbance decreases with distance", and "repeated exposures do
not create invalid negative call rates" (via the `[0, 1]`-clipped
probability), per math-model doc §7.

- `TestApplySuppression.test_zero_amplitude_is_identity`,
  `test_disabled_is_identity`, `test_behavioral_suppression_disabled_is_identity`
  — `suppression_amplitude=0.0`, `enabled=False`, and
  `behavioral_suppression=False` are each independently a no-op: the
  returned `CallSet` is unchanged (bit-identical `t_s`/`x_m`), consuming no
  random draws. Directly verifies "zero disturbance amplitude leaves calling
  unchanged."
- `TestRecoveryMultiplier.test_approaches_one_at_long_elapsed` — at
  `elapsed_s = 1e6`, `recovery_multiplier` is within `1e-6` of `1.0`
  (full recovery to baseline). Directly verifies "recovery approaches
  baseline at long elapsed time."
- `TestRecoveryMultiplier.test_larger_recovery_time_slows_recovery` — at a
  fixed elapsed time, a `recovery_time_s=500` multiplier is strictly lower
  (less recovered) than a `recovery_time_s=50` multiplier. Directly verifies
  "larger recovery time slows return to baseline."
- `TestSuppressionProbability.test_decreases_with_distance` — suppression
  probability strictly decreases as horizontal distance from the platform
  increases (three distances, strictly ordered). Directly verifies
  "disturbance decreases with distance."
- `TestSuppressionProbability.test_in_zero_one_interval`,
  `TestApplySuppression.test_never_produces_more_calls_than_input` — over
  200 randomized calls with `suppression_amplitude=1.0` (the maximum),
  every per-call probability stays in `[0, 1]` and thinning never returns
  more calls than were passed in — no invalid (negative or >1) rate is ever
  produced, including at repeated/overlapping exposure.
- `TestSuppressionProbability.test_zero_before_platform_arrival` — a call
  emitted before `arrival_time_s` gets suppression probability exactly
  `0.0` (the platform has not yet begun influencing the caller).
- `TestApplySuppression.test_reproducible_given_gen_state` — two
  `apply_suppression` calls with identically-seeded generators (same state,
  not just same seed value) retain the identical subset of calls.

## `tests/integration/test_uav_survey.py`

Targets CLAUDE.md's Milestone-3 end-to-end acceptance: a coupled UAV
mission that returns before reserve violation, is endurance-limited, and
whose observed metrics reflect that under-sampling — exercised through the
full `run_uav_survey` pipeline and `run_simulation`'s engine dispatch.

- `test_run_uav_survey_shapes_and_ranges` — `result.mission.returned_to_base
  is True`, `reserve_violated is False`, and `waypoints_visited <=
  waypoints_planned == cfg_uav.n_waypoints` through the full survey
  pipeline (not just `plan_mission` in isolation); detection/occupancy
  arrays are shape- and range-correct.
- `test_run_uav_survey_deterministic`,
  `test_run_simulation_m3_uav_deterministic` — two `run_uav_survey` calls
  (and, at the `run_simulation` level, two full runs into independent
  temporary directories) from the same `SeedManager` replication /
  `master_seed` produce bit-identical detection histories, mission logs,
  and (at the engine level) byte-identical `replication_metrics.parquet`
  and `observations.parquet`. Directly verifies CLAUDE.md's "identical
  seeds produce identical outputs" for the UAV-survey path.
- `test_run_uav_survey_disturbance_reduces_or_maintains_detections` — with
  every other random stream held identical, `suppression_amplitude=1.0`
  yields no more detections than `suppression_amplitude=0.0`
  (`n_detections` non-increasing; thinning can only remove calls, never add
  them). A loose (`<=`) but scientifically required ordering check,
  end-to-end through detection.
- `test_self_noise_hover_exceeds_landed` — the bundled default
  configuration's hover self-noise exceeds its landed self-noise
  (`55.0 > 25.0` dB), the same mode-ordering invariant as
  `test_platforms_uav.py`'s check, confirmed against the actual shipped
  config values.
- `test_run_simulation_m3_uav_writes_observations_and_standard_tree`,
  `test_run_simulation_m3_uav_replication_metrics_schema` — the full engine
  dispatch (`configs/experiments/m3_uav.yaml`) writes the standard output
  tree plus `observations.parquet`, and `replication_metrics.parquet`
  carries both the UAV operational columns and the same ecological
  (`observed_richness`, `true_richness`, ...) columns as the static path,
  with `observed_richness <= true_richness` on every row.
- `test_run_simulation_smoke_stub_path_unchanged`,
  `test_run_simulation_m2_static_path_unchanged` — regression guards
  confirming the new three-way engine dispatch (static > UAV > stub,
  precedence unchanged) does not alter the Milestone-1 stub path's or the
  Milestone-2 static-survey path's existing behavior.

Not directly exercised by an automated test (documented, not hidden): a
side-by-side comparison asserting the UAV path visits strictly fewer
sites/occasions than a comparable static network is not itself an assertion
in the test suite; it is demonstrated qualitatively by running
`configs/experiments/m3_uav.yaml` (5 of 12 candidate waypoints visited on
the bundled 200 Wh / 0.2-reserve battery, replication 0) — see
`docs/architecture.md`'s "Demonstrated M3 outcome."

## `test_uav_mission_limits.py` (Milestone-3 verification)

Limiting-case invariants for the UAV mission (math-model §11; CLAUDE.md
Milestone-3 acceptance):

- **Returns before reserve violation** — `plan_mission` on a small battery
  visits fewer than all waypoints, but `returned_to_base` is `True`,
  `reserve_violated` is `False`, and consumed energy stays within
  `battery_wh * (1 - reserve_fraction)`; a large battery visits all waypoints,
  still without violating the reserve.
- **Payload reduces endurance** — larger `payload_mass_kg` strictly raises
  `flight_power_w`, strictly lowers `max_endurance_s`, and does not increase
  the number of waypoints visited on a fixed route.
- **Mode-dependent noise is visible** — `self_noise_db` orders
  transit ≥ hover ≥ landed, and feeding a higher `platform_noise_db` into
  `observe_calls` yields no more detections than a lower one (the mechanism by
  which quieter landed recording detects more).
- **UAV differs from static** — a `run_uav_survey` records at fewer
  site-occasions (exactly one occasion per visited site) than a static network,
  with observed richness ≤ true richness.
- **Determinism** — identical seed ⇒ identical mission log and detection count.

## `test_disturbance_limits.py` (Milestone-3 verification)

Behavioral-disturbance invariants (math-model §7; CLAUDE.md disturbance
"Tests must verify" list), pinned to the shipped `m3_uav.yaml` disturbance
block:

- **Zero amplitude leaves calling unchanged** — `apply_suppression` with
  `suppression_amplitude = 0` (or disabled) returns the `CallSet` unchanged.
- **Recovery approaches baseline** — `recovery_multiplier → 1` as elapsed time
  grows, and equals `1 - amplitude` at arrival.
- **Larger recovery time slows return** — at fixed elapsed, a larger `tau`
  leaves more suppression remaining.
- **Disturbance decreases with distance** — `exposure_factor` /
  `suppression_probability` strictly decrease with horizontal distance.
- **No invalid rates** — suppression probability stays in `[0, 1]` across a wide
  sweep, including a repeated-exposure (two sequential visits) case.
- **Suppression reduces calls** — a high-amplitude co-located platform lowers
  the expected surviving call count and never raises it.

## `test_traversability_limits.py` (Milestone-4 verification)

Traversability-field and routing-graph invariants (math-model §4.4/§12.2;
CLAUDE.md traversability "Tests must verify" list):

- **Impassable cells excluded** — every graph node sits on a passable cell; no
  node lies on an obstacle.
- **Graph distance ≥ straight-line** — `path_length_m(a, b)` is never shorter
  than the Euclidean distance between the two nodes.
- **Cost rises with slope/roughness** — raising `edge_slope_weight` never
  lowers the shortest-path cost between two fixed nodes (monotone).
- **Unreachable → explicit failure** — on a disconnected map, some node pair
  has `shortest_path_cost == inf`, `shortest_path == []`, `is_reachable`
  False, and `connected_components` yields more than one label.

## `test_ugv_mission_limits.py` (Milestone-4 verification)

UGV-mission invariants (math-model §12-13; CLAUDE.md Milestone-4 acceptance):

- **Paths respect obstacles** — every visited waypoint maps to a passable
  graph node and no leg ever traverses an impassable cell.
- **Disconnected targets reported** — with a barrier map, unreachable
  candidates appear in `inaccessible_site_ids` / `waypoints_inaccessible`, are
  never visited, and the mission still returns to base without violating the
  reserve.
- **Returns before reserve violation** — a small battery visits fewer sites
  but returns with energy within `battery_wh * (1 - reserve_fraction)`; a large
  battery visits all reachable sites.
- **Payload reduces speed and raises drive energy** — larger `payload_mass_kg`
  strictly lowers `ugv_effective_speed_ms` and raises `ugv_drive_power_w`, and
  does not increase the number of waypoints visited.
- **Sensor/payload ablation** — `ugv_sensor_quality_db` is 0 when the
  per-kg gain is 0 (equal-sensor) and positive otherwise, and a higher
  `sensor_gain_db` into `observe_calls` yields no fewer detections.
- **Determinism** — identical seed ⇒ identical mission log and detection count.

## `tests/verification/test_disturbance_study_limits.py` (Milestone-6 verification)

Disturbance-STUDY invariants layered on top of `test_disturbance_limits.py`'s
Milestone-3 mechanism checks (math-model §7/§13; CLAUDE.md's disturbance
"Tests must verify" list plus Milestone-6's "disturbance study" acceptance
criteria):

- **Effective recording matches the closed form** —
  `test_effective_recording_time_matches_hand_computed_closed_form`
  (parametrized over six `(T_rec, W, A, tau)` cases) checks
  `effective_recording_time_s`/`effective_recording_fraction` against
  `T_rec - A*tau*(exp(-W/tau) - exp(-(W+T_rec)/tau))` computed independently
  in the test, and that the fraction stays in `[0, 1]`.
- **Fraction -> 1 in the recovered limits** —
  `test_effective_fraction_approaches_one_as_settling_grows`,
  `test_effective_fraction_is_one_when_amplitude_zero`,
  `test_effective_fraction_is_one_when_recovery_instantaneous` cover large
  settling time, zero amplitude, and instantaneous recovery respectively;
  `test_effective_fraction_monotonically_nondecreasing_in_settling_time`
  sweeps 25 settling times and checks the fraction never decreases.
- **Recovery curve is interpretable** —
  `test_recovery_curve_equals_one_minus_amplitude_at_zero_elapsed`,
  `test_recovery_curve_approaches_baseline_as_elapsed_grows`,
  `test_recovery_curve_strictly_increasing_for_positive_amplitude_and_tau`,
  `test_recovery_multiplier_matches_recovery_curve`, and
  `test_analytic_recovery_curve_table_matches_raw_recovery_curve` (the
  `metrics.disturbance.analytic_recovery_curve` tidy-table wrapper matches
  the underlying array function) together pin down the recovery-curve shape
  used for reporting.
- **Minimum settling time is monotone** —
  `test_min_settling_time_larger_target_needs_at_least_as_much_settling`,
  `test_min_settling_time_larger_amplitude_needs_at_least_as_much_settling`,
  `test_min_settling_time_zero_when_target_already_met_at_zero_settling`,
  `test_min_settling_time_never_negative` (swept over target/amplitude/tau
  combinations including `tau=0`), and
  `test_min_settling_report_is_consistent_with_min_settling_time_s`.
- **Masking and behavioral suppression toggle independently, at the study
  level** — `test_ugv_masking_and_suppression_toggle_independently_at_study_level`
  runs all four `(masking, behavioral_suppression)` combinations through
  `run_ugv_survey`, confirming the recorded `masking_enabled`/
  `behavioral_suppression_enabled` diagnostics match the config, that
  `suppressed_call_fraction` is exactly `0` iff behavioral suppression is
  off (regardless of masking), that masking off never yields fewer
  detections than masking on (fixed suppression state), and that all four
  toggle states are mutually distinguishable.
- **Interpretable recovery curve, end-to-end** —
  `test_ugv_longer_settling_improves_effective_recording_and_reduces_suppression`
  runs the same UGV survey at `settling_time_s=0` vs. `240` and confirms
  `effective_recording_fraction` is at least as large, and
  `suppressed_call_fraction` at least as small, at the longer settling time —
  the Milestone-6 "interpretable recovery curves" acceptance criterion
  exercised through the full survey pipeline, not just the analytic formula.
- **Repeated exposures never produce invalid rates** —
  `test_cumulative_suppression_clamped_to_valid_probability_under_many_strong_passes`
  (50 simultaneous maximal-exposure passes still yield a suppression total in
  `[0, 1]`) and `test_cumulative_suppression_never_exceeds_one_across_sweep`
  (parametrized over `n_passes in {1, 5, 200}` and `amplitude in {0.0, 0.3,
  0.7, 1.0}` with randomized per-pass exposure/elapsed times) directly verify
  CLAUDE.md's "repeated exposures do not create invalid negative call rates."
- **Habituation attenuates amplitude correctly** —
  `test_habituated_amplitude_in_bounds_and_decreasing_in_exposures` (strictly
  non-increasing in exposure count, always in `[0, base_amplitude]`) and
  `test_habituated_amplitude_unaffected_when_habituation_disabled`
  (`habituation_rate=0` reproduces the base amplitude at any exposure count).
- **Zero disturbance is an exact no-op, at the study level** —
  `test_apply_suppression_is_exact_noop_under_zero_disturbance_conditions`
  (parametrized over zero-amplitude / disabled / behavioral-suppression-off)
  and `test_ugv_survey_zero_disturbance_reports_full_effective_recording_fraction`
  (a full `run_ugv_survey` call reports `effective_recording_fraction == 1.0`
  and `suppressed_call_fraction == 0.0`) extend "zero disturbance amplitude
  leaves calling unchanged" to the study-level diagnostics, not just the raw
  `apply_suppression` function.

## `tests/integration/test_disturbance_wiring.py` (Milestone-6 verification)

Exercises the same independent-toggle, approach-disturbance, and diagnostic
behavior as the file above, but through both `run_uav_survey` and
`run_ugv_survey` against the bundled `m3_uav.yaml`/`m4_ugv.yaml` scenarios
(rather than a study-strengthened disturbance config), plus determinism and
schema-presence checks:

- `test_uav_masking_and_suppression_toggle_independently`,
  `test_ugv_masking_and_suppression_toggle_independently` — all four toggle
  combinations for each platform; masking-off detections `>=` masking-on
  detections at fixed suppression state; suppression-off
  `suppressed_call_fraction == 0` for both platforms.
- `test_uav_effective_recording_fraction_bounds`,
  `test_ugv_effective_recording_fraction_bounds_and_settling_effect` —
  `effective_recording_fraction` stays in `(0, 1]` generally and is exactly
  `1.0` under zero amplitude or suppression disabled; a larger UGV
  `settling_time_s` (240 s vs. the bundled default) yields a fraction at
  least as large as the baseline.
- `test_uav_approach_radius_increases_or_maintains_suppression`,
  `test_ugv_approach_radius_increases_or_maintains_suppression` — a larger
  `approach_radius_m` (300 m) yields a `suppressed_call_fraction` at least as
  large as the field left unset (falling back to `radius_m`), for both
  platforms.
- `test_approach_offset_disabled_when_behavioral_suppression_off` — with
  behavioral suppression off, a large `approach_radius_m` has no effect
  (`suppressed_call_fraction == 0` either way, identical detection counts) —
  confirms the approach-radius mechanism is itself gated on behavioral
  suppression being active.
- `test_uav_disturbance_diagnostics_deterministic`,
  `test_ugv_disturbance_diagnostics_deterministic` — two survey calls from
  the same seeded replication reproduce identical values for all six new
  diagnostic keys.
- `test_run_simulation_m3_uav_has_new_diagnostic_columns`,
  `test_run_simulation_m4_ugv_has_new_diagnostic_columns` — the full
  `run_simulation` engine dispatch writes `nominal_recording_time_s`,
  `effective_recording_time_s`, `effective_recording_fraction`,
  `suppressed_call_fraction`, `masking_enabled`, and
  `behavioral_suppression_enabled` into `replication_metrics.parquet` for
  both the UAV and UGV paths.

## `tests/unit/test_ablation.py` (Milestone-7 verification)

Causal-ablation invariants (`experiments.ablation`; CLAUDE.md Milestone-7
acceptance criterion "platform rankings can be traced to explicit causal
factors"):

- **Injected effects are recovered exactly** —
  `test_factorial_effects_recovers_injected_main_effects_and_interaction`
  builds a synthetic aggregated table from an exact linear model
  (`metric = base + 2*A + 3*B + 1*A*B` in the coded regressors) and confirms
  `factorial_effects` recovers each main effect and the interaction effect
  to the exact expected value (`2x` the injected coefficient, since the
  coded range spans 2 units) — per platform, confirming effects are never
  pooled across platforms (the synthetic table offsets each platform's base
  by 100, which would break the test if grouping were wrong).
- **Default level coding** — `test_factorial_effects_default_level_map_sorts_off_before_on`
  confirms the lexicographic default (`"off" < "on"` -> `-1`/`+1`) computes
  `effect = mean(on) - mean(off)` as documented.
- **Schema errors are explicit** —
  `test_factorial_effects_missing_factor_column_raises`,
  `test_factorial_effects_missing_metric_column_raises` raise `KeyError`
  naming the missing column; `test_factorial_effects_rejects_factor_with_more_than_two_levels`
  raises `ValueError` for a factor with 3+ levels (this is strictly a
  2-level-factorial analysis by construction — the Sobol machinery below
  covers multi-level/continuous factors instead).
- **Disk-reading wrapper** — `test_ablation_summary_reads_aggregated_metrics_parquet`
  confirms `ablation_summary` reads `aggregated_metrics.parquet` and
  delegates to `factorial_effects` unchanged;
  `test_ablation_summary_missing_experiment_dir_raises` and
  `test_ablation_summary_missing_metric_column_raises` cover its two
  documented failure modes.
- **The Priority-3 manifest itself** —
  `test_priority3_manifest_loads`, `test_generate_scenarios_returns_8_cells_for_priority3_ablation`
  confirm the bundled `configs/experiments/priority3_ablation.yaml` expands
  to exactly the 8-cell (`platform` x `disturbance` x `masking`) matrix;
  `test_priority3_cells_have_independent_disturbance_and_masking_overrides`
  confirms all four `(disturbance, masking)` combinations are independently
  reachable (in particular `disturbance=off, masking=on` and
  `disturbance=on, masking=off`, the two combinations that would be
  impossible if the shared `disturbance:` config block were merged
  incorrectly); `test_one_priority3_ablation_cell_runs_via_run_simulation`
  smoke-runs one cell end-to-end through `run_simulation`.

## `tests/unit/test_sensitivity.py` (Milestone-7 verification)

Sobol-index correctness invariants (`experiments.sensitivity`; CLAUDE.md
"Sobol or equivalent variance-based analysis should be supported"):

- **Ishigami-function recovery** —
  `test_ishigami_first_order_recovered`, `test_ishigami_total_order_recovered`
  confirm `analyze_sobol` recovers the well-known analytic Ishigami-function
  first- and total-order indices within tolerance — the standard correctness
  check for a Sobol implementation;
  `test_ishigami_x3_negligible_first_order_but_real_total_order` confirms
  the classic Ishigami interaction signature (`x3` has near-zero first-order
  but nontrivial total-order, since it only matters through its interaction
  with `x1`); `test_ishigami_as_dataframe` checks the `SobolResult.as_dataframe()`
  tidy-table wrapper.
- **A dominant linear parameter has a larger index** —
  `test_linear_first_order_matches_total_order_no_interactions` (an additive
  linear model has no interactions, so first-order equals total-order per
  parameter) and `test_linear_dominant_parameter_has_larger_index` (a
  parameter with a larger linear coefficient gets a strictly larger Sobol
  index) are direct sanity checks on the estimator's ordering behavior.
- **Sampling correctness** — `test_sobol_sample_shapes`,
  `test_sobol_sample_within_bounds`,
  `test_sobol_sample_ab_matrices_swap_exactly_one_column` confirm
  `sobol_sample`'s `(A, B, AB)` matrices have the documented shapes, respect
  `bounds`, and that each `AB_i` differs from `A` in exactly column `i`;
  `test_sobol_sample_rejects_invalid_bounds` rejects a `high <= low` bound.
- **Determinism** — `test_sobol_sample_deterministic_with_same_seed`,
  `test_sobol_sample_different_seeds_differ`,
  `test_analyze_sobol_deterministic_with_same_seed` confirm identical
  `(bounds, n_base, seed)` reproduce identical samples/results, and a
  different seed produces different samples.
- **Degenerate-input safety** — `test_sobol_indices_zero_variance_returns_zero_indices`
  confirms a constant model output returns `0.0` indices rather than
  dividing by zero; `test_sobol_indices_shape_mismatch_raises` rejects
  mismatched `y_a`/`y_b` shapes.

## `tests/unit/test_pareto.py` (Milestone-7 verification)

Composite-loss, Pareto-dominance, and ranking-uncertainty invariants
(`metrics.pareto`; CLAUDE.md's "Multi-objective comparison" and Milestone-7's
"uncertainty in rankings is reported" acceptance criterion):

- **Composite loss is zero in the zero-error limit, and monotone in each
  term** — `test_composite_loss_zero_when_all_error_terms_zero` (all five
  error terms at their best-possible value gives `0.0`);
  `test_composite_loss_higher_occupancy_rmse_is_worse`,
  `test_composite_loss_lower_richness_recall_is_worse` confirm the loss
  strictly increases as either term worsens, holding the others fixed.
- **Hand-checked weighted sum** — `test_composite_loss_hand_checked_weighted_sum`
  confirms the exact weighted-sum formula (including the `abs()` on the
  signed bias terms and the `1 - richness_recall` complement) against an
  independently computed expected value.
- **Schema flexibility** — `test_composite_loss_handles_mean_suffixed_columns`
  (bare and `_mean`-suffixed input give identical results),
  `test_composite_loss_prefers_mean_suffix_when_both_present`,
  `test_composite_loss_skips_missing_terms` (a term with no underlying
  column contributes nothing, rather than being treated as a zero-valued,
  fully-weighted term), `test_composite_loss_accepts_pandas_series`.
- **Vectorized wrapper matches the per-row function** —
  `test_add_composite_loss_matches_per_row`,
  `test_add_composite_loss_empty_dataframe`.
- **Pareto dominance is the standard definition** —
  `test_is_dominated_strictly_better_point_dominates`,
  `test_is_dominated_equal_points_do_not_dominate` (an identical point does
  *not* dominate — dominance requires strict improvement in at least one
  objective), `test_is_dominated_mixed_minimize_sense` (per-objective
  minimize/maximize senses handled independently);
  `test_pareto_front_known_set` checks the non-dominated subset of a small
  hand-constructed point set; `test_pareto_front_order_invariant` confirms
  the returned front does not depend on input row order;
  `test_pareto_front_empty_input` handles the empty-DataFrame edge case.
- **Ranking uncertainty behaves as documented** —
  `test_ranking_uncertainty_clear_winner` (a platform with a much better
  metric gets `prob_best` near `1.0`); `test_ranking_uncertainty_near_tie_intermediate_probs`
  (near-identical metrics spread `prob_best` across platforms rather than
  concentrating on one); `test_ranking_uncertainty_deterministic_with_same_seed`;
  `test_ranking_uncertainty_prob_best_in_unit_interval` (bounds check, every
  group); `test_ranking_uncertainty_multiple_groups`,
  `test_ranking_uncertainty_empty_input`.

## `tests/integration/test_visualization.py` (Milestone-7 verification)

Phase-diagram/Pareto-front plotting and CLI invariants
(`visualization.phase_diagrams`; CLAUDE.md's phase-diagram/Pareto-analysis
requirements):

- **`plot_phase_diagram` produces a real, nonempty artifact** from either a
  `DataFrame` or a parquet path
  (`test_plot_phase_diagram_writes_nonempty_png_from_dataframe`,
  `test_plot_phase_diagram_accepts_parquet_path`); resolves bare and
  `factor_`-prefixed factor names, including one of each in the same call
  (`test_plot_phase_diagram_resolves_bare_and_prefixed_names`,
  `test_plot_phase_diagram_mixed_bare_and_prefixed_names`); rejects an
  unknown factor name (`test_plot_phase_diagram_unknown_factor_raises`) and
  a table missing `best_platform`
  (`test_plot_phase_diagram_missing_best_platform_column_raises`); handles a
  single-value factor axis (`test_plot_phase_diagram_single_value_axis`) and
  resolves duplicate-cell rows by mode
  (`test_plot_phase_diagram_multiple_rows_per_cell_takes_mode`).
- **`plot_pareto_front`** writes a nonempty PNG with or without a label
  column (`test_plot_pareto_front_writes_nonempty_png`,
  `test_plot_pareto_front_without_label_col`) and enforces its
  exactly-2-objectives contract
  (`test_plot_pareto_front_requires_exactly_two_objectives`).
- **CLI (`plot-phase-diagram`)** — success with default and explicit
  factor/output-path arguments
  (`test_cli_plot_phase_diagram_writes_default_figure`,
  `test_cli_plot_phase_diagram_explicit_factors_and_out`); clean
  `ERROR: ...` (non-zero exit, no traceback) on a missing
  `platform_comparison.parquet`, a missing output directory, or fewer than
  two auto-selectable `factor_*` columns
  (`test_cli_plot_phase_diagram_missing_parquet_fails_cleanly`,
  `test_cli_plot_phase_diagram_missing_dir_fails_cleanly`,
  `test_cli_plot_phase_diagram_too_few_factor_columns_fails_cleanly`).
- **matplotlib stays a lazy, optional import** —
  `test_visualization_package_import_does_not_eagerly_import_matplotlib`,
  `test_forest_acoustics_top_level_import_does_not_eagerly_import_matplotlib`
  run a fresh subprocess importing `forest_acoustics.visualization` /
  `forest_acoustics` and assert `matplotlib` is not in `sys.modules`
  afterward — confirms the package remains installable/importable without
  the `viz` extra.
- **Regression** — `test_version_option_still_works` confirms the new
  command did not disturb the pre-existing `--version` option.

## `test_analysis_limits.py` (Milestone-7 verification)

The dedicated Milestone-7 verification file, mapping the analysis layer to the
M7 acceptance criteria ("platform rankings can be traced to explicit causal
factors"; "uncertainty in rankings is reported") and math §18/§20:

- **Sobol recovers known variance structure** — an additive `3*x1 + 1*x2` gives
  first-order ≈ total-order (no interaction) with `x1` dominant; a pure
  interaction `x1*x2` gives total-order strictly above first-order.
- **Pareto front** — excludes dominated points, is order-invariant under row
  shuffling, and its members are mutually non-dominated.
- **Composite loss monotone** — increasing any single error term (occupancy
  RMSE, false-absence rate, |vertical bias|, |habitat-effect bias|, or lowering
  richness recall) strictly increases `composite_ecological_loss`; zero error
  gives zero loss.
- **Ablation traces causes** — `factorial_effects` recovers injected main
  effects and the interaction on a synthetic 2×2 design, and returns ~0 for a
  factor with no injected effect.
- **Ranking uncertainty reported** — a clear winner gets `prob_best`≈1; a
  near-tie splits probability in (0,1) summing to 1 (uncertainty is visible,
  not collapsed to a hard 0/1).
- **Visualization smoke** — `plot_phase_diagram`/`plot_pareto_front` write
  non-empty PNGs (Agg); the Pareto plot rejects ≠2 objectives.

## Milestone-8 verification: classifier error and structural robustness

Milestone 8's two additions — the config-gated classifier stage
(`sensors.classifier`) and the Priority-5 ranking-stability analysis
(`experiments.robustness`) — are covered by
`tests/unit/test_classifier_stage.py`,
`tests/integration/test_classifier_survey.py`, and
`tests/unit/test_robustness.py` (function-level and single-survey/
single-scenario checks), plus the dedicated
`tests/verification/test_robustness_limits.py` (the verification-layer
limiting-case complement, in the same spirit as
`test_disturbance_study_limits.py`/`test_analysis_limits.py` for Milestones
6/7): it re-derives the same invariants end-to-end through all three real
survey entry points (`run_static_survey`/`run_uav_survey`/`run_ugv_survey`)
together, across multiple seeds, rather than duplicating the single-survey/
single-function unit checks.

### Classifier-error invariants

- **Perfect classifier is a structural no-op, byte-identical to
  pre-Milestone-8 behavior** —
  `tests/unit/test_classifier_stage.py::test_perfect_path_labels` (every
  detected call keeps its true label, `-1` for every undetected call, for
  both `classifier_cfg=None` and `ClassifierCfg(mode="perfect")`) and
  `test_perfect_path_consumes_no_rng` (confirms the injected generator's
  next draw is unaffected — i.e. `apply_classifier` never touches `gen` on
  this path) at the function level;
  `tests/integration/test_classifier_survey.py`'s
  `test_static_survey_none_classifier_matches_explicit_perfect`,
  `test_uav_survey_none_classifier_matches_explicit_perfect`,
  `test_ugv_survey_none_classifier_matches_explicit_perfect` confirm the
  same at the full-survey level: `acoustics.classifier: null` (the implicit
  default every pre-Milestone-8 config has) and an explicit `mode: perfect`
  produce a bit-identical `DetectionHistory.y`, `n_detections`, and
  `n_calls`, for all three survey pipelines.
  `tests/verification/test_robustness_limits.py`'s
  `test_apply_classifier_perfect_path_is_true_species_where_detected`,
  `test_apply_classifier_perfect_path_consumes_no_rng`, and
  `test_perfect_classifier_survey_matches_none_across_all_platforms`
  re-derive the same two guarantees (no-op labeling, no RNG draw, and
  `None`-vs-`perfect` survey-level identity) across all three platforms in
  one parametrized sweep.
- **Imperfect classifier changes the detection history, and never
  increases it** — `test_classifier_stage.py`'s
  `test_imperfect_undetected_always_minus_one`,
  `test_imperfect_recall_drops_expected_fraction` (recall statistically
  matches the configured value within tolerance over 200,000 calls),
  `test_imperfect_confusion_relabels_expected_fraction` (confusion fraction
  and near-uniform relabel distribution over the other species, within
  tolerance), `test_imperfect_n_species_one_never_relabels` (no "different
  species" exists when `n_species == 1`, so no relabeling occurs regardless
  of `confusion`), `test_imperfect_deterministic_given_seed`, and
  `test_imperfect_no_negative_or_out_of_range_labels` pin down
  `apply_classifier`'s recall/confusion draw statistics and bounds directly.
  `test_classifier_survey.py`'s
  `test_*_survey_imperfect_classifier_does_not_increase_total_detections`
  (all three surveys) confirms `recall < 1` never increases the aggregated
  detection-history total relative to a perfect-classifier run at the same
  seed — the classifier stage can only drop or relabel, never add,
  detections' species credit.
  `tests/verification/test_robustness_limits.py`'s
  `test_imperfect_recall_only_never_increases_detection_history`
  (recall-only error, `confusion=0.0`: the classified-species set at every
  cell is a subset of the perfect run's, across all three surveys and two
  seeds, with at least one strict decrease observed),
  `test_imperfect_confusion_changes_history_without_inflating_true_positive_cells`
  (confusion actually changes the history for at least one survey/seed, and
  never inflates the count of cells where both the perfect and imperfect
  runs agree the true species is present), and
  `test_apply_classifier_statistical_behavior_recall_and_confusion_combined`
  (a combined recall + confusion large-sample statistical check, plus a
  determinism-given-seed check) extend this end-to-end and statistically.
- **`ClassifierCfg` validation** —
  `test_classifier_cfg_defaults_are_perfect`,
  `test_classifier_cfg_rejects_out_of_range_recall`,
  `test_classifier_cfg_rejects_out_of_range_confusion`,
  `test_classifier_cfg_rejects_unknown_field` confirm the schema's defaults
  and `[0, 1]` bounds on `recall`/`confusion`.

### Structural-robustness (ranking-stability) invariants

- **`ranking_stability` reports agreement, not just a raw table** —
  `tests/unit/test_robustness.py` builds a synthetic aggregated-metrics
  table with one group where the winning platform is the same at every
  perturbation level (`stable=True`) and one group where it flips
  (`stable=False`), and confirms `ranking_stability` recovers both flags
  correctly, along with the `winners` tuple and `winner_<level>` columns per
  group. `tests/verification/test_robustness_limits.py`'s
  `test_ranking_stability_all_groups_stable_when_winner_identical_across_levels`
  and `test_ranking_stability_flags_unstable_group_when_winner_flips` repeat
  this check as an explicit limiting-case invariant (all-stable and
  one-stable-one-flipping synthetic tables), confirming `winner_<level>`
  values, the `stable` flag per group, and `stability_fraction` (`1.0` when
  every group is stable, `0.5` — and `< 1.0` — when exactly one of two
  groups flips).
- **`stability_fraction` is the headline robustness number** — computed as
  the fraction of `stable=True` groups, in `[0, 1]`; `float("nan")` on an
  empty stability table (nothing to compute a fraction over), tested
  directly.
- **`robustness_summary` is a disk-reading wrapper** — reads
  `<experiment_dir>/aggregated_metrics.parquet` and delegates to
  `ranking_stability` unchanged; raises `FileNotFoundError` if that file is
  absent.
- **The Priority-5 manifest itself** — `tests/unit/test_robustness.py`
  confirms `configs/experiments/priority5_robustness.yaml` expands to
  exactly the 12-cell (`platform` x `propagation` x `classifier`) matrix via
  `generate_scenarios`, and smoke-runs one cell end to end through
  `run_simulation`.

## Coverage relative to CLAUDE.md's Priority-0/Milestone-2/3/4/6/7/8 list

| CLAUDE.md requirement | Covered by |
|---|---|
| received level decreases monotonically with distance | `test_propagation_limits.py` |
| detection probability increases with SNR | `test_detection_limits.py` |
| static stations do not move | `test_static_survey_limits.py` |
| continuous recording ≥ strict-subset schedule (temporal coverage) | `test_static_survey_limits.py` |
| identical seeds produce identical outputs | `test_static_survey_limits.py`, `test_uav_mission_limits.py`, `test_ugv_mission_limits.py` (survey level); `tests/regression/test_determinism.py` (engine/CLI level) |
| equal platform parameters → equal expected performance (Monte Carlo) | `test_occupancy_recovery.py` (as "more effort helps, on average") |
| combine acoustic power correctly, not by dB arithmetic | `test_propagation_limits.py` (`combine_levels_db`) |
| UAV returns before violating return reserve | `test_uav_mission_limits.py` |
| mode-dependent self-noise visible in outputs | `test_uav_mission_limits.py` |
| zero disturbance reproduces undisturbed call rates; recovery → baseline; larger recovery time slows return; disturbance ↓ with distance | `test_disturbance_limits.py` |
| UGV cannot cross impassable terrain; graph distance ≥ straight-line; unreachable → explicit failure | `test_traversability_limits.py` |
| UGV paths respect obstacles; disconnected targets reported; payload/sensor ablations possible | `test_ugv_mission_limits.py` |
| effective recording time matches closed form; fraction -> 1 in recovered limits; minimum settling time monotone | `test_disturbance_study_limits.py` |
| disturbance and masking toggle independently | `test_disturbance_study_limits.py`, `test_disturbance_wiring.py` |
| approach disturbance begins on radius entry, not only at the recording waypoint | `test_disturbance_wiring.py` |
| longer settling improves the effective-recording fraction ("interpretable recovery curves") | `test_disturbance_study_limits.py` |
| repeated exposures do not create invalid negative call rates (multi-pass); habituation attenuates amplitude | `test_disturbance_study_limits.py` |
| causal ablation recovers injected main effects/interactions; 2-level-only factors enforced | `tests/unit/test_ablation.py` |
| Sobol indices recover the analytic Ishigami function; dominant parameter gets a larger index; degenerate (zero-variance) input handled | `tests/unit/test_sensitivity.py` |
| composite ecological loss is zero at zero error and monotone in each term; Pareto dominance is the standard definition, order-invariant | `tests/unit/test_pareto.py` |
| uncertainty in rankings is reported (`prob_best` near 1.0 for a clear winner, spread across platforms for a near-tie) | `tests/unit/test_pareto.py` |
| phase-diagram/Pareto-front plotting produces real artifacts; `plot-phase-diagram` CLI fails cleanly; matplotlib stays optional | `tests/integration/test_visualization.py` |
| perfect classifier is a structural no-op (byte-identical), consumes no RNG draw | `tests/unit/test_classifier_stage.py`, `tests/integration/test_classifier_survey.py` |
| imperfect classifier's recall/confusion statistics match configured values; never increases detections relative to perfect | `tests/unit/test_classifier_stage.py`, `tests/integration/test_classifier_survey.py` |
| structural/parameter perturbation's effect on the winning platform is reported, with a headline stability fraction | `tests/unit/test_robustness.py` |
| reproducibility scripts run/aggregate/profile correctly and never write to the repository's `results/` directory | `tests/integration/test_scripts.py` |

Not yet covered (out of scope until the corresponding milestone lands):
cross-platform equal-budget ablations (Milestone 5's `budget` factor is a
reported label only, see `docs/architecture.md` — Milestone 7 added causal
ablation of `RunConfig`-level toggles like `disturbance`/`masking`, not
automatic budget-constrained ablation), speed/endurance/payload ablation via
`experiments.ablation`'s factorial machinery (documented future work — those
knobs are not yet `RunConfig`-level fields, see the module's own docstring),
automatic per-survey habituation/repeated-exposure tracking (the analytic
functions are tested directly; a survey does not yet call them across
repeated visits, see `docs/architecture.md`'s "Milestone 6 status"), and the
Priority-5 structural alternatives beyond classifier error and propagation-
parameter misspecification (alternative disturbance kernels, bout/two-state
calling, real geospatial rasters, trail-enhanced propagation, a second
propagation-model implementation, hybrid multi-platform coordination — see
`docs/extension_points.md` for the complete register of what remains a
documented extension point).

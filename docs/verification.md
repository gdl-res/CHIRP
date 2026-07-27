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

All 483 tests in the repository (unit, integration, regression,
verification) currently pass (`pytest`).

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

## Coverage relative to CLAUDE.md's Priority-0/Milestone-2/3/4 list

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

Not yet covered (out of scope until the corresponding milestone lands):
cross-platform equal-budget ablations (Milestone 5), and checkpoint/resume
determinism.

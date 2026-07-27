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

All 290 tests in the repository (unit, integration, regression,
verification) currently pass (`pytest`).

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

## Coverage relative to CLAUDE.md's Priority-0/Milestone-2 list

| CLAUDE.md requirement | Covered by |
|---|---|
| received level decreases monotonically with distance | `test_propagation_limits.py` |
| detection probability increases with SNR | `test_detection_limits.py` |
| static stations do not move | `test_static_survey_limits.py` |
| continuous recording ≥ strict-subset schedule (temporal coverage) | `test_static_survey_limits.py` |
| identical seeds produce identical outputs | `test_static_survey_limits.py` (survey level); `tests/regression/test_determinism.py` (engine/CLI level, outside this directory) |
| equal platform parameters → equal expected performance (Monte Carlo) | `test_occupancy_recovery.py` (as "more effort helps, on average") |
| combine acoustic power correctly, not by dB arithmetic | `test_propagation_limits.py` (`combine_levels_db`) |
| fully traversable / disconnected UGV map, zero UAV self-noise, equal-sensors ablation | not applicable yet — UAV/UGV are Milestone 3/4 |

Not yet covered (out of scope until the corresponding milestone lands):
UAV/UGV limiting cases (return-before-reserve-violation, impassable-terrain
routing, disconnected-graph handling), disturbance limiting cases (zero
disturbance leaves calling unchanged, recovery approaches baseline, larger
recovery time slows return to baseline), and checkpoint/resume
determinism.

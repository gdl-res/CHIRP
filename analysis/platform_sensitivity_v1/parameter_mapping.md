# Parameter mapping

What each factor in this programme actually changes, in repository terms: the
configuration path, the units, the nominal value, and — where the mapping is not
one-to-one — exactly what was interpolated and what was deliberately held fixed.

Written so that a reader can check that the mechanism named in a figure is the
mechanism the code changed. `scripts/validate_sensitivity_manifests.py` asserts
every row of the sweep tables below before any batch runs, and
`scripts/analyze_sensitivity.py` re-checks them against the realized output.

---

## 1. How platform parameters are swept at all

The experiment matrix merges arbitrary nested overrides into `RunConfig`, so
anything under `simulation.*`, `environment.*`, `community.*`, `acoustics.*`,
`disturbance.*` or `experiment.*` was already sweepable. Platform-internal
fields were not: `PlatformCfg` (`src/forest_acoustics/config/models.py`) held
only `enabled` and `config`, and `config` is a *path* to a separate YAML.

This programme adds one optional field:

```yaml
platforms:
  uav:
    enabled: true
    config: configs/platforms/uav_default.yaml
    overrides:                 # new
      self_noise_hover_db: 35.0
      dwell_s: 2400.0
```

`overrides` is deep-merged onto the loaded platform config at the top of
`prepare_platform_cfg` (`src/forest_acoustics/platforms/budget.py`) and
re-validated against the platform model, so a typo or an out-of-range value
fails loudly rather than being ignored. Semantics are "as if the platform YAML
said this".

Three consequences worth stating:

- **The latent truth is unaffected.** `platforms.*` is not in the truth digest
  (`src/forest_acoustics/simulation/truth.py`), so sweeping an override
  preserves the shared latent truth across factor levels — which is what lets
  every sweep be compared to the nominal reference on matched replications.
- **`sensor_regime: equal` and a sensor override are mutually exclusive.** The
  equal regime replaces the whole sensor with a common reference microphone and
  would silently discard a swept sensor value, so the combination raises.
- **A capped budget can still reduce a raised effort.** Overrides are applied
  first, but under `equal_total_cost` or `equal_human_labor` the effort scan
  prices the survey and reduces effort until the cap holds. Sweeps of station
  count are therefore reported against `realized_effort`, never the request.

The change is behaviour-preserving when no override is set: re-running a cell of
the existing corrected programme under the changed code reproduces it
**bit-identically** (`scripts/check_sensitivity_baseline.py`, 90/90 rows).

---

## 2. Sweep tables

### UAV self-noise (`factor_uav_noise`)

| level | offset (dB) | `self_noise_hover_db` | `self_noise_transit_db` | `self_noise_landed_db` |
|---|---:|---:|---:|---:|
| `noisen10` | −10 | 35.0 | 45.0 | 15.0 |
| `noisen5` | −5 | 40.0 | 50.0 | 20.0 |
| `noise0` (nominal) | 0 | 45.0 | 55.0 | 25.0 |
| `noise5` | +5 | 50.0 | 60.0 | 30.0 |
| `noise10` | +10 | 55.0 | 65.0 | 35.0 |

All three modes move together so the mode ordering (transit loudest, landed
quietest) is preserved. The UAV records in hover mode, so the hover value is the
one that sets the recording noise floor; every replication row reports it as
`realized_self_noise_recording_db`.

Platform self-noise enters the noise floor as a **power sum**, not an arithmetic
one: `combine_levels_db(ambient, sensor self-noise)` then combined again with
the platform term. It is applied only when `disturbance.masking` is true, which
is why this programme holds masking on — `disturbance.enabled: false` would
silence the rotors entirely and make the whole axis inert.

### UAV and UGV recording dwell (`factor_uav_dwell`, `factor_ugv_dwell`)

| level | multiplier | UAV `dwell_s` | UGV `dwell_s` |
|---|---:|---:|---:|
| `dwell0p5` | 0.5 | 300 | 900 |
| `dwell1` (nominal) | 1.0 | 600 | 1800 |
| `dwell2` | 2.0 | 1200 | 3600 |
| `dwell4` | 4.0 | 2400 | 7200 |

UGV `settling_time_s` (120 s nominal) is *not* swept here; it is a separate
mechanism and would confound dwell with approach behaviour.

### UGV payload advantage (`factor_ugv_payload`)

Interpolation weight `t` from an equal-quality single microphone to the nominal
payload-realistic array:

| level | `t` | `sensor.self_noise_db` | `sensor.array_gain_db` | `sensor.array_size` | `sensor_quality_gain_per_kg` | total SNR bonus (dB) |
|---|---:|---:|---:|---:|---:|---:|
| `payload0` | 0.00 | 20.0 | 0.00 | 1 | 0.000 | 0.00 |
| `payload0p25` | 0.25 | 18.5 | 2.25 | 4 | 0.125 | 2.88 |
| `payload0p5` | 0.50 | 17.0 | 4.50 | 4 | 0.250 | 5.75 |
| `payload0p75` | 0.75 | 15.5 | 6.75 | 4 | 0.375 | 8.63 |
| `payload1` | 1.00 | 14.0 | 9.00 | 4 | 0.500 | 11.50 |
| `payload1p5` | 1.50 | 11.0 | 13.50 | 4 | 0.750 | 17.25 |

The total SNR bonus is `array_gain_db + sensor_quality_gain_per_kg ×
payload_mass_kg`, which is exactly what the detection model applies, and is
reported per row as `realized_sensor_gain_db_total`.

Verified: `t = 1` reproduces `configs/platforms/ugv_array.yaml` exactly.

**Two deviations, both deliberate, both of which change how the axis should be
described:**

1. **Microphone count is a gate, not array physics.** `array_gain_db(sensor)`
   (`src/forest_acoustics/sensors/microphone.py`) returns the configured gain
   only when `array_size > 1`, and zero otherwise; `array_size` appears nowhere
   else in anything this programme reports, other than the excluded localization
   proxy. It is therefore set to 1 at `t = 0` and 4 elsewhere. **Do not describe
   this axis as beamforming or as an array-physics effect** — the model does not
   represent one. It is a sensor-quality substitution.
2. **Payload mass is held fixed at 5.0 kg.** Mass drives UGV speed and drive
   power independently of sensing, so interpolating it would confound the
   mechanism under test with a mobility cost. The consequence is that `t = 0` is
   an equal-*quality* microphone on the UGV's own mast (2.0 m) and passband
   (50–15000 Hz) — **not** the `sensor_regime: equal` reference microphone,
   which also changes the passband to 100–15000 Hz and the mounting height to
   1.5 m. Holding the geometry fixed is what isolates sensing; the two are not
   interchangeable and figures should not describe `t = 0` as "the equal-sensor
   regime".

The nominal plain `UGV` (self-noise 18.0 dB, no array, +2.5 dB payload gain)
does not lie on this line. It is marked on the axis rather than presented as a
level.

### Static station effort (`factor_static_effort`)

| level | multiplier | requested `n_stations` |
|---|---:|---:|
| `effort0p5` | 0.50 | 8 |
| `effort0p75` | 0.75 | 12 |
| `effort1` (nominal) | 1.00 | 16 |
| `effort1p25` | 1.25 | 20 |
| `effort1p5` | 1.50 | 24 |

All five round to distinct counts. Under `equal_calendar_time` (no cap) the
realized count equals the request. Under `equal_total_cost` or
`equal_human_labor` the effort scan may reduce it, and levels can collapse onto
one realized count — which is a finding about the budget, and is why the
figures plot `realized_effort`.

### Static attrition (`factor_attrition`)

`experiment.static_attrition_rate_per_day`, the rate of an exponential station
failure time over the survey window, at 0, 0.01, 0.025, 0.05, 0.10, 0.20, 0.30,
0.40, 0.50 day⁻¹. Set at experiment level rather than in the platform file, and
applied only to the static network — mobile platforms are unaffected, which is
why they are run once per duration and joined across all nine levels.

### Vegetation attenuation and path formulation

| factor | path | levels |
|---|---|---|
| `factor_attenuation` (Analyses 1, 2, 4) | `acoustics.veg_attenuation_db_per_m` | `none` = 0.0, `moderate` = 0.02 dB/m |
| `factor_propagation` (Analysis 3) | the same, plus `acoustics.vegetation_path_model` | 0.0 (shared), then {0.005, 0.01, 0.02, 0.04, 0.08} × {midpoint-canopy, path-integrated} |

At zero attenuation the two path formulations are identical by construction —
the canopy term multiplies by zero — so zero is simulated once and labelled
`veg0_shared`. Running it twice would double a row that must count once.

### Ambient noise (`factor_ambient`, Analysis 3 only)

`acoustics.ambient_noise.base_db` at 35.0 (the model's documented default,
stated explicitly rather than left implicit) and 41.0 dB.

### Survey duration (`factor_duration`)

`simulation.duration_s` at 86 400 (1 day), 604 800 (7 days), 2 592 000 (30
days). **This is the only swept factor that is part of the latent-truth digest**,
so the three durations legitimately have different latent truths. Platforms
remain paired within a duration.

### Scenario contexts (`factor_context`)

One factor carrying five attributes at once — community, temporal regime, survey
area, traversability, budget type (and, for the Analysis-4 stress cells, the
resource cap). The full cross would be 72 cells before any platform parameter is
swept. `scripts/sensitivity/design.py::CONTEXT_ATTRIBUTES` is the authoritative
mapping and is what the analysis code uses to recover the attributes for
faceting; the table is reproduced in `analysis_plan.md` §3.1.

Traversability adds one level beyond the corrected programme's ladder:

| level | `intercept` | `passable_threshold` | `obstacle_density` |
|---|---:|---:|---:|
| high | 3.0 | 0.40 | 0.05 |
| medium | 2.4 | 0.47 | 0.08 |
| low | 1.8 | 0.55 | 0.12 |
| **extreme** (new) | 1.2 | 0.63 | 0.18 |

The tight resource preset used by the Analysis-4 stress contexts is `max_cost`
800 and `max_labor_h` 6, against the calibrated 2200 and 19.

---

## 3. What is reported back per replication

Added by this programme so a swept parameter can be *shown* to have reached the
observation model rather than assumed to have:

| column | platform | meaning |
|---|---|---|
| `realized_self_noise_{hover,transit,landed}_db` | UAV | per-mode self-noise actually used |
| `realized_self_noise_recording_db` | UAV | the one that set the recording noise floor |
| `realized_dwell_s` | UAV, UGV | per-waypoint recording time |
| `realized_settling_time_s` | UGV | settling before recording |
| `realized_payload_mass_kg`, `realized_sensor_quality_gain_per_kg` | UGV | payload terms |
| `realized_sensor_self_noise_db`, `realized_sensor_array_size`, `realized_sensor_array_gain_db` | UGV, UAV, static | sensor as configured |
| `realized_sensor_gain_db_total` | UGV | the whole SNR bonus the detector applies |
| `realized_mast_height_m` | UGV | microphone height |
| `realized_n_stations`, `realized_occasions`, `realized_occasion_length_s`, `realized_duty_cycle`, `realized_attrition_rate_per_day` | static | network as configured |

Already present before this programme, and used unchanged: `requested_effort`,
`realized_effort`, `budget_cap_value`, `budget_utilization`, `realized_cost`,
`realized_labor_h`, `realized_recorded_audio_h`, `status`, `infeasible_reason`,
`truth_id`, `comparison_group_id`, and the `factor_*` columns.

---

## 4. Assumptions this mapping does not fix

Unchanged from the corrected model, and material to every result here:

- Resource rate constants, disturbance amplitude, radii and recovery time are
  plausible orderings, not measurements.
- The budget caps are calibrated to a 1-day pilot survey scale, not to real
  budgets.
- Static stations receive no deployment disturbance, an asymmetry in a
  mobile-versus-static comparison.
- Zero vegetation attenuation is the most UGV-favourable setting the model
  offers. That is precisely why attenuation is an outer factor in this
  programme rather than a fixed baseline.

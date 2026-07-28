# Extension points

CLAUDE.md's "Recommended repository structure" and Priority-5 ("structural
robustness") sections describe a larger set of structural alternatives and
modeling choices than any single milestone implements. This document is the
honest register CLAUDE.md's "transparent assumptions" and "avoid hidden
correction factors" principles call for, applied to *scope* rather than
*within-model simplification* (see `docs/assumptions.md` for the latter):
for each named structural alternative, whether it exists in the code today
as a configurable toggle/variant, or is still only a documented direction
for future work — and, in the latter case, exactly where in the existing
module layout it would plug in.

This is not a roadmap commitment or a promise of future implementation. It
is a map of the codebase's actual current extensibility, so a researcher
does not have to read every module docstring to find out.

## Implemented as a configuration toggle or variant

Each of these is real, runnable, config-gated behavior today — not merely
planned.

| Structural alternative | How it is toggled | Where it lives |
|---|---|---|
| Classifier error (perfect vs. imperfect automated classification) | `AcousticsCfg.classifier: ClassifierCfg \| None`, `mode: "perfect"\|"imperfect"` | `forest_acoustics.sensors.classifier.apply_classifier`, wired into `simulation.survey`/`uav_survey`/`ugv_survey`; manifest-driven via `configs/experiments/priority5_robustness.yaml`'s `classifier` factor |
| Propagation-parameter misspecification (not a second model *implementation* — see below) | `acoustics.veg_attenuation_db_per_m`, `acoustics.stochastic_sd_db` | `forest_acoustics.acoustics.propagation`/`attenuation`; manifest-driven via `priority5_robustness.yaml`'s `propagation` factor |
| Disturbance-kernel parameters (amplitude, radius, recovery time, vertical scale, approach radius, habituation rate) | `DisturbanceCfg.suppression_amplitude`/`radius_m`/`recovery_time_s`/`vertical_scale_m`/`approach_radius_m`/`habituation_rate` | `forest_acoustics.disturbance.exposure`/`recovery`/`suppression`/`repeated`; manifest-driven via `priority2_disturbance.yaml`, `priority3_ablation.yaml` |
| Traversability-field/graph-cost parameters (slope/roughness/vegetation/obstacle weights, passable threshold, obstacle density) | `EnvironmentCfg.traversability_params: TraversabilityCfg \| None` | `forest_acoustics.environment.traversability`; manifest-driven via `priority1_pilot.yaml`'s `traversability` factor |
| Payload/sensor-quality ablation (equal-sensor vs. payload-realistic) | `UGVCfg.sensor_quality_gain_per_kg` (`0.0` = equal-sensor), `SensorCfg.array_size`/`array_gain_db` | `forest_acoustics.platforms.payload`, `forest_acoustics.sensors.microphone` |
| Behavioral suppression vs. acoustic masking, toggled independently | `DisturbanceCfg.behavioral_suppression`, `DisturbanceCfg.masking` | `forest_acoustics.disturbance.suppression`, `simulation.uav_survey`/`ugv_survey`; manifest-driven via `priority3_ablation.yaml` |
| Budget type as a reported provenance label | `ExperimentCfg.budget_type`, a manifest's `budget` factor | `forest_acoustics.config.models.BudgetType`; **see the caveat below — this is a label, not an enforced constraint** |

## Documented extension points (not yet implemented)

Each of these is named in CLAUDE.md (either in the recommended repository
structure, the ecological/acoustic/platform data model, or the Priority-5
structural-robustness list) but has no runnable implementation in the
current codebase. Each row names the module or interface where it is
expected to plug in, based on CLAUDE.md's own recommended structure and the
current package layout.

| Extension point | Current state | Where it would plug in |
|---|---|---|
| Animal movement (individual sources moving between calls) | Not implemented; `forest_acoustics.ecology.__init__` docstring names "movement" as in scope, but no `ecology.movement` module exists (`place_sources` places a single fixed location per occupied site) | A new `forest_acoustics.ecology.movement` module (per CLAUDE.md's recommended structure), consumed by `generate_calls`/`place_sources` to update source position between call events |
| Bout / two-state (Markov) calling process | Not implemented; `forest_acoustics.ecology.calling.generate_calls` is a pure inhomogeneous Poisson process per source, no on/off bout state | `forest_acoustics.ecology.calling`, alongside the existing Poisson path — CLAUDE.md: "Optional bout behavior may use a two-state Markov model" |
| Trail or corridor bonuses (routing) and trail-enhanced propagation (acoustic) | Neither is implemented. `TraversabilityCfg` has slope/roughness/vegetation/obstacle penalty coefficients and `edge_*` graph-cost weights only — no trail/corridor bonus term exists in `forest_acoustics.environment.traversability`, and `forest_acoustics.acoustics.propagation`/`attenuation` has no path-dependent trail effect either | `forest_acoustics.environment.traversability` (a new bonus coefficient, per CLAUDE.md's "Traversability" section) and `forest_acoustics.acoustics.attenuation` (a new path-dependent term keyed on trail/corridor cells) |
| Real geospatial raster import (DEM, canopy-height raster) | Not implemented; `forest_acoustics.environment.terrain`/`canopy` only build synthetic (flat or correlated) fields; no `io.geospatial` module exists | A new `forest_acoustics.io.geospatial` module (per CLAUDE.md's recommended structure) feeding pre-built arrays into `environment.container.Environment` in place of the synthetic generators |
| Alternate propagation-model *implementations* (as opposed to parameter misspecification of the existing model) | Not implemented; `AcousticsCfg.propagation_model` is validated but remains an uninterpreted string — one fixed propagation pipeline runs regardless of its value | `forest_acoustics.acoustics.propagation`, dispatching on `propagation_model` to select among multiple model classes |
| Hybrid multi-platform coordination (`hybrid` platform, or static+UAV+UGV dispatched together within one run) | Not implemented; `simulation.engine.run_simulation` dispatches to exactly one of the static/UAV/UGV/stub survey paths per run, by precedence (see `docs/architecture.md`'s "Engine dispatch"); the Milestone-5 experiment matrix runs platforms in separate scenario cells, not combined within one run | `forest_acoustics.simulation.engine`'s dispatch logic, plus a `PlatformsCfg`-level notion of enabling more than one platform in a single run and merging their output rows |
| Habituation wired into a survey's exposure history | Config field and analytic function exist (`DisturbanceCfg.habituation_rate`, `forest_acoustics.disturbance.repeated.habituated_amplitude`) but neither `run_uav_survey` nor `run_ugv_survey` tracks a per-caller prior-exposure count to feed into it | `simulation.uav_survey`/`ugv_survey`, adding a per-(guild, site) visit counter threaded into `apply_suppression`'s amplitude argument |
| Enforced budget matching (equal cost/time/energy/labor/audio actually constraining resource use across platforms) | Not implemented; `ExperimentCfg.budget_type`/a manifest's `budget` factor is recorded into output provenance only. A matched network can be constructed *by hand* today via `forest_acoustics.platforms.energy.match_budget_n_stations`, but nothing automatically equalizes a scenario cell's resource use across platforms | `forest_acoustics.experiments.matrix`/`runner`, as a resource-matching step applied per scenario cell before `run_simulation` is called, keyed on `ExperimentCfg.budget_type` |
| Persistent displacement (animals permanently leaving a disturbed area) | Not implemented; no `disturbance.displacement` module exists yet (the package `__init__.py` docstring names "displacement" as in scope, but only `exposure`/`recovery`/`suppression`/`effective_recording`/`repeated` exist as files) — behavioral suppression only thins calls, it never moves a source | A new `forest_acoustics.disturbance.displacement` module, consumed by `ecology.movement` (itself also not yet implemented, see above) or by `place_sources` |
| Community-level ecological inference beyond richness/single-season occupancy | Not implemented; no `inference.community` module exists yet (the package `__init__.py` docstring names "community" as in scope, but only `detection_history`/`occupancy`/`richness` exist as files) | A new `forest_acoustics.inference.community` module |
| Full-spectrum ambient noise / non-omnidirectional sensor directivity | Not implemented; ambient noise is species-band level only (`AmbientNoiseCfg`), and `SensorCfg.directivity` is typed `Literal["omni"]` — no other value validates, and no `acoustics.directivity` module exists yet (CLAUDE.md's recommended structure names it as a later extension) | `forest_acoustics.environment.ambient_noise`, `forest_acoustics.sensors.microphone`, and a new `forest_acoustics.acoustics.directivity` module |

## A note on "structural alternative" versus "within-model simplification"

Some items above sit close to entries already logged in `docs/assumptions.md`
(e.g. the vertical-disturbance kernel's symmetric-Gaussian shape, or the
approach-disturbance constant-speed onset approximation). The distinction
this document draws is: `docs/assumptions.md` lists simplifications *within*
an implemented model (the model runs, but simplifies something);
this document lists things that do not run at all yet, regardless of
configuration. Read both together to understand what a result from this
simulator does and does not capture.

"""First-order matched-budget adjustment and sensor-regime substitution.

Applies the Priority-1 "Budget" {T,C} and "Sensor" {E,P} factors to a loaded
platform config (``StaticStationCfg``/``UAVCfg``/``UGVCfg``) just before a
survey runs. Both are explicit first-order approximations (CLAUDE.md
"Transparent assumptions").

Budget (PDF Priority-1 Budget factor):

- ``equal_time`` = equal calendar survey duration. Already enforced by the
  shared ``simulation.duration_s`` in the experiment base config, so the
  platform config is returned UNCHANGED here.
- ``equal_cost`` = equal total survey cost. A documented linear cost model
  scales each platform's primary effort count (static ``n_stations``; UAV/UGV
  ``n_waypoints``) so total cost matches :data:`TARGET_COST_UNITS`:
  ``cost = UNIT_COST[p] * N + OP_COST_PER_HOUR[p] * per_unit_hours * N``.
  The differing per-unit costs let a cheap static network deploy many recorders
  while a costly ground robot affords few visits at the *same* budget. This
  equalises one scalar cost proxy by scaling unit count; it is not a detailed
  logistics/labour model.

Sensor regime (PDF Priority-1 Sensor factor):

- ``payload`` = each platform's own (realistic) sensor; returned unchanged.
- ``equal`` = substitute a common reference microphone for every platform and
  remove the UGV payload sensor-quality advantage, isolating mobility from
  payload.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

from forest_acoustics.config import SensorCfg, deep_merge

if TYPE_CHECKING:
    from forest_acoustics.config import RunConfig

#: A platform config type (StaticStationCfg / UAVCfg / UGVCfg). The regime/budget
#: transforms return the same concrete type they receive.
_C = TypeVar("_C")

__all__ = [
    "OP_COST_PER_HOUR",
    "STATION_SETUP_H",
    "TARGET_COST_UNITS",
    "TARGET_LABOR_H",
    "UNIT_COST",
    "apply_area_scaling",
    "apply_budget",
    "apply_labor_budget",
    "apply_platform_overrides",
    "apply_sensor_regime",
    "matched_labor_count",
    "per_station_labor_h",
    "per_unit_recording_hours",
    "prepare_platform_cfg",
    "reference_sensor",
    "terrain_slowdown",
]

#: Target total cost for an ``equal_cost`` survey (arbitrary cost units).
TARGET_COST_UNITS: float = 5000.0

#: Cost of deploying one unit (station / waypoint visit) per platform. Ground
#: robots are the most expensive per visited site, static recorders the
#: cheapest -- a documented first-order assumption.
UNIT_COST: dict[str, float] = {"static": 100.0, "uav": 300.0, "ugv": 600.0}

#: Operating cost per recorded sensor-hour per platform.
OP_COST_PER_HOUR: dict[str, float] = {"static": 1.0, "uav": 5.0, "ugv": 3.0}

# --- Human-labour budget (equal_labor) -------------------------------------
# A static recorder must be physically carried to its site and later retrieved
# by a technician; that field-labour is the dominant survey cost in large,
# remote, or low-traversability terrain, and it scales with how far and how
# hard each site is to reach. A mobile platform reaches its sites autonomously,
# so its human labour is per-mission (launch / monitor / recover), not per-site.
# This is the "equal human labour" budget CLAUDE.md lists, as an explicit
# first-order model (person-hours), NOT a detailed logistics simulation.

#: Total field-labour budget for an ``equal_labor`` survey, in person-hours.
TARGET_LABOR_H: float = 14.0

#: Technician on-foot deploy/retrieve speed (m/s) on easy terrain.
WALK_SPEED_MS: float = 1.0

#: Fixed per-station handling labour (site prep, mounting, retrieval), in hours.
STATION_SETUP_H: float = 0.25

#: Mean technician travel distance to a site, as a fraction of landscape width
#: (a first-order proxy for "how spread out the sites are"): larger survey area
#: => farther sites => more labour per deployed recorder.
ACCESS_FRACTION: float = 0.4


def terrain_slowdown(run_cfg: RunConfig) -> float:
    """On-foot deployment slowdown factor from the landscape's traversability.

    ``1.0`` on trivial terrain, rising with obstacle density and the passability
    threshold (denser understory / more impassable ground makes a technician
    slower and forces detours). Mirrors the difficulty the UGV faces, applied to
    the human who must place/retrieve each static recorder.
    """
    trav = run_cfg.environment.traversability_params
    if trav is None:
        return 1.0
    obstacle = float(getattr(trav, "obstacle_density", 0.0) or 0.0)
    threshold = float(getattr(trav, "passable_threshold", 0.4) or 0.4)
    return 1.0 + 6.0 * obstacle + 4.0 * max(0.0, threshold - 0.4)


def per_station_labor_h(run_cfg: RunConfig) -> float:
    """Field-labour (person-hours) to deploy *and* retrieve one static recorder.

    ``STATION_SETUP_H`` handling plus a round-trip on-foot leg whose length
    scales with survey width and whose effort scales with
    :func:`terrain_slowdown`.
    """
    width_m = float(run_cfg.environment.width_m)
    round_trip_m = 2.0 * ACCESS_FRACTION * width_m
    travel_h = round_trip_m / WALK_SPEED_MS / 3600.0 * terrain_slowdown(run_cfg)
    return STATION_SETUP_H + travel_h


def matched_labor_count(run_cfg: RunConfig) -> int:
    """Static station count affordable under the ``equal_labor`` budget.

    ``floor(TARGET_LABOR_H / per_station_labor_h)``, at least 1. Falls sharply
    in large and/or low-traversability landscapes -- the regime where mobile
    platforms (which reach sites autonomously) are designed to be used.
    """
    per = per_station_labor_h(run_cfg)
    if per <= 0.0:
        return 1
    return max(1, int(TARGET_LABOR_H // per))


def reference_sensor() -> SensorCfg:
    """The common reference microphone used by the ``equal`` sensor regime.

    Matches ``configs/sensors/default.yaml`` (a single omnidirectional mic, no
    array gain), constructed inline so it does not depend on the process's
    working directory.
    """
    return SensorCfg(
        id="reference_equal",
        self_noise_db=20.0,
        sensitivity_db=0.0,
        passband_low_hz=100.0,
        passband_high_hz=15000.0,
        mounting_height_m=1.5,
        directivity="omni",
        array_size=1,
        array_gain_db=0.0,
    )


def per_unit_recording_hours(platform_type: str, cfg: object) -> float:
    """Recording sensor-hours contributed by ONE unit of the platform.

    Static: one station records ``occasions * occasion_length_s * duty_cycle``.
    UAV/UGV: one visited waypoint records ``dwell_s``. (For UAV/UGV this is the
    per-waypoint recording time; the number of waypoints is the scaled count.)
    """
    if platform_type == "static":
        return float(cfg.occasions * cfg.occasion_length_s * cfg.duty_cycle) / 3600.0  # type: ignore[attr-defined]
    # uav / ugv
    return float(cfg.dwell_s) / 3600.0  # type: ignore[attr-defined]


def _primary_count_field(platform_type: str) -> str:
    return "n_stations" if platform_type == "static" else "n_waypoints"


def matched_cost_count(platform_type: str, cfg: object) -> int:
    """Unit count so total cost ~= :data:`TARGET_COST_UNITS` (``equal_cost``).

    Solves ``TARGET = N * (UNIT_COST + OP_COST_PER_HOUR * per_unit_hours)`` for
    ``N`` and rounds to an int ``>= 1``.
    """
    per_unit_hours = per_unit_recording_hours(platform_type, cfg)
    per_unit_cost = UNIT_COST[platform_type] + OP_COST_PER_HOUR[platform_type] * per_unit_hours
    if per_unit_cost <= 0.0:
        return 1
    return max(1, round(TARGET_COST_UNITS / per_unit_cost))


def apply_budget(platform_type: str, cfg: _C, budget_type: str) -> _C:
    """Return `cfg` adjusted to the matched budget (see module docstring).

    ``equal_time`` (and any non-``equal_cost`` type) => unchanged. ``equal_cost``
    => scale the platform's primary count to hit the cost target.
    """
    if budget_type != "equal_cost":
        return cfg
    n = matched_cost_count(platform_type, cfg)
    return cfg.model_copy(update={_primary_count_field(platform_type): n})  # type: ignore[attr-defined]


def apply_sensor_regime(platform_type: str, cfg: _C, sensor_regime: str) -> _C:
    """Return `cfg` with the sensor regime applied (see module docstring).

    ``payload`` => unchanged. ``equal`` => a common reference sensor for every
    platform, and for the UGV a zeroed ``sensor_quality_gain_per_kg`` (removing
    the payload sensing advantage).
    """
    if sensor_regime != "equal":
        return cfg
    update: dict[str, object] = {"sensor": reference_sensor()}
    if platform_type == "ugv":
        update["sensor_quality_gain_per_kg"] = 0.0
    return cfg.model_copy(update=update)  # type: ignore[attr-defined]


def apply_area_scaling(platform_type: str, cfg: _C, run_cfg: RunConfig) -> _C:
    """Scale a mobile platform's candidate-waypoint count with survey area.

    The Priority-1 "survey area" factor grows the landscape while holding a
    platform's native capability fixed. A mobile platform samples *sequentially*
    (its reach is time-limited), so the set of candidate targets it plans across
    should span the region -- scaled by ``width_m / area_ref_width_m``. A static
    network samples *simultaneously* with a fixed hardware count, so ``static``
    is returned unchanged (the modelled mobile-vs-static asymmetry). Disabled
    (returns `cfg` unchanged) when ``experiment.area_ref_width_m`` is ``None``.

    Applied *before* :func:`apply_budget`, so under ``equal_time`` (budget is a
    no-op) the area-scaled ``n_waypoints`` survives, whereas ``equal_cost``
    subsequently overrides it with the cost-matched count.
    """
    area_ref = run_cfg.experiment.area_ref_width_m
    if area_ref is None or platform_type == "static":
        return cfg
    scale = run_cfg.environment.width_m / area_ref
    base_n = int(cfg.n_waypoints)  # type: ignore[attr-defined]
    scaled_n = max(1, round(base_n * scale))
    if scaled_n == base_n:
        return cfg
    return cfg.model_copy(update={"n_waypoints": scaled_n})  # type: ignore[attr-defined]


def apply_labor_budget(platform_type: str, cfg: _C, run_cfg: RunConfig) -> _C:
    """Return `cfg` adjusted to the ``equal_labor`` (human field-labour) budget.

    Only the static network is labour-limited per site: its ``n_stations`` is
    scaled to :func:`matched_labor_count` (few units in large / difficult
    terrain, where deploying each recorder on foot is costly). Mobile platforms
    reach sites autonomously, so their per-site human labour is negligible and
    their (area-scaled) ``n_waypoints`` is left unchanged -- the modelled
    asymmetry that lets a UAV out-cover a labour-limited static network in vast
    or hard terrain.
    """
    if platform_type != "static":
        return cfg
    n = matched_labor_count(run_cfg)
    return cfg.model_copy(update={"n_stations": n})  # type: ignore[attr-defined]


#: Override keys that :func:`apply_sensor_regime` would overwrite under the
#: ``equal`` sensor regime, which would silently discard the swept value.
_SENSOR_OVERRIDE_KEYS: frozenset[str] = frozenset({"sensor", "sensor_quality_gain_per_kg"})


def apply_platform_overrides(platform_type: str, cfg: _C, run_cfg: RunConfig) -> _C:
    """Deep-merge ``platforms.<platform_type>.overrides`` onto a loaded cfg.

    Semantics are "as if the platform YAML said this": the merged mapping is
    re-validated against the platform model, so an unknown or ill-typed field
    fails loudly (every platform model sets ``extra="forbid"``) rather than
    being silently ignored. Nested mappings merge key-by-key, so overriding
    ``sensor.self_noise_db`` leaves the rest of the sensor block intact.

    Raises:
        ValueError: if the overrides touch the sensor while
            ``experiment.sensor_regime`` is ``equal``.
            :func:`apply_sensor_regime` replaces the whole sensor with the
            common reference microphone in that regime, so the two settings
            express contradictory intent; failing here beats reporting a
            sweep whose swept parameter never reached the observation model.
    """
    overrides = getattr(run_cfg.platforms, platform_type).overrides
    if not overrides:
        return cfg
    if run_cfg.experiment.sensor_regime == "equal":
        clashing = sorted(_SENSOR_OVERRIDE_KEYS & set(overrides))
        if clashing:
            raise ValueError(
                f"platforms.{platform_type}.overrides sets {clashing}, but "
                "experiment.sensor_regime is 'equal', which replaces the sensor with "
                "the common reference microphone and would discard those values; "
                "set sensor_regime: payload for this scenario"
            )
    merged = deep_merge(cfg.model_dump(), overrides)  # type: ignore[attr-defined]
    validated: _C = type(cfg).model_validate(merged)  # type: ignore[attr-defined]
    return validated


def prepare_platform_cfg(platform_type: str, cfg: _C, run_cfg: RunConfig) -> _C:
    """Apply overrides, the sensor regime, area scaling, then the matched budget
    to a loaded platform cfg.

    Called by each survey right after it loads its
    ``StaticStationCfg``/``UAVCfg``/``UGVCfg``. Defaults (no ``overrides``,
    ``sensor_regime`` = ``payload``, ``area_ref_width_m`` = ``None``,
    ``budget_type`` = ``equal_time``) leave the config unchanged, so prior
    behavior is preserved.

    Overrides are applied *first* so that everything downstream sees them as
    the platform's own configuration. Under a capped budget the corrected
    model's effort scan may still reduce an overridden ``n_stations`` /
    ``n_waypoints``; that is intended, and the outcome is reported as
    ``realized_effort`` (which is what such a sweep must be plotted against,
    not the requested level).
    """
    cfg = apply_platform_overrides(platform_type, cfg, run_cfg)
    cfg = apply_sensor_regime(platform_type, cfg, run_cfg.experiment.sensor_regime)
    cfg = apply_area_scaling(platform_type, cfg, run_cfg)
    # Experiment-level static-attrition override (makes attrition a matrix factor).
    if platform_type == "static" and run_cfg.experiment.static_attrition_rate_per_day is not None:
        cfg = cfg.model_copy(  # type: ignore[attr-defined]
            update={"attrition_rate_per_day": run_cfg.experiment.static_attrition_rate_per_day}
        )
    budget_value = run_cfg.experiment.budget_type.value
    if budget_value == "equal_labor":
        cfg = apply_labor_budget(platform_type, cfg, run_cfg)
    else:
        cfg = apply_budget(platform_type, cfg, budget_value)
    return cfg

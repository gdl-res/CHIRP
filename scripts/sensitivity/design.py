"""Scenario contexts and factor grids for the platform-sensitivity program.

Single source of truth, imported by `scripts/gen_sensitivity_manifests.py` (to
write the manifests) and by the analysis code (to label and facet the results).
Keeping both sides on one definition is what stops a figure from claiming a
context the runs did not actually use.

Two structural choices are worth stating up front.

**Contexts are one factor, not five.** The experiment matrix takes the
Cartesian product of its factors, and the full cross of community x temporal x
area x traversability x budget is 72 cells before any platform parameter is
swept -- unaffordable once multiplied by 20 UAV or 24 UGV parameter cells. The
program therefore uses a named *fraction* of that cross, encoded as a single
``context`` factor. :data:`CONTEXT_ATTRIBUTES` recovers the individual
attributes for faceting, so nothing is lost at analysis time.

**Parameter sweeps run one platform, and borrow the rest.** The latent-truth
digest excludes everything under ``platforms``, ``acoustics``, ``disturbance``
and ``experiment`` (except ``experiment.support``), so a manifest that fixes the
environment, community, duration and master seed produces exactly the same
``truth_id`` set as any other manifest that fixes them the same way. The nominal
comparator platforms are therefore run once, in a reference manifest, and joined
to every sweep on ``truth_id`` rather than re-simulated inside each sweep cell.
This is the program's main compute saving, and it is why every manifest here
must share :data:`MASTER_SEED`.
"""

from __future__ import annotations

from typing import Any

#: Shared by every manifest in the program. The master seed is part of the
#: latent-truth digest, so a manifest that picks its own seed produces a
#: disjoint truth set and every reference join silently empties.
MASTER_SEED = 20260901

BASE_CONFIG = "configs/experiments/sensitivity_base.yaml"
OUTPUT_ROOT = "results/platform_sensitivity_v1"

# --------------------------------------------------------------------------
# Platforms
# --------------------------------------------------------------------------

STATIC_YAML = "configs/platforms/static_default.yaml"
UAV_YAML = "configs/platforms/uav_default.yaml"
UGV_YAML = "configs/platforms/ugv_default.yaml"
UGV_ARRAY_YAML = "configs/platforms/ugv_array.yaml"


def platform_block(
    *, static: bool = False, uav: bool = False, ugv_config: str | None = None
) -> dict[str, Any]:
    """A ``platforms`` override enabling exactly one platform.

    Deliberately sets no ``overrides`` key, so that a parameter-sweep level can
    contribute ``platforms.<p>.overrides`` independently and the two merge
    rather than one clobbering the other. Two sweep factors on the same
    platform (noise and dwell, say) likewise merge key-by-key.
    """
    block: dict[str, Any] = {
        "static": {"enabled": False},
        "uav": {"enabled": False},
        "ugv": {"enabled": False},
    }
    if static:
        block["static"] = {"enabled": True, "config": STATIC_YAML}
    if uav:
        block["uav"] = {"enabled": True, "config": UAV_YAML}
    if ugv_config:
        block["ugv"] = {"enabled": True, "config": ugv_config}
    return {"platforms": block}


#: Manuscript-facing platform names, keyed by the manifest's platform level.
PLATFORM_LABELS = {
    "static": "Static",
    "uav": "UAV",
    "ugv": "UGV",
    "ugv_array": "UGV array",
}

PLATFORM_LEVELS: dict[str, dict[str, Any]] = {
    "static": platform_block(static=True),
    "uav": platform_block(uav=True),
    "ugv": platform_block(ugv_config=UGV_YAML),
    "ugv_array": platform_block(ugv_config=UGV_ARRAY_YAML),
}

# --------------------------------------------------------------------------
# Scenario contexts
# --------------------------------------------------------------------------

_AREA = {
    "small": {"width_m": 400, "height_m": 400},
    "large": {"width_m": 2000, "height_m": 2000},
}

# Extends the corrected program's high/medium/low ladder by one step, to
# manufacture the operational infeasibility the corrected pilot produced too
# little of to analyse (34 infeasible replications in ~8000).
_TRAVERSABILITY = {
    "high": {"intercept": 3.0, "passable_threshold": 0.4, "obstacle_density": 0.05},
    "medium": {"intercept": 2.4, "passable_threshold": 0.47, "obstacle_density": 0.08},
    "low": {"intercept": 1.8, "passable_threshold": 0.55, "obstacle_density": 0.12},
    "extreme": {"intercept": 1.2, "passable_threshold": 0.63, "obstacle_density": 0.18},
}

_SPECIES = {
    "balanced": "configs/species/balanced.yaml",
    "cryptic": "configs/species/cryptic.yaml",
}

#: Deliberately tight caps, ~35% of the calibrated ones, chosen to push the
#: budget scan toward its no-feasible-solution branch for at least one platform.
_TIGHT_RESOURCES = {"max_cost": 800.0, "max_labor_h": 6.0}


def context_override(
    *,
    community: str,
    temporal: str,
    area: str,
    traversability: str,
    budget: str,
    resources: str = "calibrated",
) -> dict[str, Any]:
    """The nested override that realizes one named scenario context."""
    experiment: dict[str, Any] = {"budget_type": budget}
    if resources == "tight":
        experiment["resources"] = dict(_TIGHT_RESOURCES)
    return {
        "environment": {
            **_AREA[area],
            "traversability_params": dict(_TRAVERSABILITY[traversability]),
        },
        "community": {
            "species_config": _SPECIES[community],
            "temporal_regime": temporal,
        },
        "experiment": experiment,
    }


#: The attributes of every context, for faceting and for the parameter map.
#: Order matters only for presentation.
CONTEXT_ATTRIBUTES: dict[str, dict[str, str]] = {
    # --- CTX-A9: Analysis 1. A "diagonal + edges" fraction of the full cross:
    # `anchor` is the common reference, contexts 2/5/6 move one factor each,
    # 3/4 are the hard ecological + operational corner, and 7-9 add the two
    # capped budgets where they bind hardest.
    "anchor": dict(
        community="balanced", temporal="common", area="small",
        traversability="high", budget="equal_calendar_time",
    ),
    "rare_calls": dict(
        community="balanced", temporal="rare", area="small",
        traversability="high", budget="equal_calendar_time",
    ),
    "cryptic_hard": dict(
        community="cryptic", temporal="common", area="large",
        traversability="low", budget="equal_calendar_time",
    ),
    "cryptic_rare_hard": dict(
        community="cryptic", temporal="rare", area="large",
        traversability="low", budget="equal_calendar_time",
    ),
    "large_area": dict(
        community="balanced", temporal="common", area="large",
        traversability="high", budget="equal_calendar_time",
    ),
    "low_access": dict(
        community="balanced", temporal="common", area="small",
        traversability="low", budget="equal_calendar_time",
    ),
    "anchor_cost": dict(
        community="balanced", temporal="common", area="small",
        traversability="high", budget="equal_total_cost",
    ),
    "hard_cost": dict(
        community="cryptic", temporal="rare", area="large",
        traversability="low", budget="equal_total_cost",
    ),
    "hard_labor": dict(
        community="cryptic", temporal="rare", area="large",
        traversability="low", budget="equal_human_labor",
    ),
    # --- CTX-PROP4: Analysis 3. Area x traversability at a fixed community,
    # so receiver geometry and path length vary while the source field does not.
    "prop_small_high": dict(
        community="balanced", temporal="rare", area="small",
        traversability="high", budget="equal_calendar_time",
    ),
    "prop_small_low": dict(
        community="balanced", temporal="rare", area="small",
        traversability="low", budget="equal_calendar_time",
    ),
    "prop_large_high": dict(
        community="balanced", temporal="rare", area="large",
        traversability="high", budget="equal_calendar_time",
    ),
    "prop_large_low": dict(
        community="balanced", temporal="rare", area="large",
        traversability="low", budget="equal_calendar_time",
    ),
    # --- Analysis 4 stress. All on a capped budget, because the tight resource
    # preset binds nothing under `equal_calendar_time` (which has no cap).
    "stress_low_calibrated": dict(
        community="balanced", temporal="common", area="large",
        traversability="low", budget="equal_human_labor", resources="calibrated",
    ),
    "stress_low_tight": dict(
        community="balanced", temporal="common", area="large",
        traversability="low", budget="equal_human_labor", resources="tight",
    ),
    "stress_extreme_calibrated": dict(
        community="balanced", temporal="common", area="large",
        traversability="extreme", budget="equal_human_labor", resources="calibrated",
    ),
    "stress_extreme_tight": dict(
        community="balanced", temporal="common", area="large",
        traversability="extreme", budget="equal_human_labor", resources="tight",
    ),
    # Separates traversability from area: same extreme terrain, short distances.
    "stress_small_extreme": dict(
        community="balanced", temporal="common", area="small",
        traversability="extreme", budget="equal_human_labor", resources="calibrated",
    ),
    # Separates the resource cap from terrain: easy terrain, tight budget.
    "stress_large_high_tight": dict(
        community="balanced", temporal="common", area="large",
        traversability="high", budget="equal_human_labor", resources="tight",
    ),
}

CONTEXT_LEVELS: dict[str, dict[str, Any]] = {
    name: context_override(**attrs) for name, attrs in CONTEXT_ATTRIBUTES.items()
}

#: Analysis 1's context set (spec Stage A: both communities, both temporal
#: regimes, both areas, all three budgets, high and low traversability).
CTX_A9 = [
    "anchor", "rare_calls", "cryptic_hard", "cryptic_rare_hard", "large_area",
    "low_access", "anchor_cost", "hard_cost", "hard_labor",
]

#: Analysis 2's context set, a subset of CTX-A9 so the 1-day attrition runs
#: share truth blocks with Analysis 1 rather than generating their own.
CTX_ATTR3 = ["cryptic_rare_hard", "anchor", "large_area"]

#: Analysis 2's 30-day tier, reduced because a 30-day cell costs ~30x a 1-day
#: one. Keeps the hard corner and the easy control.
CTX_ATTR_D30 = ["cryptic_rare_hard", "anchor"]

CTX_PROP4 = ["prop_small_high", "prop_small_low", "prop_large_high", "prop_large_low"]

CTX_STRESS = [
    "stress_low_calibrated", "stress_low_tight",
    "stress_extreme_calibrated", "stress_extreme_tight",
    "stress_small_extreme", "stress_large_high_tight",
]

# --------------------------------------------------------------------------
# Parameter sweeps
# --------------------------------------------------------------------------

#: Nominal UAV self-noise, per mode (configs/platforms/uav_default.yaml).
UAV_NOMINAL_NOISE_DB = {"hover": 45.0, "transit": 55.0, "landed": 25.0}
UAV_NOMINAL_DWELL_S = 600.0
UGV_NOMINAL_DWELL_S = 1800.0
STATIC_NOMINAL_STATIONS = 16

#: dB offsets applied to *all three* UAV self-noise modes. Negative is quieter.
#: Recording is in hover mode, so the hover value is the one that sets the
#: recording noise floor; the others move with it so the mode ordering holds.
UAV_NOISE_OFFSETS_DB = [-10.0, -5.0, 0.0, 5.0, 10.0]
DWELL_MULTIPLIERS = [0.5, 1.0, 2.0, 4.0]
STATIC_EFFORT_MULTIPLIERS = [0.5, 0.75, 1.0, 1.25, 1.5]

#: Payload interpolation weights. 0 = equal-quality sensor, 1 = the nominal
#: payload-realistic array (reproduces configs/platforms/ugv_array.yaml
#: exactly), 1.5 = the same physical advantage extrapolated.
PAYLOAD_WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]


def level_name(prefix: str, value: float) -> str:
    """A YAML-safe, sortable level name (``n10``, ``x0p5``, ``p075``)."""
    text = f"{abs(value):g}".replace(".", "p")
    sign = "n" if value < 0 else ""
    return f"{prefix}{sign}{text}"


UAV_NOISE_LEVELS: dict[str, dict[str, Any]] = {
    level_name("noise", offset): {
        "platforms": {
            "uav": {
                "overrides": {
                    f"self_noise_{mode}_db": nominal + offset
                    for mode, nominal in UAV_NOMINAL_NOISE_DB.items()
                }
            }
        }
    }
    for offset in UAV_NOISE_OFFSETS_DB
}

UAV_DWELL_LEVELS: dict[str, dict[str, Any]] = {
    level_name("dwell", mult): {
        "platforms": {"uav": {"overrides": {"dwell_s": UAV_NOMINAL_DWELL_S * mult}}}
    }
    for mult in DWELL_MULTIPLIERS
}

UGV_DWELL_LEVELS: dict[str, dict[str, Any]] = {
    level_name("dwell", mult): {
        "platforms": {"ugv": {"overrides": {"dwell_s": UGV_NOMINAL_DWELL_S * mult}}}
    }
    for mult in DWELL_MULTIPLIERS
}


def payload_sensor_override(weight: float) -> dict[str, Any]:
    """Sensor parameters at payload interpolation `weight`.

    Interpolates linearly from an equal-quality single microphone to the
    nominal payload-realistic array, over the three parameters that actually
    reach the detection model::

        self_noise_db              20.0 - 6.0 * t     (20 -> 14)
        array_gain_db               9.0 * t           ( 0 ->  9)
        sensor_quality_gain_per_kg  0.5 * t           ( 0 -> 0.5, i.e. 0 -> 2.5 dB
                                                       at the nominal 5 kg payload)

    ``array_size`` is a gate, not array physics: the model returns
    ``array_gain_db`` only when ``array_size > 1`` and otherwise zero
    (:func:`forest_acoustics.sensors.microphone.array_gain_db`), and the count
    itself enters nothing else that this program reports. It is therefore set
    to 1 at ``t == 0`` and 4 elsewhere, matching the nominal array, rather than
    being interpolated as though microphone count were a continuous quantity.

    ``payload_mass_kg`` is deliberately *not* interpolated: mass also drives
    UGV speed and power, so moving it would confound the sensing mechanism
    under test with a mobility cost. The consequence is that ``t = 0`` is an
    equal-*quality* microphone on the UGV's own mast and passband, not the
    ``sensor_regime: equal`` reference microphone (which also changes passband
    and mounting height); holding the geometry fixed is what isolates sensing.
    """
    return {
        "sensor_quality_gain_per_kg": 0.5 * weight,
        "sensor": {
            "self_noise_db": 20.0 - 6.0 * weight,
            "array_size": 1 if weight == 0.0 else 4,
            "array_gain_db": 9.0 * weight,
        },
    }


UGV_PAYLOAD_LEVELS: dict[str, dict[str, Any]] = {
    level_name("payload", weight): {
        "platforms": {"ugv": {"overrides": payload_sensor_override(weight)}}
    }
    for weight in PAYLOAD_WEIGHTS
}

STATIC_EFFORT_LEVELS: dict[str, dict[str, Any]] = {
    level_name("effort", mult): {
        "platforms": {
            "static": {"overrides": {"n_stations": round(STATIC_NOMINAL_STATIONS * mult)}}
        }
    }
    for mult in STATIC_EFFORT_MULTIPLIERS
}

#: The same effort ladder under random rather than grid placement.
#:
#: Needed because grid placement makes station *count* and station *geometry*
#: one factor: 16 stations is a 4x4 lattice, 20 is 4x5, 24 is 5x5 less one, and
#: those lattices sample a spatially-correlated landscape differently. Measured
#: in this programme, the effect is not small -- in the `cryptic_hard` context a
#: 16-station grid reaches 11 of 12 guilds in some replications while a
#: 20-station grid never exceeds 9, so the response to "more effort" is not even
#: monotone. Random placement breaks the count/geometry confound, so running
#: both arms separates "more stations" from "a differently-shaped array"; the
#: grid arm alone cannot.
STATIC_EFFORT_RANDOM_LEVELS: dict[str, dict[str, Any]] = {
    name: {
        "platforms": {
            "static": {
                "overrides": {
                    **override["platforms"]["static"]["overrides"],
                    "placement": "random",
                }
            }
        }
    }
    for name, override in STATIC_EFFORT_LEVELS.items()
}

# --------------------------------------------------------------------------
# Environment / propagation factors
# --------------------------------------------------------------------------

#: Vegetation attenuation as an outer factor on Analyses 1, 2 and 4. `none`
#: reproduces the corrected program's setting (and is the most UGV-favourable
#: the model offers); `moderate` is the reference forest value.
ATTENUATION_LEVELS: dict[str, dict[str, Any]] = {
    "none": {"acoustics": {"veg_attenuation_db_per_m": 0.0}},
    "moderate": {"acoustics": {"veg_attenuation_db_per_m": 0.02}},
}

#: Analysis 3's propagation grid: magnitude x path formulation. At zero
#: attenuation the two formulations are identical by construction (the canopy
#: term multiplies by zero), so zero appears once rather than twice -- running
#: it under both labels would double a row that must count once.
PROPAGATION_MAGNITUDES = [0.0, 0.005, 0.01, 0.02, 0.04, 0.08]
PATH_MODELS = {
    "midpoint": "midpoint_canopy_attenuation",
    "path_integrated": "path_integrated_vegetation",
}


def _propagation_levels() -> dict[str, dict[str, Any]]:
    levels: dict[str, dict[str, Any]] = {
        "veg0_shared": {
            "acoustics": {
                "veg_attenuation_db_per_m": 0.0,
                "vegetation_path_model": PATH_MODELS["midpoint"],
            }
        }
    }
    for path_name, path_model in PATH_MODELS.items():
        for veg in PROPAGATION_MAGNITUDES:
            if veg == 0.0:
                continue
            levels[level_name(f"{path_name}_veg", veg)] = {
                "acoustics": {
                    "veg_attenuation_db_per_m": veg,
                    "vegetation_path_model": path_model,
                }
            }
    return levels


PROPAGATION_LEVELS = _propagation_levels()

#: Ambient-noise conditions for Analysis 3's attenuation x noise interaction.
#: 35 dB is the model's documented default; +6 dB is a materially louder
#: forest. Stated explicitly at both levels so neither is an implicit default.
AMBIENT_NOISE_LEVELS: dict[str, dict[str, Any]] = {
    "default": {"acoustics": {"ambient_noise": {"base_db": 35.0}}},
    "loud": {"acoustics": {"ambient_noise": {"base_db": 41.0}}},
}

# --------------------------------------------------------------------------
# Attrition and duration
# --------------------------------------------------------------------------

#: The spec's starting grid. Adaptive refinement adds midpoints around each
#: Static-UGV crossover until the bracket is no wider than 0.025.
ATTRITION_PROBABILITIES = [0.0, 0.01, 0.025, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50]

ATTRITION_LEVELS: dict[str, dict[str, Any]] = {
    level_name("a", p): {"experiment": {"static_attrition_rate_per_day": p}}
    for p in ATTRITION_PROBABILITIES
}

#: Adaptive-refinement levels, added after the screening grid located the
#: Static-UGV crossovers. The specification asks that each crossover be
#: bracketed to no wider than 0.025; the screening grid leaves brackets of 0.05
#: to 0.10 above an attrition of 0.05, so these midpoints fill that range to a
#: uniform 0.025 spacing. Below 0.05 the screening grid is already fine enough.
#:
#: Only the static network needs these runs. Attrition reaches no other
#: platform, so the mobile comparators are reused from the existing reference
#: manifests by joining on the shared latent truth.
ATTRITION_REFINE_PROBABILITIES = [
    0.075, 0.125, 0.150, 0.175, 0.225, 0.250, 0.275,
    0.325, 0.350, 0.375, 0.425, 0.450, 0.475,
]

ATTRITION_REFINE_LEVELS: dict[str, dict[str, Any]] = {
    level_name("a", p): {"experiment": {"static_attrition_rate_per_day": p}}
    for p in ATTRITION_REFINE_PROBABILITIES
}

#: Every attrition level the programme evaluates, screening plus refinement.
ALL_ATTRITION_PROBABILITIES = sorted(
    ATTRITION_PROBABILITIES + ATTRITION_REFINE_PROBABILITIES
)

DURATION_LEVELS: dict[str, dict[str, Any]] = {
    "d1": {"simulation": {"duration_s": 86400}},
    "d7": {"simulation": {"duration_s": 604800}},
    "d30": {"simulation": {"duration_s": 2592000}},
}

#: Held at the corrected program's Stage-C level: masking ON with zero
#: behavioural suppression amplitude. NOT `disturbance.enabled: false`, which
#: is a master switch that also silences platform self-noise (~8x the UAV's
#: detections in the corrected pilot) and would make the UAV noise sweep inert.
DISTURBANCE_NONE = {
    "disturbance": {
        "enabled": True,
        "behavioral_suppression": True,
        "masking": True,
        "suppression_amplitude": 0.0,
        "model": "legacy_impulse",
    }
}

ALL_LEVELS: dict[str, dict[str, dict[str, Any]]] = {
    "platform": PLATFORM_LEVELS,
    "context": CONTEXT_LEVELS,
    "attenuation": ATTENUATION_LEVELS,
    "uav_noise": UAV_NOISE_LEVELS,
    "uav_dwell": UAV_DWELL_LEVELS,
    "ugv_dwell": UGV_DWELL_LEVELS,
    "ugv_payload": UGV_PAYLOAD_LEVELS,
    "static_effort": STATIC_EFFORT_LEVELS,
    "static_effort_random": STATIC_EFFORT_RANDOM_LEVELS,
    "propagation": PROPAGATION_LEVELS,
    "ambient": AMBIENT_NOISE_LEVELS,
    "attrition": {**ATTRITION_LEVELS, **ATTRITION_REFINE_LEVELS},
    "duration": DURATION_LEVELS,
}

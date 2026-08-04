"""Generate the corrected (science_model_version: v2) validation manifests.

CORRECTIVE_IMPLEMENTATION_PLAN_REVISED.md section 17 (reduced corrected
validation program), WP8. Writes configs/experiments/corrected_*.yaml.

Every manifest is emitted twice-usable: the same factor grid is run once under
`corrected_base.yaml` (v2) and once under `corrected_legacy_base.yaml`
(legacy_v1) so the legacy-vs-corrected comparison is at *identical* factor
settings rather than against the differently-gridded results/program tiers.
"""

from __future__ import annotations

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "configs" / "experiments"

# --------------------------------------------------------------------------
# Shared factor-level definitions.
# --------------------------------------------------------------------------


def _platform(static: bool = False, uav: bool = False, ugv_config: str | None = None):
    return {
        "platforms": {
            "static": (
                {"enabled": True, "config": "configs/platforms/static_default.yaml"}
                if static
                else {"enabled": False}
            ),
            "uav": (
                {"enabled": True, "config": "configs/platforms/uav_default.yaml"}
                if uav
                else {"enabled": False}
            ),
            "ugv": (
                {"enabled": True, "config": ugv_config}
                if ugv_config
                else {"enabled": False}
            ),
        }
    }


PLATFORM_LEVELS = {
    "static": _platform(static=True),
    "uav": _platform(uav=True),
    "ugv": _platform(ugv_config="configs/platforms/ugv_default.yaml"),
    "ugv_array": _platform(ugv_config="configs/platforms/ugv_array.yaml"),
}

AREA_LEVELS = {
    "small": {"environment": {"width_m": 400, "height_m": 400}},
    "large": {"environment": {"width_m": 2000, "height_m": 2000}},
}

TRAVERSABILITY_LEVELS = {
    "high": {
        "environment": {
            "traversability_params": {
                "intercept": 3.0,
                "passable_threshold": 0.4,
                "obstacle_density": 0.05,
            }
        }
    },
    "medium": {
        "environment": {
            "traversability_params": {
                "intercept": 2.4,
                "passable_threshold": 0.47,
                "obstacle_density": 0.08,
            }
        }
    },
    "low": {
        "environment": {
            "traversability_params": {
                "intercept": 1.8,
                "passable_threshold": 0.55,
                "obstacle_density": 0.12,
            }
        }
    },
}

COMMUNITY_LEVELS = {
    "balanced": {"community": {"species_config": "configs/species/balanced.yaml"}},
    "cryptic": {"community": {"species_config": "configs/species/cryptic.yaml"}},
}

TEMPORAL_LEVELS = {
    "common": {"community": {"temporal_regime": "common"}},
    "rare": {"community": {"temporal_regime": "rare"}},
}

SENSOR_LEVELS = {
    "equal": {"experiment": {"sensor_regime": "equal"}},
    "payload": {"experiment": {"sensor_regime": "payload"}},
}

# Corrected budget names (plan section 9.7). `equal_calendar_time` has no
# realized cap -- every platform simply gets the same survey window -- while
# the other two are hard caps on realized cost / realized labour.
BUDGET_LEVELS = {
    "equal_calendar_time": {"experiment": {"budget_type": "equal_calendar_time"}},
    "equal_total_cost": {"experiment": {"budget_type": "equal_total_cost"}},
    "equal_human_labor": {"experiment": {"budget_type": "equal_human_labor"}},
}

# The legacy proxies that the corrected budgets replace, in the same order, so
# a legacy-vs-corrected comparison holds the *intent* of the budget fixed.
LEGACY_BUDGET_LEVELS = {
    "equal_calendar_time": {"experiment": {"budget_type": "equal_time"}},
    "equal_total_cost": {"experiment": {"budget_type": "equal_cost"}},
    "equal_human_labor": {"experiment": {"budget_type": "equal_labor"}},
}

DURATION_LEVELS = {
    "d1": {"simulation": {"duration_s": 86400}},
    "d7": {"simulation": {"duration_s": 604800}},
    "d30": {"simulation": {"duration_s": 2592000}},
}

ATTRITION_LEVELS = {
    "none": {"experiment": {"static_attrition_rate_per_day": 0.0}},
    "mod": {"experiment": {"static_attrition_rate_per_day": 0.3}},
    "high": {"experiment": {"static_attrition_rate_per_day": 0.5}},
}

# Behavioral disturbance levels. `corrected` switches on the WP3
# trajectory-state model, whose approach phase accumulates rather than decays.
#
# EXPLORATORY VALUES: A = 0.7 means a caller under sustained full exposure
# retains exp(-0.7) ~ 0.5 of its call rate. Radii and tau are plausible
# orderings, not field calibration; any result sensitive to them is a
# sensitivity, not a finding.
_CORRECTED_DISTURBANCE = {
    "enabled": True,
    "behavioral_suppression": True,
    "masking": True,
    "model": "trajectory_state",
    "suppression_amplitude": 0.7,
    "radius_m": 100.0,
    "approach_radius_m": 200.0,
    "recovery_time_s": 600.0,
    "vertical_scale_m": 20.0,
}

DISTURBANCE_LEVELS = {
    # NOT "everything off": acoustic masking by platform self-noise stays ON.
    # `disturbance.enabled: false` would also silence the UAV's rotors, which
    # is not a disturbance baseline but a different (and far kinder) sensing
    # model -- in the Stage-B pilot it changed UAV detections by ~8x. This
    # level is exactly what the legacy program ran (masking on, amplitude 0),
    # so it is also what makes the legacy reference runs a faithful control.
    "none": {
        "disturbance": {
            "enabled": True,
            "behavioral_suppression": True,
            "masking": True,
            "suppression_amplitude": 0.0,
            "model": "legacy_impulse",
        }
    },
    "corrected": {"disturbance": dict(_CORRECTED_DISTURBANCE)},
    # Behavioral disturbance on, masking off: the two mechanisms must be
    # separable (plan section 8.1), and this level is what demonstrates it in
    # the pilot rather than only in a unit test.
    "no_masking": {"disturbance": {**_CORRECTED_DISTURBANCE, "masking": False}},
}

STOCHASTIC_LEVELS = {
    "deterministic": {"acoustics": {"stochastic_sd_db": 0.0}},
    "default": {"acoustics": {"stochastic_sd_db": 2.0}},
}

# Vegetation excess attenuation. The pilot base leaves this at the schema
# default of 0.0 dB/m -- as the legacy program did -- which makes propagation
# pure spherical spreading and makes the canopy-cover path model multiply by
# zero. The propagation subset therefore has to switch it on, or the two
# structural formulations are identical by construction (they were: p_detect
# agreed to 12 significant figures).
#
# Values reused from `configs/experiments/priority5_robustness.yaml`, which
# already treats 0.02 and 0.1 dB/m as its moderate and strong forest levels.
VEGETATION_LEVELS = {
    "moderate": {"acoustics": {"veg_attenuation_db_per_m": 0.02}},
    "strong": {"acoustics": {"veg_attenuation_db_per_m": 0.1}},
}

PROPAGATION_LEVELS = {
    "midpoint": {"acoustics": {"vegetation_path_model": "midpoint_canopy_attenuation"}},
    "path_integrated": {
        "acoustics": {"vegetation_path_model": "path_integrated_vegetation"}
    },
}

ALL_LEVELS = {
    "platform": PLATFORM_LEVELS,
    "area": AREA_LEVELS,
    "traversability": TRAVERSABILITY_LEVELS,
    "community": COMMUNITY_LEVELS,
    "temporal": TEMPORAL_LEVELS,
    "sensor": SENSOR_LEVELS,
    "budget": BUDGET_LEVELS,
    "duration": DURATION_LEVELS,
    "attrition": ATTRITION_LEVELS,
    "disturbance": DISTURBANCE_LEVELS,
    "propagation": PROPAGATION_LEVELS,
    "vegetation": VEGETATION_LEVELS,
    "stochastic": STOCHASTIC_LEVELS,
}


def manifest(
    name: str,
    *,
    header: str,
    factors: dict[str, list[str]],
    replications: int,
    master_seed: int,
    base: str,
    output_dir: str,
    level_overrides: dict[str, dict[str, dict]] | None = None,
) -> None:
    levels: dict[str, dict[str, dict]] = {}
    for factor, chosen in factors.items():
        source = (level_overrides or {}).get(factor) or ALL_LEVELS[factor]
        levels[factor] = {lvl: source[lvl] for lvl in chosen}

    doc = {
        "name": name,
        "base_config": base,
        "output_dir": output_dir,
        "replications": replications,
        "master_seed": master_seed,
        "factors": factors,
        "levels": levels,
    }
    path = OUT / f"{name}.yaml"
    with open(path, "w", encoding="utf-8") as f:
        f.write(header.rstrip() + "\n\n")
        yaml.safe_dump(doc, f, sort_keys=False, default_flow_style=False)
    n_cells = 1
    for chosen in factors.values():
        n_cells *= len(chosen)
    print(f"{path.name:38s} {n_cells:4d} cells x {replications:3d} reps")


V2_BASE = "configs/experiments/corrected_base.yaml"
LEGACY_BASE = "configs/experiments/corrected_legacy_base.yaml"

# One manifest definition, emitted against both bases. `suffix`/`base`/`seed`
# differ; the factor grid does not, which is what makes the two runs paired at
# the cell level.
DEFS = [
    dict(
        stem="a_smoke",
        header="""\
# Stage A -- corrected-model smoke (CORRECTIVE_IMPLEMENTATION_PLAN_REVISED.md
# section 17). Tiny landscape, one day, all three platforms against one shared
# latent truth, no disturbance, equal sensors, deterministic propagation
# (stochastic_sd_db: 0 in the base). Purpose is that the corrected pipeline
# runs end to end and is reproducible -- not any scientific claim.""",
        factors={
            "platform": ["static", "uav", "ugv"],
            "disturbance": ["none"],
            "sensor": ["equal"],
            "area": ["small"],
            "budget": ["equal_calendar_time"],
            "stochastic": ["deterministic"],
        },
        replications=2,
        seed=20260810,
        legacy_reference=False,
    ),
    dict(
        stem="b_modules",
        header="""\
# Stage B -- corrected-model module matrix (plan section 17). 10 replications
# over the six axes the plan names, to exercise every corrected module (shared
# truth, multi-receiver observation, realized budgets, trajectory disturbance)
# across the regimes that stress them, before any scientific subset is run.""",
        factors={
            "platform": ["static", "uav", "ugv"],
            "area": ["small", "large"],
            "traversability": ["high", "low"],
            "temporal": ["common", "rare"],
            "sensor": ["equal", "payload"],
            "disturbance": ["none", "corrected", "no_masking"],
            "budget": ["equal_calendar_time", "equal_human_labor"],
        },
        replications=10,
        seed=20260811,
        legacy_reference=False,
    ),
    dict(
        stem="c_t1",
        header="""\
# Stage C / T1 subset -- corrected core platform comparison (plan section 17).
# The legacy T1 grid restricted to the plan's subset, with traversability
# varied (legacy T1 held it at medium) and the corrected budget names.""",
        factors={
            "platform": ["static", "uav", "ugv"],
            "area": ["small", "large"],
            "community": ["balanced", "cryptic"],
            "temporal": ["common", "rare"],
            "traversability": ["high", "low"],
            "budget": ["equal_calendar_time", "equal_total_cost", "equal_human_labor"],
            "sensor": ["equal"],
            "disturbance": ["none"],
        },
        replications=30,
        seed=20260812,
    ),
    dict(
        stem="c_t2",
        header="""\
# Stage C / T2 subset -- corrected crossover in survey duration (plan section
# 17). Large, low-traversability landscape with static attrition on: the
# regime where the legacy program put the static/mobile crossover.""",
        factors={
            "platform": ["static", "uav", "ugv"],
            "duration": ["d1", "d7", "d30"],
            "budget": ["equal_total_cost", "equal_human_labor"],
            "area": ["large"],
            "traversability": ["low"],
            "attrition": ["high"],
            "community": ["balanced"],
            "sensor": ["payload"],
            "disturbance": ["none"],
        },
        replications=50,
        seed=20260813,
    ),
    dict(
        stem="c_t5",
        header="""\
# Stage C / T5 subset -- corrected UGV terrain sensitivity (plan section 17).
# The plan lists "community: cryptic, rare"; read here as the legacy T5
# structure (community balanced|cryptic at the rare temporal regime), which is
# what keeps it comparable with the legacy tier.""",
        factors={
            "platform": ["static", "uav", "ugv", "ugv_array"],
            "traversability": ["high", "medium", "low"],
            "budget": ["equal_total_cost", "equal_human_labor"],
            "community": ["balanced", "cryptic"],
            "temporal": ["rare"],
            "area": ["large"],
            "sensor": ["payload"],
            "duration": ["d7"],
            "attrition": ["mod"],
            "disturbance": ["none"],
        },
        replications=30,
        seed=20260814,
    ),
    dict(
        stem="c_t6",
        header="""\
# Stage C / T6 subset -- corrected UGV payload ablation (plan section 17).
# Separates the array (sensor) advantage from the dwell (mobility) advantage,
# as the legacy T6 tier did, under the corrected observation model.""",
        factors={
            "platform": ["static", "uav", "ugv", "ugv_array"],
            "sensor": ["equal", "payload"],
            "community": ["balanced", "cryptic"],
            "temporal": ["common", "rare"],
            "area": ["large"],
            "traversability": ["high"],
            "budget": ["equal_human_labor"],
            "duration": ["d7"],
            "attrition": ["mod"],
            "disturbance": ["none"],
        },
        replications=30,
        seed=20260815,
    ),
    dict(
        stem="c_propagation",
        header="""\
# Stage C / propagation subset -- structural robustness of the ranking to the
# vegetation-path model (plan sections 14.4 and 17). Same cells under
# midpoint-canopy attenuation and path-integrated vegetation.
#
# Unlike the other subsets this one switches vegetation attenuation ON. At the
# base config's 0.0 dB/m the canopy-cover term is multiplied by zero, so the
# two path formulations are bit-identical and the comparison is vacuous.
#
# It runs at the lower of the two available strengths (0.02 dB/m). Attenuation
# is a deliberate low setting throughout this pilot -- the other subsets keep
# 0.0, matching the legacy program -- and that choice is not neutral between
# platforms: at 0.1 dB/m the UGV retains 15% of its detections and the UAV 37%,
# because a UGV's paths run under full canopy and a UAV's do not. Any
# UGV-favourable result here must be read against that assumption. The measured
# 0 / 0.02 / 0.1 sensitivity is in results/corrected_v2/wp8_notes.md.""",
        factors={
            "platform": ["static", "uav", "ugv"],
            "propagation": ["midpoint", "path_integrated"],
            "vegetation": ["moderate"],
            "area": ["small", "large"],
            "community": ["balanced"],
            "temporal": ["rare"],
            "traversability": ["low"],
            "budget": ["equal_human_labor"],
            "sensor": ["payload"],
            "disturbance": ["none"],
        },
        replications=30,
        seed=20260816,
    ),
]


def main() -> None:
    for d in DEFS:
        stem = d["stem"]
        variants = [("corrected", V2_BASE, 0)]
        if d.get("legacy_reference", True):
            variants.append(("legacy", LEGACY_BASE, 0))
        for variant, base, seed_offset in variants:
            factors = dict(d["factors"])
            overrides = None
            if variant == "legacy":
                overrides = {"budget": LEGACY_BUDGET_LEVELS}
            name = f"corrected_{stem}" if variant == "corrected" else f"legacyref_{stem}"
            header = d["header"]
            if variant == "legacy":
                header = (
                    header
                    + "\n#\n# LEGACY REFERENCE RUN: identical factor grid under\n"
                    "# science_model_version: legacy_v1, so the corrected-vs-legacy\n"
                    "# comparison is at matched settings. Budget levels keep their\n"
                    "# corrected names but resolve to the legacy proxies."
                )
            manifest(
                name,
                header=header,
                factors=factors,
                replications=d["replications"],
                master_seed=d["seed"] + seed_offset,
                base=base,
                output_dir=f"results/corrected_v2/{name}",
                level_overrides=overrides,
            )


if __name__ == "__main__":
    main()

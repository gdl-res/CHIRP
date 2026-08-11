"""Factor grids, contexts and seeds for the `paper_v1` manuscript programme.

One definition of the design, imported by the manifest generator, the validator
and the analysis, so the three cannot drift. The same discipline the sensitivity
programme uses (``scripts/sensitivity/design.py``), and for the same reason: a
manifest that disagrees with the analysis about how many cells exist fails
silently, as a pooled mean rather than as an error.

Analyses B, C and D deliberately reuse the `core_v3` base config, master seed
and factor/level **names**. Only ``name`` and ``output_dir`` differ. That is
what makes the reproduction gates possible: those analyses re-run under the
current code must be bit-identical to `core_v3`, and any difference is then a
signal that the Stage 1-3 changes moved random-number consumption rather than a
signal about the science.

The attrition, feasibility-stress and seed-stability programmes are new work and
take their own seeds.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

from sensitivity.design import (  # noqa: E402
    ALL_LEVELS,
    ATTRITION_PROBABILITIES,
    BACKDROP_LEVELS,
    CORE_V3_BASE_CONFIG,
    CORE_V3_LEVELS,
    CTX_A9,
    CTX_MICS,
    CTX_STRESS,
    DISTURBANCE_NONE,
    MASTER_SEED,
    STATIC_ARRAY_LEVELS,
    UGV_ARRAY_GAIN_LEVELS,
    UGV_MAST_LEVELS,
    UGV_POLICY_LEVELS,
    UGV_WAYPOINT_LEVELS,
    VERTICAL_COMMUNITY_LEVELS,
)

OUTPUT_ROOT = "results/paper_v1"
BASE_CONFIG = CORE_V3_BASE_CONFIG

#: Analyses B, C and D: the `core_v3` seed, unchanged. Required for the
#: bit-identity reproduction gates -- a different seed draws different latent
#: truths and makes the comparison meaningless.
CORE_SEED = MASTER_SEED + 1

#: Attrition and feasibility stress: new latent truths, nothing joins them to
#: the core analyses.
STRESS_SEED = MASTER_SEED + 2

#: Seed stability: a third seed, whose entire purpose is to differ. The
#: bootstrap quantifies Monte Carlo error *within* a seed and cannot speak to
#: whether the platform ordering itself is seed-stable.
STABILITY_SEED = MASTER_SEED + 3

REPLICATIONS = 30
#: The stress arm runs hotter because its question is a proportion (how often a
#: platform is deployable at all), which needs more draws than a mean does.
STRESS_REPLICATIONS = 50

ALL_PLATFORMS = ["static", "uav", "ugv", "ugv_array"]
MOBILE_PLATFORMS = ["uav", "ugv", "ugv_array"]

#: 2 landscapes x 2 budget constraints. `anchor_*` share the easy landscape and
#: `hard_*` the hard one, so within a pair the budget constraint is the only
#: thing that differs -- which is what lets the attrition threshold be read as a
#: property of the constraint rather than of the terrain.
CTX_ATTRITION = ["anchor_cost", "anchor_labor", "hard_cost", "hard_labor"]

ATTRITION_DURATIONS = ["d1", "d7", "d30"]

#: Screening grid. Refinement levels are *not* listed here: they are computed
#: from the measured crossovers by ``scripts/paper/refine.py`` and written into
#: their own manifests, rather than guessed in advance. The sensitivity
#: programme's hand-derived ``ATTRITION_REFINE_PROBABILITIES`` stays frozen as
#: that programme's record and is deliberately not reused.
ATTRITION_SCREEN = list(ATTRITION_PROBABILITIES)

#: Non-zero disturbance, lifted verbatim from the corrected programme
#: (`scripts/gen_corrected_manifests.py`) rather than invented, so the two
#: programmes' numbers stay comparable. **Exploratory values**: an amplitude of
#: 0.7 is justified as "sustained full exposure retains exp(-0.7) ~ 0.5" and is
#: not calibrated against field data. Any claim about the *size* of the
#: behavioural effect is conditional on it; the ordering of the two mechanisms
#: is the more robust reading.
_ACTIVE_DISTURBANCE: dict[str, Any] = {
    "enabled": True,
    "behavioral_suppression": True,
    "masking": True,
    # `trajectory_state`, never `legacy_impulse`: the legacy kernel's approach
    # handling is inverted -- a wider approach radius gives the caller more
    # recovery and so *reduces* suppression -- and it pins
    # `effective_recording_fraction` to 1.0 regardless of amplitude. A
    # mechanism-separation figure built on it would show a distorted
    # behavioural channel.
    "model": "trajectory_state",
    "suppression_amplitude": 0.7,
    "radius_m": 100.0,
    "approach_radius_m": 200.0,
    "recovery_time_s": 600.0,
    "vertical_scale_m": 20.0,
}

#: The two mechanisms, separately and together.
#:
#: `masking_only` is `DISTURBANCE_NONE` -- the whole programme's baseline, with
#: platform self-noise live and behavioural suppression inert at zero
#: amplitude. It is emphatically **not** "no disturbance": setting
#: `disturbance.enabled: false` would also silence the platform's own noise,
#: which in the corrected pilot changed UAV detections by ~8x while the
#: suppressed-call fraction moved by 0.035. Reporting that as an undisturbed
#: control would attribute a sensing change to animal behaviour.
DISTURBANCE_LEVELS: dict[str, dict[str, Any]] = {
    "masking_only": DISTURBANCE_NONE,
    "behaviour_only": {"disturbance": {**_ACTIVE_DISTURBANCE, "masking": False}},
    "both_mechanisms": {"disturbance": dict(_ACTIVE_DISTURBANCE)},
}

#: Analysis-D-style vegetation contexts: area x traversability at a fixed
#: community, for the propagation-formulation robustness arm.
CTX_VEGETATION = [
    "veg_small_accessible",
    "veg_small_difficult",
    "veg_large_accessible",
    "veg_large_difficult",
]

LEVEL_SOURCES: dict[str, dict[str, dict[str, Any]]] = {
    **CORE_V3_LEVELS,
    "attrition": ALL_LEVELS["attrition"],
    "propagation": ALL_LEVELS["propagation"],
    # `none` is retained so every existing manifest regenerates unchanged.
    "disturbance": {"none": DISTURBANCE_NONE, **DISTURBANCE_LEVELS},
}


def attrition_level_name(probability: float) -> str:
    """The manifest level name for a daily station-loss probability.

    Matches the sensitivity programme's existing convention (``a0``, ``a0p01``,
    ``a0p025``) so a reader moving between the two programmes does not have to
    learn a second one, and so refinement levels sort alongside screening ones.
    """
    return f"a{probability:g}".replace(".", "p")


def attrition_level(probability: float) -> dict[str, Any]:
    """The manifest override realizing one daily station-loss probability."""
    return {"experiment": {"static_attrition_rate_per_day": float(probability)}}


__all__ = [
    "ALL_PLATFORMS",
    "CTX_VEGETATION",
    "DISTURBANCE_LEVELS",
    "ATTRITION_DURATIONS",
    "ATTRITION_SCREEN",
    "BACKDROP_LEVELS",
    "BASE_CONFIG",
    "CORE_SEED",
    "CTX_A9",
    "CTX_ATTRITION",
    "CTX_MICS",
    "CTX_STRESS",
    "LEVEL_SOURCES",
    "MOBILE_PLATFORMS",
    "OUTPUT_ROOT",
    "REPLICATIONS",
    "STABILITY_SEED",
    "STATIC_ARRAY_LEVELS",
    "STRESS_REPLICATIONS",
    "STRESS_SEED",
    "UGV_ARRAY_GAIN_LEVELS",
    "UGV_MAST_LEVELS",
    "UGV_POLICY_LEVELS",
    "UGV_WAYPOINT_LEVELS",
    "VERTICAL_COMMUNITY_LEVELS",
    "attrition_level_name",
]

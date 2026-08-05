"""Generate the platform-sensitivity program's experiment manifests.

    python scripts/gen_sensitivity_manifests.py

Writes ``configs/experiments/sens_*.yaml``. Existing manifests and every
existing results tree are left untouched; this program writes only into
``results/platform_sensitivity_v1``.

Manifest families
-----------------
Each analysis is split into a *reference* manifest holding every platform at
its nominal configuration and one *sweep* manifest per swept mechanism running
only the platform being swept. The two are joined afterwards on ``truth_id``,
which is well defined here because every manifest shares one master seed and
one replication count and because the latent-truth digest excludes everything
these sweeps vary. Running the comparators once instead of inside every sweep
cell is what makes the design affordable: the UAV sweep alone would otherwise
re-simulate the static network 20 times per context to no purpose.

The staged execution order, and the reasoning behind the grids, are in
``analysis/platform_sensitivity_v1/analysis_plan.md``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from sensitivity.design import (  # noqa: E402
    ALL_LEVELS,
    ATTRITION_LEVELS,
    ATTRITION_REFINE_LEVELS,
    BASE_CONFIG,
    CTX_A9,
    CTX_ATTR3,
    CTX_ATTR_D30,
    CTX_PROP4,
    CTX_STRESS,
    DISTURBANCE_NONE,
    MASTER_SEED,
    OUTPUT_ROOT,
    PROPAGATION_LEVELS,
    STATIC_EFFORT_LEVELS,
    STATIC_EFFORT_RANDOM_LEVELS,
    UAV_DWELL_LEVELS,
    UAV_NOISE_LEVELS,
    UGV_DWELL_LEVELS,
    UGV_PAYLOAD_LEVELS,
)

OUT = REPO / "configs" / "experiments"

#: Applied to every manifest through the base config's merge chain by adding it
#: as a single-level factor, so that the level is visible in the scenario table
#: rather than buried in a base file. See DISTURBANCE_NONE for why this is not
#: `disturbance.enabled: false`.
DISTURBANCE_LEVELS = {"none": DISTURBANCE_NONE}


def manifest(
    name: str,
    *,
    header: str,
    factors: dict[str, list[str]],
    replications: int,
    level_sources: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> int:
    """Write one manifest and return its cell count."""
    sources = {**ALL_LEVELS, "disturbance": DISTURBANCE_LEVELS, **(level_sources or {})}
    levels = {
        factor: {lvl: sources[factor][lvl] for lvl in chosen}
        for factor, chosen in factors.items()
    }
    doc = {
        "name": name,
        "base_config": BASE_CONFIG,
        "output_dir": f"{OUTPUT_ROOT}/{name}",
        "replications": replications,
        # Shared by every manifest: the truth digest includes the master seed,
        # so a manifest with its own seed cannot be joined to the references.
        "master_seed": MASTER_SEED,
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
    print(f"{path.name:34s} {n_cells:5d} cells x {replications:3d} reps"
          f"  = {n_cells * replications:6d} replications")
    return n_cells * replications


ALL_PLATFORMS = ["static", "uav", "ugv", "ugv_array"]
MOBILE_PLATFORMS = ["uav", "ugv", "ugv_array"]
ATTENUATION = ["none", "moderate"]

# Replication counts. The specification's staged design -- ~10 replications to
# screen, then 30-50 at the boundary cells -- exists to control compute. Direct
# measurement put a replication at roughly 5.4 core-seconds (the 3600-replication
# UAV sweep finished in 1212 s at -j16), some 3x cheaper than the estimate the
# programme was scoped against, so the whole grid is affordable at the
# refinement count. Every cell therefore gets boundary-grade precision rather
# than only the cells a screening pass happened to flag.
STAGE_A_REPS = 30
#: Feasibility is a binary outcome, so its interval is the widest per
#: replication; it gets the specification's upper refinement count.
STRESS_REPS = 50
#: 30-day cells cost roughly twice a 1-day cell and carry ~1.1 GB per worker.
D30_REPS = 20


def main() -> None:
    total = 0

    # ---------------- Analysis 1: multidimensional platform sensitivity -----
    total += manifest(
        "sens_a1_reference",
        header="""\
# Analysis 1 -- nominal comparator platforms.
#
# Every platform at its nominal configuration, across the nine scenario
# contexts and both vegetation-attenuation levels. The sweep manifests below
# run only the platform they sweep and borrow their comparators from here by
# joining on `truth_id`; this manifest is therefore a prerequisite for all of
# them, and its replication count must not be changed independently.""",
        factors={
            "platform": ALL_PLATFORMS,
            "context": CTX_A9,
            "attenuation": ATTENUATION,
            "disturbance": ["none"],
        },
        replications=STAGE_A_REPS,
    )

    total += manifest(
        "sens_a1_uav_noise_dwell",
        header="""\
# Analysis 1 -- UAV platform noise x recording dwell.
#
# The noise offset moves all three mode-dependent self-noise values together,
# so the mode ordering (transit loudest, landed quietest) is preserved; hover
# is the recording mode, so the hover value is what sets the recording noise
# floor. Acoustic masking stays ON -- with it off, platform self-noise is
# silenced entirely and this whole factor would be inert.""",
        factors={
            "platform": ["uav"],
            "uav_noise": list(UAV_NOISE_LEVELS),
            "uav_dwell": list(UAV_DWELL_LEVELS),
            "context": CTX_A9,
            "attenuation": ATTENUATION,
            "disturbance": ["none"],
        },
        replications=STAGE_A_REPS,
    )

    total += manifest(
        "sens_a1_ugv_dwell_payload",
        header="""\
# Analysis 1 -- UGV recording dwell x payload sensor interpolation.
#
# The payload axis interpolates the three sensor parameters that reach the
# detection model, from an equal-quality single microphone (0) to the nominal
# payload-realistic array (1), extrapolating to 1.5. Payload MASS is held
# fixed, so the sensing mechanism is not confounded with the speed and power
# costs of carrying more. `array_size` is a gate on the array gain, not
# modelled array physics; see scripts/sensitivity/design.py.""",
        factors={
            "platform": ["ugv"],
            "ugv_dwell": list(UGV_DWELL_LEVELS),
            "ugv_payload": list(UGV_PAYLOAD_LEVELS),
            "context": CTX_A9,
            "attenuation": ATTENUATION,
            "disturbance": ["none"],
        },
        replications=STAGE_A_REPS,
    )

    total += manifest(
        "sens_a1_static_effort",
        header="""\
# Analysis 1 -- static station effort.
#
# `n_stations` at 0.5x to 1.5x nominal. Under the two capped budgets the
# effort scan may reduce a raised count back toward the cap, so results must
# be reported against the REALIZED station count (`realized_effort`), not the
# requested multiplier -- the collapse of high levels onto one realized count
# under a tight budget is itself a finding, not a defect.""",
        factors={
            "platform": ["static"],
            "static_effort": list(STATIC_EFFORT_LEVELS),
            "context": CTX_A9,
            "attenuation": ATTENUATION,
            "disturbance": ["none"],
        },
        replications=STAGE_A_REPS,
    )

    total += manifest(
        "sens_a1_static_effort_random",
        header="""\
# Analysis 1 -- static station effort under RANDOM placement.
#
# The companion to sens_a1_static_effort, and the reason it exists: with grid
# placement, station count and station geometry are one factor. 16 stations is
# a 4x4 lattice, 20 is 4x5 and 24 is 5x5 less one, and those lattices sample a
# spatially-correlated landscape differently -- measurably so. In the
# `cryptic_hard` context a 16-station grid reaches 11 of 12 guilds in some
# replications while a 20-station grid never exceeds 9, so grid effort is not
# even monotone in the response.
#
# Random placement removes the geometry confound at the cost of adding
# placement variance. Reporting both arms is what separates "more stations"
# from "a differently-shaped array"; neither arm alone can.""",
        factors={
            "platform": ["static"],
            "static_effort_random": list(STATIC_EFFORT_RANDOM_LEVELS),
            "context": CTX_A9,
            "attenuation": ATTENUATION,
            "disturbance": ["none"],
        },
        replications=STAGE_A_REPS,
    )

    # ---------------- Analysis 2: static attrition thresholds ---------------
    # Attrition affects only the static network, so the mobile comparators need
    # one run per (duration, context, attenuation) and join across all nine
    # attrition levels. The three durations are separate manifests because a
    # 30-day cell costs roughly thirty times a 1-day one and has to be gated on
    # the timing probe rather than launched with the rest.
    for duration, contexts, reps in (
        ("d1", CTX_ATTR3, STAGE_A_REPS),
        ("d7", CTX_ATTR3, STAGE_A_REPS),
        ("d30", CTX_ATTR_D30, D30_REPS),
    ):
        total += manifest(
            f"sens_a2_attrition_{duration}",
            header=f"""\
# Analysis 2 -- static attrition threshold, {duration} survey.
#
# Static only: the attrition rate reaches no other platform. Its comparators
# come from sens_a2_reference_{duration}, joined on `truth_id`, which holds
# across attrition levels because the rate is an experiment-level setting and
# not part of the latent-truth digest.""",
            factors={
                "platform": ["static"],
                "attrition": list(ATTRITION_LEVELS),
                "context": contexts,
                "attenuation": ATTENUATION,
                "duration": [duration],
                "disturbance": ["none"],
            },
            replications=reps,
        )
        total += manifest(
            f"sens_a2_reference_{duration}",
            header=f"""\
# Analysis 2 -- mobile comparators at {duration}.
#
# Attrition-invariant, so run once and joined to every attrition level of
# sens_a2_attrition_{duration}.""",
            factors={
                "platform": MOBILE_PLATFORMS,
                "context": contexts,
                "attenuation": ATTENUATION,
                "duration": [duration],
                "disturbance": ["none"],
            },
            replications=reps,
        )

        total += manifest(
            f"sens_a2_refine_{duration}",
            header=f"""\
# Analysis 2 -- adaptive refinement of the {duration} attrition crossovers.
#
# The screening grid leaves Static-UGV crossovers bracketed to 0.05-0.10 above
# an attrition of 0.05, wider than the 0.025 the specification asks for. These
# midpoints fill [0.05, 0.50] to a uniform 0.025 spacing.
#
# Static only: attrition reaches no other platform, so the mobile comparators
# are reused from sens_a2_reference_{duration} by joining on the shared latent
# truth. That is also why this refinement is cheap enough to run at full
# resolution rather than by iterative bisection.""",
            factors={
                "platform": ["static"],
                "attrition": list(ATTRITION_REFINE_LEVELS),
                "context": contexts,
                "attenuation": ATTENUATION,
                "duration": [duration],
                "disturbance": ["none"],
            },
            replications=reps,
        )

    # ---------------- Analysis 3: propagation ------------------------------
    total += manifest(
        "sens_a3_propagation",
        header="""\
# Analysis 3 -- attenuation magnitude x path formulation x ambient noise.
#
# Zero attenuation appears once, not twice: with the vegetation term at zero
# the midpoint-canopy and path-integrated formulations are identical by
# construction, so running both would double a row that must count once. A
# quality check asserts that identity rather than assuming it.
#
# The two ambient-noise conditions test whether attenuation and noise interact,
# which the spec asks for where affordable; here it doubles a cheap subset.""",
        factors={
            "platform": ALL_PLATFORMS,
            "propagation": list(PROPAGATION_LEVELS),
            "ambient": ["default", "loud"],
            "context": CTX_PROP4,
            "disturbance": ["none"],
        },
        replications=STAGE_A_REPS,
    )

    # ---------------- Analysis 4: feasibility stress ------------------------
    total += manifest(
        "sens_a4_feasibility_stress",
        header="""\
# Analysis 4 -- manufactured operational infeasibility.
#
# The corrected pilot produced 34 infeasible replications in roughly 8000,
# which is too few to analyse. These contexts combine hard-to-impossible
# terrain, large distances and a deliberately tight resource cap so that
# feasibility actually varies. All are on a capped budget: the tight resource
# preset binds nothing under `equal_calendar_time`, which has no cap.
#
# Infeasible runs are kept, not discarded -- they are the measurement.""",
        factors={
            "platform": ALL_PLATFORMS,
            "context": CTX_STRESS,
            "attenuation": ATTENUATION,
            "disturbance": ["none"],
        },
        replications=STRESS_REPS,
    )

    print(f"\n{'total':34s} {total:6d} replications (screening stage)")


if __name__ == "__main__":
    main()

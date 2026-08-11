"""Generate the paper_v1 experiment manifests.

    python scripts/gen_paper_v1_manifests.py

Writes ``configs/experiments/paper_*.yaml`` and prints the cell counts, which
must match ``analysis/paper_v1/analysis_plan.md``.

Five programmes:

**B, the core comparison** -- 9 contexts x 3 attenuations x 3 durations x 4
platform arms. Identical in design, base config, master seed and level *names*
to ``core_b_comparison``; only ``name`` and ``output_dir`` differ. That is
deliberate: the re-run must be bit-identical to `core_v3`, which turns it into a
gate on the Stage 1-3 code changes rather than merely another batch.

**C, the static microphone ladder** -- the same design as `core_v3` C. It is
re-run because that batch predates the static adapter reporting
``realized_sensor_array_size``, so quality control could not confirm that the
microphone sweep reached the observation model. C's headline claim rests on it.

**D, the UGV-opportunity search** -- the full 324-cell design, run fresh. The
`core_v3` batch lost 90 cells to a stratified-route-policy defect; the 234 that
survived were produced under the pre-fix code, and mixing two software states
inside the programme's largest analysis is not worth the ~20 hours it would
save.

**A, the attrition threshold** -- a proper crossover analysis over 9 daily
station-loss probabilities, on a 2 landscapes x 2 budget-constraints design, at
three survey windows. Mobile comparators are simulated once per duration and
joined on ``truth_id``, so every attrition level is compared against the same
latent truths. Refinement levels are not written here: they are computed from
the measured crossovers by ``scripts/paper/refine.py``.

**E and F, the robustness arms** -- a feasibility stress batch (without which
the feasibility analysis has almost no infeasibility to reason about, by design
rather than by nature), and a second-seed repeat of B (the bootstrap quantifies
Monte Carlo error within a seed and cannot address seed-to-seed stability of the
platform ordering).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from paper import design  # noqa: E402

OUT = REPO / "configs" / "experiments"


def manifest(
    name: str,
    *,
    header: str,
    factors: dict[str, list[str]],
    seed: int = design.CORE_SEED,
    replications: int = design.REPLICATIONS,
    extra_levels: dict[str, dict[str, Any]] | None = None,
) -> int:
    """Write one manifest and report its cell count."""
    sources = dict(design.LEVEL_SOURCES)
    if extra_levels:
        sources = {**sources, **{k: {**sources.get(k, {}), **v} for k, v in extra_levels.items()}}

    levels = {
        factor: {lvl: sources[factor][lvl] for lvl in chosen} for factor, chosen in factors.items()
    }
    doc: dict[str, Any] = {
        "name": name,
        "base_config": design.BASE_CONFIG,
        "output_dir": f"{design.OUTPUT_ROOT}/{name}",
        "replications": replications,
        "master_seed": seed,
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
    print(
        f"{path.name:36s} {n_cells:5d} cells x {replications:2d} reps"
        f" = {n_cells * replications:6d} replications"
    )
    return n_cells


def main() -> None:
    totals: dict[str, int] = {}

    # ---- B: core comparison ------------------------------------------------
    totals["B"] = manifest(
        "paper_b_comparison",
        header="""\
# paper_v1 B -- the core platform comparison across vegetation attenuation and
# survey window.
#
# Design, base config, master seed and level names are identical to
# `core_b_comparison`. Only the name and output directory differ, so this re-run
# is a REPRODUCTION GATE: every metric must be bit-identical to core_v3. The
# route policy here is `coverage` throughout, so the stratified-policy fix is
# provably inert for this analysis -- any difference would mean the Stage 1-3
# changes moved random-number consumption, not that the science changed.""",
        factors={
            "platform": design.ALL_PLATFORMS,
            "context": design.CTX_A9,
            "attenuation": ["none", "moderate", "dense"],
            "duration": ["d1", "d7", "d30"],
            "disturbance": ["none"],
        },
    )

    # ---- C: static microphone ladder --------------------------------------
    totals["C"] = manifest(
        "paper_c_static_mics",
        header="""\
# paper_v1 C -- static stations with 1, 2 or 4 microphones.
#
# Re-run of the core_v3 design. That batch predates the static adapter
# reporting `realized_sensor_array_size`, so the check that the microphone
# sweep actually reached the observation model could not run -- and this
# programme's headline claim (that the UGV array's advantage is microphone
# count rather than mobility) rests on it. The re-run exists to make that check
# executable; if it fails, Analysis C is not interpretable.
#
# NOTE: microphones are free in this cost model, which prices stations and
# waypoints only. This is a capability question at equal hardware, not a
# cost-matched procurement one, and must be labelled as such wherever the
# crossover is reported.""",
        factors={
            "platform": ["static"],
            "static_array": list(design.STATIC_ARRAY_LEVELS),
            "static_mic_quality": ["nominal", "matched"],
            "context": design.CTX_MICS,
            "attenuation": ["none", "moderate"],
            "duration": ["d1", "d7"],
            "disturbance": ["none"],
        },
    )
    totals["C"] += manifest(
        "paper_c_reference",
        header="""\
# paper_v1 C -- UGV-array comparators for the microphone ladder, re-run under
# both array-gain models so the equal-hardware contrast is exact.""",
        factors={
            "ugv_array_gain": list(design.UGV_ARRAY_GAIN_LEVELS),
            "context": design.CTX_MICS,
            "attenuation": ["none", "moderate"],
            "duration": ["d1", "d7"],
            "disturbance": ["none"],
        },
    )
    totals["C"] += manifest(
        "paper_c_mobile_reference",
        header="""\
# paper_v1 C -- UAV and bare-UGV comparators on the same truths, so the ladder
# can be read against every platform rather than only against the array.""",
        factors={
            "platform": ["uav", "ugv"],
            "context": design.CTX_MICS,
            "attenuation": ["none", "moderate"],
            "duration": ["d1", "d7"],
            "disturbance": ["none"],
        },
    )

    # ---- D: UGV opportunity ------------------------------------------------
    totals["D"] = manifest(
        "paper_d_ugv_opportunity",
        header="""\
# paper_v1 D -- what the UGV can do where terrain is not the binding
# constraint. The complete 324-cell design, run fresh.
#
# Four levers: how many sites it plans across, mast height, route policy, and
# the vertical structure of the community. The route-policy axis is newly
# usable: the stratified policy raised a shape error on every mission that
# routed a subset of its layout, which cost the core_v3 batch 90 of 324 cells.
#
# Two hypotheses are pre-registered in analysis/paper_v1/analysis_plan.md:
# that the waypoint lever re-allocates a fixed sampling budget between space
# and time rather than adding sampling, and that it saturates entirely on the
# small landscape. A third records the expectation that stratified routing will
# route WORSE than coverage -- round-robin across habitat classes maximises
# inter-waypoint distance -- so that a poor result is not misread as the defect
# persisting.""",
        factors={
            "platform": ["ugv"],
            "ugv_waypoints": list(design.UGV_WAYPOINT_LEVELS),
            "ugv_mast": list(design.UGV_MAST_LEVELS),
            "ugv_policy": list(design.UGV_POLICY_LEVELS),
            "community_vertical": list(design.VERTICAL_COMMUNITY_LEVELS),
            "backdrop": list(design.BACKDROP_LEVELS),
            "duration": ["d7", "d30"],
            "attenuation": ["moderate"],
            "disturbance": ["none"],
        },
    )
    totals["D"] += manifest(
        "paper_d_reference",
        header="""\
# paper_v1 D -- static and UAV comparators on the same backdrops and
# communities, so the UGV levers can be read against the alternatives rather
# than only against each other.""",
        factors={
            "platform": ["static", "uav"],
            "community_vertical": list(design.VERTICAL_COMMUNITY_LEVELS),
            "backdrop": list(design.BACKDROP_LEVELS),
            "duration": ["d7", "d30"],
            "attenuation": ["moderate"],
            "disturbance": ["none"],
        },
    )

    # ---- A: attrition threshold -------------------------------------------
    screen = [design.attrition_level_name(p) for p in design.ATTRITION_SCREEN]
    totals["A"] = 0
    for duration in design.ATTRITION_DURATIONS:
        totals["A"] += manifest(
            f"paper_a_attrition_{duration}",
            header=f"""\
# paper_v1 A -- static station attrition at {duration}.
#
# Static only. Attrition reaches no other platform, so simulating the mobile
# arms once per duration (paper_a_reference_{duration}) and joining on
# `truth_id` compares every attrition level against the same latent truths at a
# fraction of the cost.
#
# Contexts are 2 landscapes x 2 budget constraints, so the crossover can be
# read as a property of the constraint rather than of the terrain. Refinement
# levels are NOT listed here: scripts/paper/refine.py computes them from the
# measured crossover brackets and writes its own manifests.""",
            factors={
                "platform": ["static"],
                "attrition": screen,
                "context": design.CTX_ATTRITION,
                "duration": [duration],
                "disturbance": ["none"],
            },
            seed=design.STRESS_SEED,
        )
        totals["A"] += manifest(
            f"paper_a_reference_{duration}",
            header=f"""\
# paper_v1 A -- mobile comparators at {duration}, simulated once and broadcast
# across every attrition level by `truth_id`. Attrition is a static-station
# property, so these rows are constant in it by construction.""",
            factors={
                "platform": design.MOBILE_PLATFORMS,
                "context": design.CTX_ATTRITION,
                "duration": [duration],
                "disturbance": ["none"],
            },
            seed=design.STRESS_SEED,
        )

    # ---- E: feasibility stress --------------------------------------------
    totals["E"] = manifest(
        "paper_e_feasibility_stress",
        header="""\
# paper_v1 E -- terrain and resource stress, where platforms actually fail to
# deploy.
#
# The core comparison produces 144 infeasible rows out of 9720, which is too
# little variation to answer "where does operational infeasibility reverse a
# conditional ecological preference?". Answering it from the core batch alone
# would return "almost nowhere" as an artefact of the design rather than as a
# finding. These six contexts cross low and extreme traversability with
# calibrated and tight resource caps, and separate the two: same extreme
# terrain at short distances, and easy terrain under a tight cap.""",
        factors={
            "platform": design.ALL_PLATFORMS,
            "context": design.CTX_STRESS,
            "duration": ["d1", "d7"],
            "disturbance": ["none"],
        },
        seed=design.STRESS_SEED,
        replications=design.STRESS_REPLICATIONS,
    )

    # ---- F: seed stability -------------------------------------------------
    totals["F"] = manifest(
        "paper_f_seed_stability",
        header="""\
# paper_v1 F -- Analysis B repeated at a second master seed.
#
# The block bootstrap quantifies Monte Carlo error WITHIN a set of latent
# truths. It cannot say whether the platform ordering itself would survive a
# different draw of landscapes and communities, because every resample reuses
# the same truths. This batch is the only thing in the programme that can.
#
# Kept as a separate manifest so the primary-seed reproduction gate on
# paper_b_comparison is unaffected.""",
        factors={
            "platform": design.ALL_PLATFORMS,
            "context": design.CTX_A9,
            "attenuation": ["none", "moderate", "dense"],
            "duration": ["d1", "d7", "d30"],
            "disturbance": ["none"],
        },
        seed=design.STABILITY_SEED,
    )

    # ---- G: disturbance mechanisms ----------------------------------------
    totals["G"] = manifest(
        "paper_g_disturbance",
        header="""\
# paper_v1 G -- acoustic masking against behavioural disturbance.
#
# The two mechanisms are separable in the model and have never been separated
# in a result. Masking changes the OBSERVATION process: platform self-noise
# raises the detector's noise floor. Behavioural disturbance changes the LATENT
# process: the animals call less. Only the second is an effect on the ecology;
# conflating them attributes a sensing cost to the wildlife.
#
# `masking_only` is NOT "no disturbance". It is this programme's baseline, with
# self-noise live and suppression inert at zero amplitude. Setting
# `disturbance.enabled: false` would also silence the platform's own noise --
# in the corrected pilot that changed UAV detections by ~8x while the
# suppressed-call fraction moved by 0.035, so almost all of it was rotor noise
# being deleted rather than animals calling.
#
# Static is kept as a negative control: an immobile platform should show no
# effect on either channel, and a figure where it moves is evidence of a bug.
#
# The amplitude (0.7) is the corrected programme's exploratory value and is not
# calibrated. Claims about the SIZE of the behavioural effect are conditional
# on it; the ordering of the two mechanisms is the more robust reading.""",
        factors={
            "platform": design.ALL_PLATFORMS,
            "disturbance": list(design.DISTURBANCE_LEVELS),
            "context": design.CTX_A9,
            "duration": ["d1", "d7"],
            "attenuation": ["moderate"],
        },
        seed=design.STRESS_SEED,
    )

    # ---- H: propagation-formulation robustness ----------------------------
    totals["H"] = manifest(
        "paper_h_propagation",
        header="""\
# paper_v1 H -- does the vegetation-path formulation reorder the platforms?
#
# A structural robustness check, not a coefficient perturbation: both branches
# carry the SAME attenuation coefficient and differ only in how the path
# through the canopy is evaluated -- at the source-receiver midpoint, or
# integrated along the path. The two agree exactly on homogeneous canopy and
# diverge as cover becomes spatially structured, which is what makes swapping
# them a test of the model's structure rather than of its parameters.
#
# Zero attenuation appears once, not twice: with the vegetation term at zero
# the two formulations are identical by construction, so running both would
# double a row that must count once. Quality control asserts that identity
# rather than assuming it.
#
# Contexts vary area and traversability at a fixed community, so receiver
# geometry and path length move while the source field does not.""",
        factors={
            "platform": design.ALL_PLATFORMS,
            "propagation": list(design.LEVEL_SOURCES["propagation"]),
            "context": design.CTX_VEGETATION,
            "duration": ["d1", "d7"],
            "disturbance": ["none"],
        },
        seed=design.STRESS_SEED,
    )

    print()
    for key in ("B", "C", "D", "A", "E", "F", "G", "H"):
        print(f"  {key}: {totals[key]:5d} cells")
    print(f"  total: {sum(totals.values()):5d} cells")


if __name__ == "__main__":
    main()

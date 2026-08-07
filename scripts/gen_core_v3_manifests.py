"""Generate the core_v3 experiment manifests.

    python scripts/gen_core_v3_manifests.py

Writes ``configs/experiments/core_*.yaml``. Three programmes, each answering a
question the platform-sensitivity results left open:

**B, the core comparison** at a defensible vegetation attenuation and across
three survey windows. The sensitivity programme found that platform *ordering*
changes between 0.02 and 0.04 dB/m, and that survey duration reverses the
Static-UGV ordering outright by 30 days -- so the corrected programme's
zero-attenuation, one-day core comparison is a limiting case rather than a
neutral baseline.

**C, the static microphone ladder.** Static stations carry one microphone at
20 dB self-noise; the UGV array carries four at 14 dB with 9 dB of array gain
and a further 2.5 dB of payload quality gain. That is roughly 17.5 dB of
sensing advantage given to one platform and not the other, and the sensitivity
programme showed it is what decides the comparison. This programme gives the
static network the same hardware, decomposed into *how many* microphones and
*how good* each one is, and re-runs the UGV array under the same gain rule so
the contrast is at genuinely equal hardware.

**D, the UGV-opportunity search.** Four levers exist in the model and have never
been varied: the number of sites the UGV plans across, microphone mast height,
vertical community composition, and the route policy -- the last of which only
became meaningful once the adapters started supplying habitat strata. The sweep
runs on traversable terrain, because Analysis 4 already established that extreme
terrain simply stops the platform.

The waypoint axis is a coverage trade-off rather than a handicap fix. Area
scaling turns the nominal 9 into 45 on a 2 km landscape, and the sensitivity
programme measured the UGV visiting all 45 there against a 16-station static
network -- so it is not spatially under-resourced. What it lacks is repeat
visits: at that coverage `n_passes` falls to 1. Raising the count buys more
sites at the cost of temporal replication, and which side of that trade wins is
the question.

Comparators are run once per latent truth and joined on ``truth_id``, exactly as
in the sensitivity programme.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from sensitivity.design import (  # noqa: E402
    BACKDROP_LEVELS,
    CORE_V3_BASE_CONFIG,
    CORE_V3_LEVELS,
    CORE_V3_OUTPUT_ROOT,
    CTX_A9,
    CTX_MICS,
    DISTURBANCE_NONE,
    MASTER_SEED,
    STATIC_ARRAY_LEVELS,
    UGV_ARRAY_GAIN_LEVELS,
    UGV_MAST_LEVELS,
    UGV_POLICY_LEVELS,
    UGV_WAYPOINT_LEVELS,
    VERTICAL_COMMUNITY_LEVELS,
)

OUT = REPO / "configs" / "experiments"

#: core_v3 uses its own master seed: these are separate latent truths from the
#: sensitivity programme and nothing is meant to be joined across the two.
CORE_V3_SEED = MASTER_SEED + 1

LEVEL_SOURCES = {**CORE_V3_LEVELS, "disturbance": {"none": DISTURBANCE_NONE}}

ALL_PLATFORMS = ["static", "uav", "ugv", "ugv_array"]
REPLICATIONS = 30


def manifest(name: str, *, header: str, factors: dict[str, list[str]]) -> int:
    levels = {
        factor: {lvl: LEVEL_SOURCES[factor][lvl] for lvl in chosen}
        for factor, chosen in factors.items()
    }
    doc: dict[str, Any] = {
        "name": name,
        "base_config": CORE_V3_BASE_CONFIG,
        "output_dir": f"{CORE_V3_OUTPUT_ROOT}/{name}",
        "replications": REPLICATIONS,
        "master_seed": CORE_V3_SEED,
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
    print(f"{path.name:32s} {n_cells:5d} cells x {REPLICATIONS} reps"
          f" = {n_cells * REPLICATIONS:6d} replications")
    return n_cells * REPLICATIONS


def main() -> None:
    total = 0

    # ---- B: core comparison x attenuation x survey window -----------------
    total += manifest(
        "core_b_comparison",
        header="""\
# core_v3 B -- the core platform comparison at three vegetation attenuations
# and three survey windows.
#
# The corrected programme ran this comparison at zero attenuation over a single
# day. The sensitivity programme showed both choices are consequential: platform
# ordering changes between 0.02 and 0.04 dB/m, and by 30 days the UGV leads at
# zero attrition. 0.02 dB/m is the headline here -- a modelling convention, not
# a measurement, since no coefficient in this repository carries a citation.""",
        factors={
            "platform": ALL_PLATFORMS,
            "context": CTX_A9,
            "attenuation": ["none", "moderate", "dense"],
            "duration": ["d1", "d7", "d30"],
            "disturbance": ["none"],
        },
    )

    # ---- C: static microphone ladder --------------------------------------
    total += manifest(
        "core_c_static_mics",
        header="""\
# core_v3 C -- static stations with 1, 2 or 4 microphones.
#
# Two axes, because "give static the same hardware" has two components. The
# array axis varies microphone COUNT and its gain under two models: `phys` is
# 10*log10(N), the ideal against spatially uncorrelated noise; `opti` reproduces
# the repository's existing assumption of 9 dB at four microphones, 3 dB above
# that ideal and derived nowhere. The quality axis varies the self-noise of a
# single microphone between the static network's 20 dB and the UGV array's
# 14 dB.
#
# Together they separate "how many microphones" from "how good each microphone
# is". Comparators come from core_c_reference, which re-runs the UGV array under
# both gain models so the equal-hardware contrast is exact.
#
# NOTE: microphones are free in this model's cost accounting, which prices
# stations and waypoints only. Sixteen four-microphone stations is 64
# microphones at no charge, so this programme runs under the uncapped budget and
# answers a capability question, not a cost-matched one.""",
        factors={
            "platform": ["static"],
            "static_array": list(STATIC_ARRAY_LEVELS),
            "static_mic_quality": ["nominal", "matched"],
            "context": CTX_MICS,
            "attenuation": ["none", "moderate"],
            "duration": ["d1", "d7"],
            "disturbance": ["none"],
        },
    )
    total += manifest(
        "core_c_reference",
        header="""\
# core_v3 C -- comparators for the static microphone ladder.
#
# The UGV array appears twice, once under each array-gain model, so that
# "static with four microphones" and "UGV array" can be compared at genuinely
# equal hardware rather than across two different gain assumptions.""",
        factors={
            "ugv_array_gain": list(UGV_ARRAY_GAIN_LEVELS),
            "context": CTX_MICS,
            "attenuation": ["none", "moderate"],
            "duration": ["d1", "d7"],
            "disturbance": ["none"],
        },
    )
    total += manifest(
        "core_c_mobile_reference",
        header="""\
# core_v3 C -- the remaining comparators (UAV and the single-microphone UGV) at
# the microphone ladder's scenarios.""",
        factors={
            "platform": ["uav", "ugv"],
            "context": CTX_MICS,
            "attenuation": ["none", "moderate"],
            "duration": ["d1", "d7"],
            "disturbance": ["none"],
        },
    )

    # ---- D: UGV opportunity search ----------------------------------------
    total += manifest(
        "core_d_ugv_opportunity",
        header="""\
# core_v3 D -- what the UGV can do when terrain is not the binding constraint.
#
# Four levers that exist in the model and have never been varied. Results are
# reported against the REALIZED waypoints planned and visited, not the requested
# level, because area scaling and endurance both intervene:
#   n_waypoints   1x / 2x / 4x the nominal 9, before area scaling. The naive
#                 reading -- "9 sites against 16 stations" -- is wrong: area
#                 scaling makes it 45 on a 2 km landscape, and the sensitivity
#                 programme measured the UGV visiting all 45 where terrain is
#                 traversable. What it lacks there is REPEAT visits: n_passes
#                 falls to 1. So this axis trades spatial coverage against
#                 temporal replication rather than buying more sampling.
#   mast_height   2 / 5 / 10 m. Sets the receiver height directly, so it is the
#                 obvious lever for canopy guilds.
#   route_policy  coverage / random / stratified. Stratified only became
#                 distinguishable from random once the adapters began supplying
#                 habitat strata.
#   community     ground- / balanced / canopy-dominated vertical structure,
#                 which differ ONLY in per-stratum occupancy and so isolate the
#                 one thing a ground-based platform should be sensitive to.
#
# Backdrops are traversable on purpose: Analysis 4 already established that
# extreme terrain simply stops the UGV, and the question here is what it can do
# where it can actually drive. Attrition is held at zero so these levers are not
# confounded with the attrition effect already characterised in Analysis 2.""",
        factors={
            "platform": ["ugv"],
            "ugv_waypoints": list(UGV_WAYPOINT_LEVELS),
            "ugv_mast": list(UGV_MAST_LEVELS),
            "ugv_policy": list(UGV_POLICY_LEVELS),
            "community_vertical": list(VERTICAL_COMMUNITY_LEVELS),
            "backdrop": list(BACKDROP_LEVELS),
            "duration": ["d7", "d30"],
            "attenuation": ["moderate"],
            "disturbance": ["none"],
        },
    )
    total += manifest(
        "core_d_reference",
        header="""\
# core_v3 D -- comparators for the UGV-opportunity search, at its backdrops and
# vertical community compositions.""",
        factors={
            "platform": ["static", "uav"],
            "community_vertical": list(VERTICAL_COMMUNITY_LEVELS),
            "backdrop": list(BACKDROP_LEVELS),
            "duration": ["d7", "d30"],
            "attenuation": ["moderate"],
            "disturbance": ["none"],
        },
    )

    print(f"\n{'total':32s} {total:6d} replications")


if __name__ == "__main__":
    main()

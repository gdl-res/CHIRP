#!/usr/bin/env bash
# Reduced corrected-model validation program (WP8, plan section 17).
#
#   bash scripts/run_corrected_pilots.sh ab   # Stage A smoke + Stage B modules
#   bash scripts/run_corrected_pilots.sh c    # Stage C subsets + comparison
#   bash scripts/run_corrected_pilots.sh      # both, in order
#
# The split exists because the budget caps for Stage C are calibrated from
# Stage B's realized-resource distributions (see `results/corrected_v2/
# wp8_notes.md`): a cap nobody reaches makes the budget factor inert, and the
# only evidence for where a cap binds is a run.
#
# Each Stage-C grid is run twice -- once under the corrected model, once under
# the frozen legacy model at the *same* factor settings -- so a winner change
# is attributable to the model rather than to the scenario.
#
# Job counts differ on purpose. The T2 subset includes 30-day, 2 km,
# common-regime cells that hold ~1.6 GB resident each; 16 of those concurrently
# would exhaust a 32 GB machine, so T2 runs narrower.
#
# Nothing here touches results/program: the legacy tiers stay as they ran.

set -euo pipefail

PHASE="${1:-all}"
JOBS="${JOBS:-16}"
HEAVY_JOBS="${HEAVY_JOBS:-8}"

run() {
    local manifest="$1" jobs="$2"
    echo "=== ${manifest} (-j ${jobs}) ==="
    forest-acoustics run-experiment "configs/experiments/${manifest}.yaml" -j "${jobs}"
}

if [[ "${PHASE}" == "ab" || "${PHASE}" == "all" ]]; then
    run corrected_a_smoke 3
    run corrected_b_modules "${JOBS}"
fi

if [[ "${PHASE}" == "c" || "${PHASE}" == "all" ]]; then
    for stem in c_t1 c_t5 c_t6 c_propagation; do
        run "corrected_${stem}" "${JOBS}"
        run "legacyref_${stem}" "${JOBS}"
    done

    run corrected_c_t2 "${HEAVY_JOBS}"
    run legacyref_c_t2 "${JOBS}"

    python scripts/compare_corrected.py
fi

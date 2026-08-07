#!/usr/bin/env bash
# Execute the core_v3 programme.
#
#   bash scripts/run_core_v3.sh          # everything, in order
#   bash scripts/run_core_v3.sh b        # one stage
#   JOBS=8 bash scripts/run_core_v3.sh d
#
# Writes only into results/core_v3/ and appends per-batch provenance to
# analysis/core_v3/run_manifest.csv. Run the pre-flight validation first:
# a sweep that cannot be joined to its reference fails silently, not loudly.
set -euo pipefail
cd "$(dirname "$0")/.."

JOBS="${JOBS:-16}"
MANIFEST_LOG="analysis/core_v3/run_manifest.csv"

B=(core_b_comparison)
C=(core_c_reference core_c_mobile_reference core_c_static_mics)
D=(core_d_reference core_d_ugv_opportunity)

mkdir -p "$(dirname "$MANIFEST_LOG")"
if [[ ! -f "$MANIFEST_LOG" ]]; then
  echo "manifest,git_commit,master_seed,replications,cells,wall_clock_s,n_completed,n_infeasible,n_failed,finished_utc" \
    > "$MANIFEST_LOG"
fi

run_one() {
  local stem="$1"
  echo "=== ${stem} (-j ${JOBS}) ==="
  local start; start=$(date +%s)
  forest-acoustics run-experiment "configs/experiments/${stem}.yaml" -j "${JOBS}"
  local elapsed=$(( $(date +%s) - start ))
  RESULTS_ROOT=results/core_v3 python scripts/record_sensitivity_run.py "${stem}" "${elapsed}" >> "$MANIFEST_LOG"
  echo "=== ${stem} done in ${elapsed}s ==="
}

stages=("$@"); [[ ${#stages[@]} -eq 0 ]] && stages=(b c d)
for stage in "${stages[@]}"; do
  case "$stage" in
    b) for s in "${B[@]}"; do run_one "$s"; done ;;
    c) for s in "${C[@]}"; do run_one "$s"; done ;;
    d) for s in "${D[@]}"; do run_one "$s"; done ;;
    core_*) run_one "$stage" ;;
    *) echo "unknown stage: $stage" >&2; exit 2 ;;
  esac
done
echo; echo "run manifest: $MANIFEST_LOG"

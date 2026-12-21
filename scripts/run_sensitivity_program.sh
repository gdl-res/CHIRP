#!/usr/bin/env bash
# Execute the platform-sensitivity program's experiment batches.
#
#   bash scripts/run_sensitivity_program.sh            # everything, in order
#   bash scripts/run_sensitivity_program.sh a1 a2      # selected stages
#   JOBS=8 bash scripts/run_sensitivity_program.sh a3
#
# Writes only into results/platform_sensitivity_v1/ and appends one row per
# batch to analysis/platform_sensitivity_v1/run_manifest.csv (git commit, seed,
# wall clock, and the completed / infeasible / failed counts the specification
# requires as provenance).
#
# Run `python scripts/validate_sensitivity_manifests.py` first: it catches a
# broken reference join in seconds, which is otherwise only discovered as an
# empty comparison after the batches have already run.
#
# Measured cost (20 cores / 31 GB): the 72-cell reference manifest took 9m33s
# at -j16 for 720 replications, ~6.9 core-seconds per replication. Peak
# resident memory is ~1.1-1.3 GB per worker, including the 30-day cells, so
# -j16 fits comfortably; the 30-day tier still uses fewer workers as a margin.
set -euo pipefail

cd "$(dirname "$0")/.."

JOBS="${JOBS:-16}"
LONG_JOBS="${LONG_JOBS:-12}"
MANIFEST_LOG="analysis/platform_sensitivity_v1/run_manifest.csv"

A1=(sens_a1_reference sens_a1_uav_noise_dwell sens_a1_ugv_dwell_payload sens_a1_static_effort sens_a1_static_effort_random)
A2=(sens_a2_reference_d1 sens_a2_attrition_d1 sens_a2_refine_d1 sens_a2_reference_d7 sens_a2_attrition_d7 sens_a2_refine_d7)
A2_LONG=(sens_a2_reference_d30 sens_a2_attrition_d30 sens_a2_refine_d30)
A3=(sens_a3_propagation)
A4=(sens_a4_feasibility_stress)

mkdir -p "$(dirname "$MANIFEST_LOG")"
if [[ ! -f "$MANIFEST_LOG" ]]; then
  echo "manifest,git_commit,master_seed,replications,cells,wall_clock_s,n_completed,n_infeasible,n_failed,finished_utc" \
    > "$MANIFEST_LOG"
fi

run_one() {
  local stem="$1" jobs="$2"
  echo "=== ${stem} (-j ${jobs}) ==="
  local start
  start=$(date +%s)
  forest-acoustics run-experiment "configs/experiments/${stem}.yaml" -j "${jobs}"
  local elapsed=$(( $(date +%s) - start ))
  python scripts/record_sensitivity_run.py "${stem}" "${elapsed}" >> "$MANIFEST_LOG"
  echo "=== ${stem} done in ${elapsed}s ==="
}

stages=("$@")
if [[ ${#stages[@]} -eq 0 ]]; then
  stages=(a1 a2 a3 a4 a2_long)
fi

for stage in "${stages[@]}"; do
  case "$stage" in
    a1)      for s in "${A1[@]}";      do run_one "$s" "$JOBS"; done ;;
    a2)      for s in "${A2[@]}";      do run_one "$s" "$JOBS"; done ;;
    a2_long) for s in "${A2_LONG[@]}"; do run_one "$s" "$LONG_JOBS"; done ;;
    a3)      for s in "${A3[@]}";      do run_one "$s" "$JOBS"; done ;;
    a4)      for s in "${A4[@]}";      do run_one "$s" "$JOBS"; done ;;
    sens_*)  run_one "$stage" "$JOBS" ;;
    *) echo "unknown stage: $stage" >&2; exit 2 ;;
  esac
done

echo
echo "run manifest: $MANIFEST_LOG"

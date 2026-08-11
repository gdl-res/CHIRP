#!/usr/bin/env bash
# Execute the paper_v1 programme.
#
#   bash scripts/run_paper_v1.sh              # everything, in stage order
#   bash scripts/run_paper_v1.sh b            # one stage
#   JOBS=18 bash scripts/run_paper_v1.sh a e  # several stages
#
# Writes only into results/paper_v1/ and appends per-batch provenance to
# analysis/paper_v1/run_manifest.csv.
#
# Run the pre-flight first -- a sweep that cannot be joined to its reference
# fails silently, as a pooled mean rather than as an error:
#
#   python scripts/validate_paper_v1_manifests.py
#
# Stage order is not arbitrary. `b` and `c` are reproduction gates against
# core_v3; if either fails, something moved random-number consumption and every
# downstream number is suspect, so they run before the expensive stages.
set -euo pipefail
cd "$(dirname "$0")/.."

JOBS="${JOBS:-18}"
MANIFEST_LOG="analysis/paper_v1/run_manifest.csv"

B=(paper_b_comparison)
C=(paper_c_reference paper_c_mobile_reference paper_c_static_mics)
D=(paper_d_reference paper_d_ugv_opportunity)
A=(paper_a_reference_d1 paper_a_attrition_d1
   paper_a_reference_d7 paper_a_attrition_d7
   paper_a_reference_d30 paper_a_attrition_d30)
E=(paper_e_feasibility_stress)
F=(paper_f_seed_stability)
G=(paper_g_disturbance)
H=(paper_h_propagation)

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
  RESULTS_ROOT=results/paper_v1 python scripts/record_sensitivity_run.py "${stem}" "${elapsed}" \
    >> "$MANIFEST_LOG"
  echo "=== ${stem} done in ${elapsed}s ==="
}

stages=("$@"); [[ ${#stages[@]} -eq 0 ]] && stages=(b c d a e f g h)
for stage in "${stages[@]}"; do
  case "$stage" in
    b) for s in "${B[@]}"; do run_one "$s"; done ;;
    c) for s in "${C[@]}"; do run_one "$s"; done ;;
    d) for s in "${D[@]}"; do run_one "$s"; done ;;
    a) for s in "${A[@]}"; do run_one "$s"; done ;;
    e) for s in "${E[@]}"; do run_one "$s"; done ;;
    f) for s in "${F[@]}"; do run_one "$s"; done ;;
    g) for s in "${G[@]}"; do run_one "$s"; done ;;
    h) for s in "${H[@]}"; do run_one "$s"; done ;;
    paper_*) run_one "$stage" ;;
    *) echo "unknown stage: $stage" >&2; exit 2 ;;
  esac
done
echo; echo "run manifest: $MANIFEST_LOG"

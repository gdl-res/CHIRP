#!/usr/bin/env bash
#
# reproduce_pilots.sh -- reproduce the representative Priority-1/2/3 pilot
# experiments end to end.
#
# Runs the three bundled pilot experiment manifests
# (configs/experiments/priority1_pilot.yaml, priority2_disturbance.yaml,
# priority3_ablation.yaml) through the installed `forest-acoustics
# run-experiment` command, then re-runs `forest-acoustics aggregate` on each
# resulting output directory (redundant with the aggregation `run-experiment`
# already performs, but makes the two-step "run then aggregate" reproduction
# workflow from CLAUDE.md's CLI-expectations section explicit and gives a
# deterministic point to re-aggregate from if a pilot is re-run with
# `--no-aggregate` or interrupted and resumed).
#
# Usage:
#   bash scripts/reproduce_pilots.sh [OUTPUT_ROOT]
#
#   OUTPUT_ROOT defaults to results/reproduction/. Each pilot is written to
#   its own subdirectory under OUTPUT_ROOT (priority1_pilot/,
#   priority2_disturbance/, priority3_ablation/).
#
# Requires the forest_acoustics package to be installed (e.g.
# `pip install -e .`) so the `forest-acoustics` console script is on PATH.
# Run from the repository root so the manifests' relative config paths
# resolve correctly.
#
# This script does not create any git commit and adds no AI attribution to
# any output.

set -euo pipefail

OUTPUT_ROOT="${1:-results/reproduction}"

MANIFESTS=(
  "configs/experiments/priority1_pilot.yaml"
  "configs/experiments/priority2_disturbance.yaml"
  "configs/experiments/priority3_ablation.yaml"
)

echo "Reproducing pilot experiments into: ${OUTPUT_ROOT}"

for manifest in "${MANIFESTS[@]}"; do
  name="$(basename "${manifest}" .yaml)"
  out_dir="${OUTPUT_ROOT}/${name}"

  echo "=== ${name}: running ${manifest} -> ${out_dir} ==="
  forest-acoustics run-experiment "${manifest}" --output-dir "${out_dir}"

  echo "=== ${name}: aggregating ${out_dir} ==="
  forest-acoustics aggregate "${out_dir}"

  echo "=== ${name}: done ==="
done

echo "All pilot experiments reproduced under: ${OUTPUT_ROOT}"

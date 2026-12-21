"""Measure per-replication cost and memory for the sensitivity program's cells.

    python scripts/probe_sensitivity_runtime.py
    python scripts/probe_sensitivity_runtime.py --reps 3 --include-d30

Runtime estimates for this repository have been wrong twice historically
(HANDOFF.md), and the 30-day attrition tier is the single largest line item in
the program's budget -- projected from a linear-in-duration model that has never
been measured. This script measures it instead, on the actual manifests, before
anything long is launched.

Reports, per probed cell: wall-clock seconds per replication, peak resident
memory, and the projected cost of the batch that cell represents. Writes
nothing except an optional CSV; simulation output goes to a temporary directory
that is deleted afterwards.
"""

from __future__ import annotations

import argparse
import csv
import resource
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from sensitivity.qc import load_manifest  # noqa: E402

from forest_acoustics.experiments.matrix import generate_scenarios  # noqa: E402
from forest_acoustics.simulation.engine import run_simulation  # noqa: E402

CONFIGS = REPO / "configs" / "experiments"


@dataclass(frozen=True)
class Probe:
    """One cell to time, identified by the factor levels that select it."""

    label: str
    manifest: str
    select: dict[str, str]
    #: Replications the batch this cell represents will actually run.
    batch_replications: int


#: Chosen to span the cost drivers: survey duration (the suspected dominant
#: one), landscape size, platform, and the payload/array configuration that was
#: previously blamed for the corrected program's heavy tiers.
PROBES = [
    Probe("A1 static, small, d1", "sens_a1_reference",
          {"platform": "static", "context": "anchor", "attenuation": "none"}, 720),
    Probe("A1 uav, small, d1", "sens_a1_reference",
          {"platform": "uav", "context": "anchor", "attenuation": "none"}, 720),
    Probe("A1 ugv, large+low, d1", "sens_a1_reference",
          {"platform": "ugv", "context": "cryptic_rare_hard", "attenuation": "none"}, 720),
    Probe("A1 ugv_array, large+low, d1", "sens_a1_reference",
          {"platform": "ugv_array", "context": "cryptic_rare_hard", "attenuation": "none"}, 720),
    Probe("A1 uav sweep cell, d1", "sens_a1_uav_noise_dwell",
          {"platform": "uav", "uav_noise": "noise0", "uav_dwell": "dwell4",
           "context": "anchor", "attenuation": "none"}, 3600),
    Probe("A1 ugv sweep cell, d1", "sens_a1_ugv_dwell_payload",
          {"platform": "ugv", "ugv_dwell": "dwell4", "ugv_payload": "payload1p5",
           "context": "cryptic_rare_hard", "attenuation": "none"}, 4320),
    Probe("A2 static, hard, d7", "sens_a2_attrition_d7",
          {"platform": "static", "attrition": "a0p05",
           "context": "cryptic_rare_hard", "attenuation": "none"}, 540),
    Probe("A2 ugv_array, hard, d7", "sens_a2_reference_d7",
          {"platform": "ugv_array", "context": "cryptic_rare_hard", "attenuation": "none"}, 180),
    Probe("A4 ugv, extreme terrain", "sens_a4_feasibility_stress",
          {"platform": "ugv", "context": "stress_extreme_tight", "attenuation": "none"}, 1920),
]

D30_PROBES = [
    Probe("A2 static, hard, d30", "sens_a2_attrition_d30",
          {"platform": "static", "attrition": "a0p05",
           "context": "cryptic_rare_hard", "attenuation": "none"}, 180),
    Probe("A2 ugv_array, hard, d30", "sens_a2_reference_d30",
          {"platform": "ugv_array", "context": "cryptic_rare_hard", "attenuation": "none"}, 60),
]


def _select(probe: Probe):
    cells = generate_scenarios(load_manifest(CONFIGS / f"{probe.manifest}.yaml"))
    for cell in cells:
        if all(cell.factor_levels.get(k) == v for k, v in probe.select.items()):
            return cell
    raise LookupError(f"{probe.manifest}: no cell matching {probe.select}")


def _peak_rss_mb() -> float:
    """Peak resident memory of this process, in MB (Linux reports KB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def time_probe(probe: Probe, reps: int) -> dict[str, object]:
    cell = _select(probe)
    cfg = cell.config.model_copy(
        update={"simulation": cell.config.simulation.model_copy(update={"replications": reps})}
    )
    before_mb = _peak_rss_mb()
    tmp = Path(tempfile.mkdtemp(prefix="sens_probe_"))
    try:
        start = time.perf_counter()
        run_simulation(cfg, tmp)
        elapsed = time.perf_counter() - start
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    peak_mb = _peak_rss_mb()

    per_rep = elapsed / reps
    return {
        "label": probe.label,
        "manifest": probe.manifest,
        "duration_s": cfg.simulation.duration_s,
        "reps_timed": reps,
        "wall_s": round(elapsed, 2),
        "s_per_replication": round(per_rep, 2),
        "peak_rss_mb": round(peak_mb, 1),
        "peak_rss_delta_mb": round(peak_mb - before_mb, 1),
        "batch_replications": probe.batch_replications,
        "batch_core_hours": round(per_rep * probe.batch_replications / 3600.0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=2,
                        help="replications to time per probe (default 2)")
    parser.add_argument("--include-d30", action="store_true",
                        help="also time the 30-day cells (slow, but they are the gate)")
    parser.add_argument("--csv", type=Path, default=None, help="write the table here")
    parser.add_argument("--only", default=None,
                        help="substring filter on the probe label; peak memory is a "
                             "process high-water mark, so probe one cell at a time "
                             "in a fresh process when the memory number matters")
    args = parser.parse_args()

    probes = PROBES + (D30_PROBES if args.include_d30 else [])
    if args.only:
        probes = [p for p in probes if args.only in p.label]
    if not probes:
        print("no probes selected")
        return 1
    rows: list[dict[str, object]] = []

    header = f"{'cell':32s} {'dur_s':>8s} {'s/rep':>8s} {'peakMB':>8s} {'batch core-h':>13s}"
    print(header)
    print("-" * len(header))
    for probe in probes:
        row = time_probe(probe, args.reps)
        rows.append(row)
        print(f"{row['label']:32s} {row['duration_s']:8g} {row['s_per_replication']:8.2f} "
              f"{row['peak_rss_mb']:8.1f} {row['batch_core_hours']:13.2f}")

    total_core_h = sum(float(r["batch_core_hours"]) for r in rows)
    print(f"\nprobed cells represent {total_core_h:.1f} core-hours of batch work")
    print("(this is NOT the whole program: it is the sum over the probed cells' own batches)")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

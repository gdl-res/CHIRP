"""Emit one provenance row for a completed sensitivity batch.

    python scripts/record_sensitivity_run.py sens_a1_reference 573

Called by ``scripts/run_sensitivity_program.sh``, which appends the row to
``analysis/platform_sensitivity_v1/run_manifest.csv``. Separate from the shell
script because reading the run's own outputs -- how many replications completed,
how many were infeasible, how many failed -- needs the parquet tables, and
because the specification requires those counts to be recorded rather than
inferred later.
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
#: Which results root to read. Overridable so the same recorder serves more than
#: one programme; defaults to the sensitivity programme's root.
RESULTS = REPO / os.environ.get("RESULTS_ROOT", "results/platform_sensitivity_v1")


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, OSError):
        return "unknown"


def main(stem: str, wall_clock_s: str) -> int:
    run_dir = RESULTS / stem
    replications = pd.read_parquet(run_dir / "replication_metrics.parquet")
    failures_path = run_dir / "failures.parquet"
    n_failed = len(pd.read_parquet(failures_path)) if failures_path.exists() else 0

    status = replications.get("status", pd.Series(dtype=object))
    manifest = pd.read_json(run_dir / "manifest.json", typ="series")

    print(
        ",".join(
            str(value)
            for value in (
                stem,
                _git_commit(),
                manifest.get("master_seed", ""),
                # Per-cell replication count, read back from the data rather
                # than the manifest (which records scenarios, not replications).
                int(replications.groupby("scenario_id").size().max()),
                replications["scenario_id"].nunique(),
                wall_clock_s,
                int((status == "completed").sum()),
                int((status == "infeasible").sum()),
                n_failed,
                datetime.now(UTC).isoformat(timespec="seconds"),
            )
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))

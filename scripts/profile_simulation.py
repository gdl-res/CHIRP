"""Milestone-8 performance profile: time `run_simulation` on the bundled
single-run scenarios.

Times :func:`forest_acoustics.simulation.engine.run_simulation` on a fixed,
deterministic set of small end-to-end scenarios (the same configs used by
the Milestone smoke/acceptance tests):

- ``smoke``:  ``configs/experiments/smoke.yaml``  (Priority-0 smoke scenario)
- ``static``: ``configs/experiments/m2_static.yaml`` (Milestone-2 static survey)
- ``uav``:    ``configs/experiments/m3_uav.yaml``    (Milestone-3 UAV survey)
- ``ugv``:    ``configs/experiments/m4_ugv.yaml``    (Milestone-4 UGV survey)

Each run is written into its own :class:`tempfile.TemporaryDirectory` --
never into the repository's ``results/`` directory -- which is cleaned up
automatically once the timing for that scenario completes.

For every scenario, prints the mean wall-clock time (seconds, via
:func:`time.perf_counter`) over ``--repeat`` runs, plus the total number of
call events generated and acoustic detections recorded (summed across
replications), read back from the run's ``replication_metrics.parquet``
where the ``n_calls``/``n_detections`` columns are present (the Milestone-1
stub path -- which the fallback config in `forest_acoustics.cli` would hit,
though none of the four bundled configs here do -- has no such columns, in
which case ``n/a`` is printed instead).

These timings are hardware- and load-dependent: they characterize relative
scenario cost and rough absolute magnitude on whatever machine the profiler
is run on, not a portable performance guarantee. See ``docs/performance.md``
for measured figures from one development environment and how to interpret
them.

Usage::

    python scripts/profile_simulation.py
    python scripts/profile_simulation.py --scenario smoke --repeat 5
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

from forest_acoustics.config import load_config
from forest_acoustics.io import read_parquet
from forest_acoustics.simulation.engine import run_simulation

_REPO_ROOT = Path(__file__).resolve().parents[1]

#: scenario name -> config path, relative to the repository root. Fixed,
#: deterministic order so `--scenario` (default: all four) always reports in
#: the same sequence.
_SCENARIOS: dict[str, Path] = {
    "smoke": _REPO_ROOT / "configs" / "experiments" / "smoke.yaml",
    "static": _REPO_ROOT / "configs" / "experiments" / "m2_static.yaml",
    "uav": _REPO_ROOT / "configs" / "experiments" / "m3_uav.yaml",
    "ugv": _REPO_ROOT / "configs" / "experiments" / "m4_ugv.yaml",
}


def _sum_metric(output_dir: Path, column: str) -> float | None:
    """Sum `column` across `output_dir/replication_metrics.parquet` rows.

    Returns `None` if the file or column is absent (e.g. the Milestone-1
    stub path, which has no `n_calls`/`n_detections` columns).
    """
    metrics_path = output_dir / "replication_metrics.parquet"
    if not metrics_path.is_file():
        return None
    frame = read_parquet(metrics_path)
    if column not in frame.columns:
        return None
    return float(frame[column].sum())


def _profile_one(name: str, config_path: Path, *, repeat: int) -> None:
    cfg = load_config(config_path)

    durations_s: list[float] = []
    n_calls: float | None = None
    n_detections: float | None = None

    for _ in range(repeat):
        with tempfile.TemporaryDirectory(prefix=f"forest_acoustics_profile_{name}_") as tmp:
            start = time.perf_counter()
            run_dir = run_simulation(cfg, output_dir=tmp)
            durations_s.append(time.perf_counter() - start)

            n_calls = _sum_metric(run_dir, "n_calls")
            n_detections = _sum_metric(run_dir, "n_detections")

    mean_s = sum(durations_s) / len(durations_s)
    calls_str = f"{n_calls:.0f}" if n_calls is not None else "n/a"
    detections_str = f"{n_detections:.0f}" if n_detections is not None else "n/a"

    print(
        f"{name:8s} mean={mean_s:8.4f}s over {repeat} run(s)  "
        f"(per-run: {[f'{d:.4f}' for d in durations_s]})  "
        f"n_calls={calls_str} n_detections={detections_str}"
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Time run_simulation on the bundled single-run scenarios "
            "(smoke, static, uav, ugv). Timings are hardware-dependent."
        ),
    )
    parser.add_argument(
        "--scenario",
        choices=sorted(_SCENARIOS),
        default=None,
        help="Profile only this scenario (default: profile all four, in order).",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Number of repeated runs per scenario to average over (default: %(default)s).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Profile one or all bundled scenarios and print per-scenario timings.

    Returns:
        0 on success, 1 if `--repeat` is not positive or a scenario config
        fails to load/run.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.repeat < 1:
        print("ERROR: --repeat must be >= 1", file=sys.stderr)
        return 1

    names = [args.scenario] if args.scenario is not None else list(_SCENARIOS)

    print(f"Profiling {len(names)} scenario(s), {args.repeat} repeat(s) each.")
    try:
        for name in names:
            _profile_one(name, _SCENARIOS[name], repeat=args.repeat)
    except Exception as exc:  # noqa: BLE001 -- report cleanly, never a bare traceback
        print(f"ERROR: profiling failed: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Milestone-1 installation-verification script.

Runs the Priority-0 smoke scenario (``configs/experiments/smoke.yaml``)
twice into independent temporary output directories and checks that:

1. ``forest_acoustics`` imports and reports a version;
2. the smoke config loads and validates;
3. each run produces the complete standard output tree (see CLAUDE.md,
   "Output and provenance");
4. the two runs are fully deterministic: ``replication_metrics.parquet``
   and ``aggregated_metrics.parquet`` are content-identical (after sorting
   by ``["platform", "replication_id"]``) across the two runs, and
   :func:`forest_acoustics.simulation.engine.make_run_id` is stable across
   repeated config loads.

Nothing is written under the repository's ``results/`` directory: every run
goes into a :class:`tempfile.TemporaryDirectory`, which is cleaned up
automatically regardless of outcome.

This script is intended to back a ``forest-acoustics verify``-style CLI
command and to be runnable directly::

    python scripts/verify_installation.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SMOKE_CONFIG_PATH = _REPO_ROOT / "configs" / "experiments" / "smoke.yaml"

_EXPECTED_FILES: tuple[str, ...] = (
    "manifest.json",
    "resolved_config.yaml",
    "software_environment.txt",
    "replication_metrics.parquet",
    "aggregated_metrics.parquet",
    "scenario_table.parquet",
    "failures.parquet",
)
_EXPECTED_SUBDIRS: tuple[str, ...] = ("logs", "checkpoints", "figures")

#: Metric parquet files whose content must be identical across repeated
#: runs of an identical resolved config (Milestone-1 determinism contract).
_DETERMINISM_FILES: tuple[str, ...] = ("replication_metrics.parquet", "aggregated_metrics.parquet")
_SORT_KEYS: tuple[str, ...] = ("platform", "replication_id")


def _check(label: str, passed: bool, detail: str = "") -> bool:
    """Print a ``PASS``/``FAIL`` line for one check and return ``passed``."""
    status = "PASS" if passed else "FAIL"
    suffix = f" -- {detail}" if detail and not passed else ""
    print(f"[{status}] {label}{suffix}")
    return passed


def run_checks() -> int:
    """Run all installation-verification checks.

    Returns:
        0 if every check passed, 1 otherwise.
    """
    # Imported lazily (rather than at module scope) so that an import
    # failure itself is caught and reported as a normal failed check
    # instead of crashing the script before any output is produced.
    try:
        import forest_acoustics
        from forest_acoustics.config import load_config
        from forest_acoustics.io import read_parquet, simulator_version
        from forest_acoustics.simulation.engine import make_run_id, run_simulation
    except Exception as exc:  # noqa: BLE001 -- report any import failure as a check
        print(f"[FAIL] import forest_acoustics -- {exc!r}")
        return 1

    all_passed = True

    print(f"forest_acoustics version: {forest_acoustics.__version__}")
    print(f"simulator_version(): {simulator_version()}")
    all_passed &= _check(
        "package version reported", bool(forest_acoustics.__version__ and simulator_version())
    )

    try:
        cfg_a = load_config(_SMOKE_CONFIG_PATH)
        cfg_b = load_config(_SMOKE_CONFIG_PATH)
        all_passed &= _check("load smoke config", True)
    except Exception as exc:  # noqa: BLE001
        _check("load smoke config", False, repr(exc))
        return 1

    all_passed &= _check(
        "make_run_id stable across repeated config loads",
        make_run_id(cfg_a) == make_run_id(cfg_b),
    )

    with (
        tempfile.TemporaryDirectory(prefix="forest_acoustics_verify_a_") as tmp_a,
        tempfile.TemporaryDirectory(prefix="forest_acoustics_verify_b_") as tmp_b,
    ):
        try:
            run_dir_a = run_simulation(cfg_a, output_dir=tmp_a)
            run_dir_b = run_simulation(cfg_b, output_dir=tmp_b)
            all_passed &= _check("run smoke scenario twice", True)
        except Exception as exc:  # noqa: BLE001
            _check("run smoke scenario twice", False, repr(exc))
            return 1

        for label, run_dir in (("run A", run_dir_a), ("run B", run_dir_b)):
            for filename in _EXPECTED_FILES:
                all_passed &= _check(f"{label}: {filename} exists", (run_dir / filename).is_file())
            for subdir in _EXPECTED_SUBDIRS:
                all_passed &= _check(f"{label}: {subdir}/ exists", (run_dir / subdir).is_dir())

        for filename in _DETERMINISM_FILES:
            try:
                frame_a = read_parquet(run_dir_a / filename)
                frame_b = read_parquet(run_dir_b / filename)
                sort_cols = [c for c in _SORT_KEYS if c in frame_a.columns]
                if sort_cols:
                    frame_a = frame_a.sort_values(by=sort_cols, kind="stable").reset_index(
                        drop=True
                    )
                    frame_b = frame_b.sort_values(by=sort_cols, kind="stable").reset_index(
                        drop=True
                    )
                identical = frame_a.equals(frame_b)
            except Exception as exc:  # noqa: BLE001
                identical = False
                print(f"    ({filename} comparison raised {exc!r})")
            all_passed &= _check(f"{filename} identical across repeated runs", identical)

    if all_passed:
        print("All installation-verification checks PASSED.")
        return 0
    print("One or more installation-verification checks FAILED.")
    return 1


if __name__ == "__main__":
    raise SystemExit(run_checks())

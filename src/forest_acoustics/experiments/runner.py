"""Milestone-5 experiment-batch executor: run a scenario matrix with
failure recovery and resumability.

`run_experiment` expands an :class:`~forest_acoustics.config.ExperimentManifest`
into its :class:`~forest_acoustics.experiments.matrix.ScenarioCell` list (via
:func:`~forest_acoustics.experiments.matrix.generate_scenarios`) and executes
each cell through :func:`forest_acoustics.simulation.engine.run_simulation`,
one cell at a time, writing the fixed experiment output-directory contract:

.. code-block:: text

    <output_dir>/
      manifest.json                 # experiment-level manifest + provenance
      resolved_manifest.yaml        # resolved manifest dict, deterministic YAML
      scenario_table.parquet        # one row per scenario_id
      checkpoint.json               # {"completed": [scenario_id, ...]}
      failures.parquet              # one row per FAILED cell this run
      cells/<scenario_id>/          # run_simulation's per-cell output tree

``resolved_manifest.yaml`` is written *before* the first cell executes; every
other file above is written after the cell loop finishes. That ordering is what
makes an interrupted batch resumable at all: :func:`run_experiment` rebuilds the
scenario matrix from that file, so a batch killed mid-pass (crash, reboot,
SIGKILL) can be resumed against the cells it already completed. Do not move the
write back to the end of the function.

Fresh vs. resume semantics
---------------------------
- ``resume=False`` (the default): every cell in the matrix is (re-)executed
  unconditionally. Existing ``cells/<scenario_id>`` directories from a prior
  run are not deleted first, but ``run_simulation`` overwrites their contents
  in place. Any pre-existing ``checkpoint.json`` is reset to empty before
  execution starts, so the checkpoint written at the end reflects only this
  run's completions -- never stale completions from an earlier, unrelated
  batch in the same ``output_dir``.
- ``resume=True``: cells whose ``scenario_id`` is already present in
  ``checkpoint.json`` are skipped entirely (their ``cells/<scenario_id>``
  directory is left untouched); every other cell is executed.

A cell that raises during ``run_simulation`` is *never* marked completed
(see :mod:`forest_acoustics.simulation.checkpoint`), so a later
``resume=True`` call retries it. The batch itself never raises because one
cell failed -- the exception is caught, recorded as a `failures.parquet` row
(scenario_id, factor columns, platform, error type + message, and a short
traceback), and execution continues with the remaining cells.
"""

from __future__ import annotations

import hashlib
import json
import os
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

from forest_acoustics.config import ExperimentManifest, RunConfig
from forest_acoustics.experiments.matrix import (
    ScenarioCell,
    generate_scenarios,
    scenario_factor_columns,
)
from forest_acoustics.io import (
    simulator_version,
    write_failures,
    write_manifest,
    write_scenario_table,
)
from forest_acoustics.platforms.base import resolved_policy
from forest_acoustics.simulation.checkpoint import (
    mark_completed,
    read_completed,
    write_checkpoint,
)
from forest_acoustics.simulation.engine import run_simulation

__all__ = ["experiment_platform", "run_experiment"]

#: Fixed platform-name check order, matching
#: `forest_acoustics.simulation.engine._PLATFORM_ORDER`'s static -> uav -> ugv
#: dispatch precedence: if a cell's config happens to enable more than one
#: platform, the first one in this order is reported. `generate_scenarios`
#: cells built from a `platform` factor (the common case) only ever enable
#: exactly one.
_PLATFORM_ORDER: tuple[str, ...] = ("static", "uav", "ugv")


def experiment_platform(cfg: RunConfig) -> str:
    """Return the single enabled platform name (``"static"``/``"uav"``/``"ugv"``)
    for `cfg`.

    Raises:
        ValueError: if no platform is enabled in `cfg` (should not occur for
            a `RunConfig` that passed `forest_acoustics.config.validate_config`,
            which requires at least one enabled platform).
    """
    for platform in _PLATFORM_ORDER:
        if getattr(cfg.platforms, platform).enabled:
            return platform
    raise ValueError("no platform is enabled in this configuration")


def _run_one_cell(cell: ScenarioCell, cell_output_dir: Path) -> tuple[str, str, str]:
    """Execute one cell; return ``(scenario_id, "ok", "")`` or ``(id, error, tb)``.

    Module-level and picklable so it can run in a ``ProcessPoolExecutor`` worker.
    Never raises: any exception from ``run_simulation`` is captured and returned,
    so one cell's failure cannot abort a parallel batch. The cell's own config
    fully determines its randomness (via ``master_seed``/``SeedManager``), so the
    result is independent of which worker/order runs it -- parallel execution is
    byte-for-byte identical to sequential.
    """
    try:
        run_simulation(cell.config, cell_output_dir)
    except Exception as exc:  # noqa: BLE001 -- see run_experiment
        return (cell.scenario_id, _short_error(exc), _traceback_str(exc))
    return (cell.scenario_id, "ok", "")


def _short_error(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def _traceback_str(exc: BaseException) -> str:
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__, limit=10)).strip()


def _scenario_table_row(
    cell: ScenarioCell,
    *,
    platform: str,
    status: str,
) -> dict[str, object]:
    factor_columns = {
        key: value for key, value in scenario_factor_columns(cell).items() if key != "scenario_id"
    }
    row: dict[str, object] = {
        "scenario_id": cell.scenario_id,
        "replication_id": None,
        "seed": cell.config.simulation.master_seed,
        "platform": platform,
        "policy": resolved_policy(cell.config, platform),
        "budget_type": cell.config.experiment.budget_type.value,
        "simulator_version": simulator_version(),
        "status": status,
        "n_replications": cell.config.simulation.replications,
    }
    row.update(factor_columns)
    return row


def _failure_row(
    cell: ScenarioCell,
    *,
    platform: str,
    error: str,
    traceback_str: str,
) -> dict[str, object]:
    factor_columns = {
        key: value for key, value in scenario_factor_columns(cell).items() if key != "scenario_id"
    }
    row: dict[str, object] = {
        "scenario_id": cell.scenario_id,
        "replication_id": None,
        "seed": cell.config.simulation.master_seed,
        "platform": platform,
        "policy": resolved_policy(cell.config, platform),
        "budget_type": cell.config.experiment.budget_type.value,
        "simulator_version": simulator_version(),
        "status": "failed",
        "error": error,
        "traceback": traceback_str,
    }
    row.update(factor_columns)
    return row


def _experiment_manifest_id(manifest: ExperimentManifest) -> str:
    """A stable id for the experiment batch, derived from the resolved manifest.

    Mirrors `forest_acoustics.experiments.matrix._scenario_id`'s approach
    (sorted-key JSON -> SHA-256 -> first 12 hex chars) so that it is a pure,
    deterministic function of the manifest content -- independent of
    wall-clock time -- suitable as `manifest.json`'s `run_id` field.
    """
    payload = json.dumps(manifest.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def run_experiment(
    manifest: ExperimentManifest,
    *,
    output_dir: str | Path | None = None,
    resume: bool = False,
    jobs: int = 1,
) -> Path:
    """Execute every cell of `manifest`'s scenario matrix, with failure
    recovery and resumability.

    Args:
        manifest: the experiment manifest to expand and execute (see
            `forest_acoustics.experiments.matrix.generate_scenarios`).
        output_dir: destination directory for the experiment batch's outputs.
            Defaults to `manifest.output_dir`.
        resume: if `True`, scenario cells already recorded as completed in
            `checkpoint.json` under `output_dir` are skipped; otherwise every
            cell is (re-)executed (see module docstring for the fresh-vs-resume
            contract).
        jobs: number of worker processes. ``1`` (default) runs cells
            sequentially in-process. ``>1`` runs the pending cells across a
            ``ProcessPoolExecutor`` (clamped to ``[1, os.cpu_count()]``). Each
            cell is fully determined by its own config/seed, so parallel results
            are byte-for-byte identical to sequential; the checkpoint is updated
            in the parent as each worker completes (so an interrupted parallel
            run still resumes correctly), and the scenario/failure tables are
            sorted by ``scenario_id`` before writing for order-independent output.

    Returns:
        `output_dir` (as a :class:`Path`), containing the full experiment
        output-directory contract described in the module docstring.
    """
    resolved_output_dir = Path(output_dir) if output_dir is not None else Path(manifest.output_dir)
    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    cells_dir = resolved_output_dir / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)

    # Written BEFORE any cell runs: `resume` reconstructs the manifest from this
    # file, so a batch interrupted on its first pass (crash, reboot, SIGKILL)
    # would otherwise be unresumable -- its completed cells stranded on disk
    # with no manifest to expand the matrix from. Its content depends only on
    # `manifest`, so it is identical whenever the batch happens to stop.
    resolved_manifest_dict = manifest.model_dump(mode="json")
    with (resolved_output_dir / "resolved_manifest.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(resolved_manifest_dict, f, sort_keys=True, default_flow_style=False)

    scenarios = generate_scenarios(manifest)

    if resume:
        completed = read_completed(resolved_output_dir)
    else:
        completed = set()
        # A fresh run's checkpoint must reflect only this run's completions,
        # never stale completions left behind by an earlier batch that wrote
        # into the same output_dir.
        write_checkpoint(resolved_output_dir, completed)

    scenario_rows: list[dict[str, object]] = []
    failure_rows: list[dict[str, object]] = []
    cell_by_id = {cell.scenario_id: cell for cell in scenarios}
    platform_by_id = {cell.scenario_id: experiment_platform(cell.config) for cell in scenarios}

    # Cells already completed (resume) are recorded and skipped; the rest run.
    pending: list[ScenarioCell] = []
    for cell in scenarios:
        if resume and cell.scenario_id in completed:
            scenario_rows.append(
                _scenario_table_row(
                    cell, platform=platform_by_id[cell.scenario_id], status="completed"
                )
            )
        else:
            pending.append(cell)

    def _record(scenario_id: str, error: str, tb: str) -> None:
        # Handle one cell's result in the parent process (both paths). On
        # success: checkpoint + a completed scenario row. On failure: a failure
        # row + a failed scenario row; the cell is NOT checkpointed, so a later
        # resume retries it (CLAUDE.md: "Do not silently discard failed runs").
        cell = cell_by_id[scenario_id]
        platform = platform_by_id[scenario_id]
        if error == "ok":
            mark_completed(resolved_output_dir, scenario_id)
            completed.add(scenario_id)
            scenario_rows.append(_scenario_table_row(cell, platform=platform, status="completed"))
        else:
            failure_rows.append(
                _failure_row(cell, platform=platform, error=error, traceback_str=tb)
            )
            scenario_rows.append(_scenario_table_row(cell, platform=platform, status="failed"))

    n_jobs = max(1, min(jobs, os.cpu_count() or 1))
    if n_jobs == 1 or len(pending) <= 1:
        for cell in pending:
            _record(*_run_one_cell(cell, cells_dir / cell.scenario_id))
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            futures = [
                pool.submit(_run_one_cell, cell, cells_dir / cell.scenario_id) for cell in pending
            ]
            for future in futures:
                _record(*future.result())

    # Sort by scenario_id so the written tables are identical regardless of the
    # (possibly out-of-order) parallel completion sequence.
    scenario_rows.sort(key=lambda r: str(r["scenario_id"]))
    failure_rows.sort(key=lambda r: str(r["scenario_id"]))

    write_scenario_table(scenario_rows, resolved_output_dir)
    write_failures(failure_rows, resolved_output_dir)

    n_scenarios = len(scenarios)
    n_failed = len(failure_rows)
    n_completed = n_scenarios - n_failed
    master_seed = (
        manifest.master_seed
        if manifest.master_seed is not None
        else (scenarios[0].config.simulation.master_seed if scenarios else 0)
    )
    write_manifest(
        resolved_output_dir,
        run_id=_experiment_manifest_id(manifest),
        config_dict=resolved_manifest_dict,
        master_seed=master_seed,
        simulator_version=simulator_version(),
        status="completed" if n_failed == 0 else "completed_with_failures",
        extra={
            "name": manifest.name,
            "n_scenarios": n_scenarios,
            "n_completed": n_completed,
            "n_failed": n_failed,
        },
    )

    return resolved_output_dir

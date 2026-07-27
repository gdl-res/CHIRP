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
import traceback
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
        "policy": "none",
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
    exc: Exception,
) -> dict[str, object]:
    factor_columns = {
        key: value for key, value in scenario_factor_columns(cell).items() if key != "scenario_id"
    }
    row: dict[str, object] = {
        "scenario_id": cell.scenario_id,
        "replication_id": None,
        "seed": cell.config.simulation.master_seed,
        "platform": platform,
        "policy": "none",
        "budget_type": cell.config.experiment.budget_type.value,
        "simulator_version": simulator_version(),
        "status": "failed",
        "error": _short_error(exc),
        "traceback": _traceback_str(exc),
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

    Returns:
        `output_dir` (as a :class:`Path`), containing the full experiment
        output-directory contract described in the module docstring.
    """
    resolved_output_dir = Path(output_dir) if output_dir is not None else Path(manifest.output_dir)
    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    cells_dir = resolved_output_dir / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)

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

    for cell in scenarios:
        platform = experiment_platform(cell.config)

        if resume and cell.scenario_id in completed:
            scenario_rows.append(_scenario_table_row(cell, platform=platform, status="completed"))
            continue

        cell_output_dir = cells_dir / cell.scenario_id
        try:
            run_simulation(cell.config, cell_output_dir)
        except Exception as exc:  # noqa: BLE001 -- deliberately broad: one
            # cell's failure must never abort the batch (CLAUDE.md: "Do not
            # silently discard failed runs"; Milestone-5 acceptance: "failed
            # runs recoverable").
            failure_rows.append(_failure_row(cell, platform=platform, exc=exc))
            scenario_rows.append(_scenario_table_row(cell, platform=platform, status="failed"))
            continue

        mark_completed(resolved_output_dir, cell.scenario_id)
        completed.add(cell.scenario_id)
        scenario_rows.append(_scenario_table_row(cell, platform=platform, status="completed"))

    write_scenario_table(scenario_rows, resolved_output_dir)
    write_failures(failure_rows, resolved_output_dir)

    resolved_manifest_dict = manifest.model_dump(mode="json")
    with (resolved_output_dir / "resolved_manifest.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(resolved_manifest_dict, f, sort_keys=True, default_flow_style=False)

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

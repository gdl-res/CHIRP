"""Milestone-1 simulation engine: a trivial, fully deterministic run.

Purpose
-------
This module's only job at Milestone 1 is to prove that
config -> seeds -> IO -> provenance are wired together correctly and that a
run is byte-for-byte reproducible given an identical resolved configuration.
It does **not** implement real environment, ecological, acoustic, or
disturbance physics -- those arrive in later milestones (see CLAUDE.md,
"Implementation milestones"). Every quantity computed here is an explicit
placeholder ("stub"): a synthetic landscape grid and a handful of stub
per-(platform, replication) metrics, all drawn exclusively from the
:class:`~forest_acoustics.simulation.seeds.SeedManager` streams so that no
hidden global randomness or wall-clock dependence leaks into result tables.

Determinism contract
---------------------
``run_simulation`` must produce byte-identical ``replication_metrics.parquet``
and ``aggregated_metrics.parquet`` content across repeated calls with an
identical resolved config (independent of ``output_dir``). This holds
because:

- ``make_run_id`` is a pure function of the resolved config (which already
  embeds ``master_seed``);
- all randomness is drawn from :class:`SeedManager`-derived generators,
  never from :mod:`numpy.random` global state or :mod:`random`;
- no wall-clock timestamp or other non-deterministic value is written into
  any of the parquet tables (the manifest's ``created_utc`` field is the
  one place such a timestamp is permitted, per
  :mod:`forest_acoustics.io.metadata`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import mean

from forest_acoustics.config import (
    RunConfig,
    dump_resolved_config,
    resolved_config_dict,
    validate_config,
)
from forest_acoustics.io import (
    create_output_tree,
    get_logger,
    simulator_version,
    write_aggregated_metrics,
    write_failures,
    write_manifest,
    write_replication_metrics,
    write_scenario_table,
    write_software_environment,
)
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.state import RunState

#: Fixed platform iteration order. Significant for reproducibility of row
#: ordering in intermediate (pre-sort) construction; the final on-disk row
#: order is additionally stabilized by the sort performed inside the
#: `forest_acoustics.io.results` writers.
_PLATFORM_ORDER: tuple[str, ...] = ("static", "uav", "ugv")

#: Stub metric keys computed per (platform, replication). These are
#: explicit placeholders -- see module docstring -- and are named with a
#: `stub_` prefix (where not already an established descriptive name) so
#: that later milestones cannot mistake them for validated ecological or
#: operational metrics.
_STUB_METRIC_KEYS: tuple[str, ...] = ("mean_landscape", "stub_detection_rate", "stub_n_events")


def make_run_id(cfg: RunConfig) -> str:
    """Derive a short, stable run identifier from the resolved config.

    The identifier is the first 12 hex characters of the SHA-256 digest of
    the resolved configuration (serialized as sorted-key JSON). Since
    ``master_seed`` is itself a field of the resolved config, the run ID is
    implicitly a function of both the configuration and the seed. No
    timestamp or other non-deterministic input is used, so an identical
    config always yields an identical run ID -- keeping run directories
    reproducible across repeated invocations.
    """
    config_dict = resolved_config_dict(cfg)
    payload = json.dumps(config_dict, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return digest[:12]


def _build_landscape_grid(cfg: RunConfig, seed_manager: SeedManager) -> tuple[int, int, float]:
    """Build a placeholder synthetic environment grid.

    Returns ``(nx, ny, mean_value)``. This is a stand-in for the real
    terrain/canopy/habitat rasters implemented in Milestone 2
    (:mod:`forest_acoustics.environment`); it exists only to demonstrate
    that grid dimensions are derived from ``cfg.environment`` and that grid
    contents are drawn from the injected ``"landscape"`` RNG stream rather
    than any global random state.
    """
    nx = int(cfg.environment.width_m / cfg.environment.resolution_m)
    ny = int(cfg.environment.height_m / cfg.environment.resolution_m)
    grid = seed_manager.generator("landscape").random((ny, nx))
    return nx, ny, float(grid.mean())


def _stub_replication_row(
    *,
    scenario_id: str,
    platform: str,
    platform_index: int,
    replication_id: int,
    child_seed_manager: SeedManager,
    mean_landscape: float,
    budget_type_value: str,
) -> dict[str, object]:
    """Compute one stub replication-metric row.

    All values are placeholders (see module docstring) but are fully
    deterministic functions of ``(platform, replication_id, master_seed)``:
    the underlying draws come only from ``child_seed_manager``'s "calls" and
    "sensor" streams, and ``platform_index`` (the platform's fixed position
    in :data:`_PLATFORM_ORDER`) is mixed in analytically so that the three
    platforms do not collapse onto identical stub metrics for a shared
    replication index.
    """
    calls_gen = child_seed_manager.generator("calls")
    sensor_gen = child_seed_manager.generator("sensor")

    stub_n_events = int(calls_gen.poisson(lam=5.0 + platform_index))
    raw_rate = float(sensor_gen.random())
    # Deterministic, analytic (non-random) platform-dependent perturbation so
    # that otherwise-identical underlying draws still differ by platform.
    stub_detection_rate = min(1.0, raw_rate * (0.8 + 0.1 * platform_index))

    return {
        "scenario_id": scenario_id,
        "replication_id": replication_id,
        "seed": child_seed_manager.replication_seed(),
        "platform": platform,
        "policy": "none",
        "budget_type": budget_type_value,
        "simulator_version": simulator_version(),
        "status": "completed",
        "mean_landscape": mean_landscape,
        "stub_detection_rate": stub_detection_rate,
        "stub_n_events": stub_n_events,
    }


def _aggregate_by_platform(
    replication_rows: list[dict[str, object]],
    *,
    scenario_id: str,
    budget_type_value: str,
) -> list[dict[str, object]]:
    """Mean-aggregate the stub numeric metrics across replications, per platform."""
    by_platform: dict[str, list[dict[str, object]]] = {}
    for row in replication_rows:
        platform = str(row["platform"])
        by_platform.setdefault(platform, []).append(row)

    aggregated_rows: list[dict[str, object]] = []
    for platform in _PLATFORM_ORDER:
        rows = by_platform.get(platform)
        if not rows:
            continue
        aggregated_row: dict[str, object] = {
            "scenario_id": scenario_id,
            "replication_id": None,
            "seed": None,
            "platform": platform,
            "policy": "none",
            "budget_type": budget_type_value,
            "simulator_version": simulator_version(),
            "status": "aggregated",
        }
        for key in _STUB_METRIC_KEYS:
            aggregated_row[key] = mean(float(row[key]) for row in rows)  # type: ignore[arg-type]
        aggregated_rows.append(aggregated_row)
    return aggregated_rows


def run_simulation(cfg: RunConfig, output_dir: str | Path | None = None) -> Path:
    """Run the Milestone-1 trivial deterministic simulation.

    Validates ``cfg``, writes the standard provenance artifacts (resolved
    config, software environment, manifest), draws a placeholder synthetic
    landscape grid and stub per-(platform, replication) metrics from
    :class:`SeedManager`-derived generators, and writes the standard result
    tables (`replication_metrics`, `aggregated_metrics`, `scenario_table`,
    `failures`).

    Args:
        cfg: a fully resolved, already-validated-or-validatable
            :class:`RunConfig`.
        output_dir: destination directory for this run's outputs. If
            ``None``, defaults to ``cfg.experiment.output_dir / make_run_id(cfg)``.

    Returns:
        The output directory path (as a :class:`Path`).
    """
    validate_config(cfg)

    run_id = make_run_id(cfg)
    if output_dir is None:
        output_dir = Path(cfg.experiment.output_dir) / run_id
    output_dir = Path(output_dir)

    scenario_id = run_id
    enabled_platforms = tuple(p for p in _PLATFORM_ORDER if getattr(cfg.platforms, p).enabled)
    state = RunState(
        run_id=run_id,
        output_dir=output_dir,
        config=cfg,
        scenario_id=scenario_id,
        enabled_platforms=enabled_platforms,
    )

    logger = get_logger("forest_acoustics.engine")
    logger.info(
        "starting run run_id=%s scenario_id=%s output_dir=%s platforms=%s",
        state.run_id,
        state.scenario_id,
        state.output_dir,
        state.enabled_platforms,
    )

    create_output_tree(state.output_dir)
    dump_resolved_config(state.config, state.output_dir / "resolved_config.yaml")
    write_software_environment(state.output_dir)

    seed_manager = SeedManager(state.config.simulation.master_seed)
    nx, ny, mean_landscape = _build_landscape_grid(state.config, seed_manager)
    budget_type_value = state.config.experiment.budget_type.value

    replication_rows: list[dict[str, object]] = []
    for platform_index, platform in enumerate(_PLATFORM_ORDER):
        if platform not in state.enabled_platforms:
            continue
        for replication_id in range(state.config.simulation.replications):
            child_seed_manager = seed_manager.replication(replication_id)
            replication_rows.append(
                _stub_replication_row(
                    scenario_id=state.scenario_id,
                    platform=platform,
                    platform_index=platform_index,
                    replication_id=replication_id,
                    child_seed_manager=child_seed_manager,
                    mean_landscape=mean_landscape,
                    budget_type_value=budget_type_value,
                )
            )

    write_replication_metrics(replication_rows, state.output_dir)

    aggregated_rows = _aggregate_by_platform(
        replication_rows, scenario_id=state.scenario_id, budget_type_value=budget_type_value
    )
    write_aggregated_metrics(aggregated_rows, state.output_dir)

    scenario_row: dict[str, object] = {
        "scenario_id": state.scenario_id,
        "replication_id": None,
        "seed": None,
        "platform": "all",
        "policy": "none",
        "budget_type": budget_type_value,
        "simulator_version": simulator_version(),
        "status": "completed",
        "priority": state.config.experiment.priority,
        "n_platforms": len(state.enabled_platforms),
        "replications": state.config.simulation.replications,
        "grid_nx": nx,
        "grid_ny": ny,
    }
    write_scenario_table([scenario_row], state.output_dir)

    write_failures([], state.output_dir)

    write_manifest(
        state.output_dir,
        run_id=state.run_id,
        config_dict=resolved_config_dict(state.config),
        master_seed=state.config.simulation.master_seed,
        simulator_version=simulator_version(),
    )

    logger.info("completed run run_id=%s output_dir=%s", state.run_id, state.output_dir)
    return state.output_dir

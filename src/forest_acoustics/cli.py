"""Command-line interface for `forest_acoustics`.

Thin wiring layer only: every command below loads/validates configuration
through :mod:`forest_acoustics.config`, executes runs through
:mod:`forest_acoustics.simulation.engine`, and reports provenance through
:mod:`forest_acoustics.io`. No scientific logic lives here.

Expected (non-bug) failures -- a missing file, a malformed YAML document, or
a config that fails schema/cross-field validation -- are caught and reported
as a single ``ERROR: <message>`` line on stderr with a non-zero exit code.
They are deliberately not allowed to surface as a raw Python traceback to a
CLI user. Any other, unexpected exception is also converted to a clean
``ERROR: unexpected error: ...`` message rather than propagating, since a
CLI entry point must never crash with a traceback for user-facing errors.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import NoReturn

import click
import yaml
from pydantic import ValidationError

from forest_acoustics import __version__
from forest_acoustics.config import (
    ConfigError,
    ExperimentManifest,
    RunConfig,
    load_config,
    validate_config,
)
from forest_acoustics.experiments import (
    aggregate_experiment,
    load_experiment_manifest,
    prune_cells,
    run_experiment,
)
from forest_acoustics.io import read_parquet, simulator_version
from forest_acoustics.simulation.engine import run_simulation

#: Exceptions considered "expected" (i.e. user/config error, not a bug).
_EXPECTED_ERRORS: tuple[type[Exception], ...] = (
    ConfigError,
    ValidationError,
    FileNotFoundError,
    yaml.YAMLError,
    TypeError,
    OSError,
    KeyError,
    RuntimeError,
)

#: Path to the priority-0 smoke scenario, relative to the repository root.
_SMOKE_CONFIG_RELATIVE = Path("configs/experiments/smoke.yaml")

#: Minimal fallback configuration used by `verify` if the smoke scenario
#: file cannot be located (e.g. a non-editable install without `configs/`).
#: Deliberately tiny (single replication, one enabled platform, short
#: duration) so the self-check stays fast.
_FALLBACK_SMOKE_CONFIG: dict[str, object] = {
    "simulation": {
        "duration_s": 60,
        "timestep_s": 1,
        "master_seed": 1,
        "replications": 1,
    },
    "environment": {"width_m": 20, "height_m": 20, "resolution_m": 10},
    "platforms": {
        "static": {"enabled": True},
        "uav": {"enabled": False},
        "ugv": {"enabled": False},
    },
    "experiment": {
        "priority": 0,
        "budget_type": "equal_time",
        "output_dir": "verify_smoke",
    },
}


def _fail(message: str) -> NoReturn:
    """Print a clean `ERROR: ...` line to stderr and exit non-zero."""
    click.echo(f"ERROR: {message}", err=True)
    raise SystemExit(1)


def _load_and_validate(path: str) -> RunConfig:
    """Load `path`, converting expected failures into `_fail`.

    `load_config` already performs both pydantic schema validation and
    `forest_acoustics.config.validation.validate_config` cross-field
    validation internally; the explicit `validate_config` call here is a
    cheap, idempotent second pass that keeps this helper correct even if a
    future caller passes in a `RunConfig` built by some other path.
    """
    try:
        cfg = load_config(path)
        validate_config(cfg)
    except _EXPECTED_ERRORS as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001 - never let a bare traceback reach the user
        _fail(f"unexpected error: {exc}")
    return cfg


@click.group()
@click.version_option(__version__, prog_name="forest-acoustics")
def main() -> None:
    """forest-acoustics: forest acoustic-monitoring simulation CLI."""


@main.command("validate-config")
@click.argument("path", type=click.Path(exists=False))
def validate_config_cmd(path: str) -> None:
    """Load and validate the configuration at PATH."""
    cfg = _load_and_validate(path)

    enabled = [
        name
        for name, platform_cfg in (
            ("static", cfg.platforms.static),
            ("uav", cfg.platforms.uav),
            ("ugv", cfg.platforms.ugv),
        )
        if platform_cfg.enabled
    ]
    click.echo(f"OK: {path}")
    click.echo(
        f"priority={cfg.experiment.priority} "
        f"budget_type={cfg.experiment.budget_type.value} "
        f"platforms={','.join(enabled) if enabled else 'none'} "
        f"replications={cfg.simulation.replications}"
    )


@main.command("run")
@click.argument("path", type=click.Path(exists=False))
@click.option(
    "-o",
    "--output-dir",
    "output_dir",
    type=click.Path(file_okay=False),
    default=None,
    help="Destination directory for run outputs (defaults to the config's experiment.output_dir).",
)
def run_cmd(path: str, output_dir: str | None) -> None:
    """Load, validate, and execute the scenario configuration at PATH."""
    cfg = _load_and_validate(path)
    try:
        run_dir = run_simulation(cfg, output_dir=output_dir)
    except _EXPECTED_ERRORS as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001 - never let a bare traceback reach the user
        _fail(f"unexpected error: {exc}")
    click.echo(str(run_dir))


def _read_experiment_manifest_json(output_dir: Path) -> dict[str, object]:
    """Read `<output_dir>/manifest.json`, converting expected failures into `_fail`."""
    manifest_path = output_dir / "manifest.json"
    try:
        with manifest_path.open(encoding="utf-8") as f:
            return json.load(f)
    except _EXPECTED_ERRORS as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001 - never let a bare traceback reach the user
        _fail(f"unexpected error: {exc}")


def _print_experiment_summary(output_dir: Path) -> None:
    """Print a concise scenario/completed/failed summary plus written tables.

    Reads `n_scenarios` / `n_completed` / `n_failed` / `status` from
    `<output_dir>/manifest.json` (written by `run_experiment`), and lists
    whichever of the standard experiment-batch tables exist under
    `output_dir` (present tables depend on whether aggregation ran).
    """
    info = _read_experiment_manifest_json(output_dir)
    click.echo(f"output_dir: {output_dir}")
    click.echo(
        f"scenarios={info.get('n_scenarios', '?')} "
        f"completed={info.get('n_completed', '?')} "
        f"failed={info.get('n_failed', '?')} "
        f"status={info.get('status', '?')}"
    )
    table_names = (
        "scenario_table.parquet",
        "replication_metrics.parquet",
        "aggregated_metrics.parquet",
        "platform_comparison.parquet",
        "failures.parquet",
    )
    written = [name for name in table_names if (output_dir / name).is_file()]
    click.echo(f"tables: {', '.join(written) if written else '(none)'}")


@main.command("run-experiment")
@click.argument("manifest_path", type=click.Path(exists=False))
@click.option(
    "-o",
    "--output-dir",
    "output_dir",
    type=click.Path(file_okay=False),
    default=None,
    help="Destination directory for the experiment batch (defaults to the manifest's output_dir).",
)
@click.option(
    "--no-aggregate",
    is_flag=True,
    default=False,
    help="Skip aggregation (replication/aggregated/platform-comparison tables) after the batch"
    " runs.",
)
@click.option(
    "--primary-metric",
    "primary_metric",
    default="richness_recall",
    show_default=True,
    help="Ecological metric used for the platform-comparison table.",
)
@click.option(
    "--lower-is-better",
    is_flag=True,
    default=False,
    help="Treat lower --primary-metric values as better (e.g. an error metric) instead of higher.",
)
@click.option(
    "-j",
    "--jobs",
    type=int,
    default=1,
    show_default=True,
    help="Number of worker processes for the batch (clamped to the CPU count). Results are"
    " deterministic and identical to sequential execution.",
)
@click.option(
    "--prune-cells",
    "prune_cells_flag",
    is_flag=True,
    default=False,
    help="After aggregation, delete the per-cell cells/<id>/ subdirectories to save disk"
    " (keeps the experiment-level tables). Ignored with --no-aggregate.",
)
def run_experiment_cmd(
    manifest_path: str,
    output_dir: str | None,
    no_aggregate: bool,
    primary_metric: str,
    lower_is_better: bool,
    jobs: int,
    prune_cells_flag: bool,
) -> None:
    """Load MANIFEST_PATH and execute its full experiment scenario matrix."""
    try:
        manifest = load_experiment_manifest(manifest_path)
    except _EXPECTED_ERRORS as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001 - never let a bare traceback reach the user
        _fail(f"unexpected error: {exc}")

    try:
        result_dir = run_experiment(manifest, output_dir=output_dir, jobs=jobs)
        if not no_aggregate:
            aggregate_experiment(
                result_dir, primary_metric=primary_metric, higher_is_better=not lower_is_better
            )
            if prune_cells_flag:
                n_removed = prune_cells(result_dir)
                click.echo(
                    f"pruned {n_removed} per-cell director{'y' if n_removed == 1 else 'ies'}"
                )
    except _EXPECTED_ERRORS as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001 - never let a bare traceback reach the user
        _fail(f"unexpected error: {exc}")

    _print_experiment_summary(result_dir)


@main.command("resume")
@click.argument("output_dir", type=click.Path(exists=False, file_okay=False))
@click.option(
    "-j",
    "--jobs",
    type=int,
    default=1,
    show_default=True,
    help="Number of worker processes for the batch (clamped to the CPU count). Results are"
    " deterministic and identical to sequential execution.",
)
def resume_cmd(output_dir: str, jobs: int) -> None:
    """Resume an interrupted experiment batch under OUTPUT_DIR."""
    dir_path = Path(output_dir)
    resolved_manifest_path = dir_path / "resolved_manifest.yaml"
    if not resolved_manifest_path.is_file():
        _fail(f"not an experiment directory (missing resolved_manifest.yaml): {dir_path}")

    try:
        manifest = ExperimentManifest.from_yaml(resolved_manifest_path)
        result_dir = run_experiment(manifest, output_dir=dir_path, resume=True, jobs=jobs)
        aggregate_experiment(result_dir)
    except _EXPECTED_ERRORS as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001 - never let a bare traceback reach the user
        _fail(f"unexpected error: {exc}")

    _print_experiment_summary(result_dir)


@main.command("aggregate")
@click.argument("output_dir", type=click.Path(exists=False, file_okay=False))
@click.option(
    "--primary-metric",
    "primary_metric",
    default="richness_recall",
    show_default=True,
    help="Ecological metric used for the platform-comparison table.",
)
@click.option(
    "--lower-is-better",
    is_flag=True,
    default=False,
    help="Treat lower --primary-metric values as better (e.g. an error metric) instead of higher.",
)
def aggregate_cmd(output_dir: str, primary_metric: str, lower_is_better: bool) -> None:
    """(Re-)aggregate an experiment batch's per-cell metrics under OUTPUT_DIR."""
    dir_path = Path(output_dir)
    if not (dir_path / "scenario_table.parquet").is_file() or not (dir_path / "cells").is_dir():
        _fail(
            "not an experiment output directory "
            f"(missing scenario_table.parquet or cells/): {dir_path}"
        )

    try:
        aggregate_experiment(
            dir_path, primary_metric=primary_metric, higher_is_better=not lower_is_better
        )
    except _EXPECTED_ERRORS as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001 - never let a bare traceback reach the user
        _fail(f"unexpected error: {exc}")

    table_names = (
        "replication_metrics.parquet",
        "aggregated_metrics.parquet",
        "platform_comparison.parquet",
    )
    for name in table_names:
        click.echo(str(dir_path / name))


def _resolve_smoke_config_path() -> Path | None:
    """Locate `configs/experiments/smoke.yaml`, trying cwd then repo root.

    Returns `None` if neither location has the file, in which case `verify`
    falls back to `_FALLBACK_SMOKE_CONFIG`.
    """
    # `src/forest_acoustics/cli.py` -> `src/forest_acoustics` -> `src` -> repo root.
    repo_root_guess = Path(__file__).resolve().parents[2]
    candidates = (
        Path.cwd() / _SMOKE_CONFIG_RELATIVE,
        repo_root_guess / _SMOKE_CONFIG_RELATIVE,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


@main.command("verify")
def verify_cmd() -> None:
    """Run a self-contained installation smoke check.

    Confirms the package imports, runs a tiny smoke simulation into a
    temporary directory (never touching the repository's `results/`), and
    checks that the standard provenance artifacts were produced.
    """
    try:
        click.echo(f"forest_acoustics version: {__version__}")
        click.echo(f"simulator_version: {simulator_version()}")

        smoke_path = _resolve_smoke_config_path()
        with tempfile.TemporaryDirectory(prefix="forest_acoustics_verify_") as tmp:
            tmp_dir = Path(tmp)
            if smoke_path is not None:
                cfg = load_config(smoke_path)
            else:
                fallback_yaml = tmp_dir / "smoke_fallback.yaml"
                with fallback_yaml.open("w", encoding="utf-8") as f:
                    yaml.safe_dump(_FALLBACK_SMOKE_CONFIG, f)
                cfg = load_config(fallback_yaml)
            validate_config(cfg)

            result_dir = run_simulation(cfg, output_dir=tmp_dir / "run")

            required_artifacts = (
                "manifest.json",
                "replication_metrics.parquet",
                "resolved_config.yaml",
            )
            missing = [name for name in required_artifacts if not (result_dir / name).is_file()]
            if missing:
                raise RuntimeError(f"missing expected artifacts: {missing}")
    except Exception as exc:  # noqa: BLE001 - verify must report, never crash with a traceback
        click.echo(f"VERIFY FAILED: {exc}", err=True)
        raise SystemExit(1) from None

    click.echo("VERIFY OK")


@main.command("plot-phase-diagram")
@click.argument("output_dir", type=click.Path(exists=False, file_okay=False))
@click.option(
    "--factor-x",
    "factor_x",
    default=None,
    help="First factor column (bare or 'factor_'-prefixed name). Defaults to the first"
    " factor_* column present in platform_comparison.parquet.",
)
@click.option(
    "--factor-y",
    "factor_y",
    default=None,
    help="Second factor column (bare or 'factor_'-prefixed name). Defaults to the second"
    " factor_* column present in platform_comparison.parquet.",
)
@click.option(
    "-o",
    "--out",
    "out_path",
    type=click.Path(dir_okay=False),
    default=None,
    help="Destination PNG path (defaults to OUTPUT_DIR/figures/phase_diagram.png).",
)
def plot_phase_diagram_cmd(
    output_dir: str, factor_x: str | None, factor_y: str | None, out_path: str | None
) -> None:
    """Render a platform-selection phase diagram from OUTPUT_DIR's platform_comparison.parquet."""
    dir_path = Path(output_dir)
    parquet_path = dir_path / "platform_comparison.parquet"
    if not parquet_path.is_file():
        _fail(f"missing platform_comparison.parquet under {dir_path}")

    try:
        # Imported here (not at module top) so the rest of the CLI keeps working
        # in installs without the optional 'viz' (matplotlib) extra; only this
        # command needs it.
        from forest_acoustics.visualization import plot_phase_diagram

        table = read_parquet(parquet_path)
        factor_cols = [c for c in table.columns if isinstance(c, str) and c.startswith("factor_")]
        if factor_x is None or factor_y is None:
            if len(factor_cols) < 2:
                raise ValueError(
                    f"platform_comparison.parquet under {dir_path} has fewer than 2 "
                    f"factor_* columns to auto-select from ({factor_cols}); pass "
                    "--factor-x/--factor-y explicitly"
                )
            resolved_x = factor_x if factor_x is not None else factor_cols[0]
            resolved_y = factor_y if factor_y is not None else factor_cols[1]
        else:
            resolved_x, resolved_y = factor_x, factor_y

        target = (
            Path(out_path) if out_path is not None else dir_path / "figures" / "phase_diagram.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)

        written = plot_phase_diagram(table, resolved_x, resolved_y, out_path=target)
    except _EXPECTED_ERRORS as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001 - never let a bare traceback reach the user
        _fail(f"unexpected error: {exc}")

    click.echo(str(written))


if __name__ == "__main__":
    main()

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

import tempfile
from pathlib import Path
from typing import NoReturn

import click
import yaml
from pydantic import ValidationError

from forest_acoustics import __version__
from forest_acoustics.config import ConfigError, RunConfig, load_config, validate_config
from forest_acoustics.io import simulator_version
from forest_acoustics.simulation.engine import run_simulation

#: Exceptions considered "expected" (i.e. user/config error, not a bug).
_EXPECTED_ERRORS: tuple[type[Exception], ...] = (
    ConfigError,
    ValidationError,
    FileNotFoundError,
    yaml.YAMLError,
    TypeError,
    OSError,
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


if __name__ == "__main__":
    main()

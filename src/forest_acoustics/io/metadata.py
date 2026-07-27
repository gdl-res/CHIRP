"""Run provenance metadata: software environment and experiment manifests.

These helpers record *what produced* a set of results (software versions,
run identity, resolved configuration) as distinct from the results
themselves (see :mod:`forest_acoustics.io.results`). Per the project-wide
reproducibility requirement, every experiment batch must be traceable back
to a simulator version, a master seed, and a fully resolved configuration.

``manifest.json`` intentionally embeds a wall-clock creation timestamp for
human/audit purposes. That timestamp is the one place non-determinism is
allowed to appear in provenance output — it must never leak into the
columnar metric tables written by :mod:`forest_acoustics.io.results`, which
must be byte-for-byte reproducible given identical inputs.
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path

import forest_acoustics

#: Third-party packages whose versions are recorded in the software
#: environment snapshot. Kept as an explicit, documented list rather than
#: introspecting the full environment, so the snapshot stays stable and
#: readable.
_TRACKED_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "pyarrow",
    "pydantic",
    "pyyaml",
    "click",
)


def simulator_version() -> str:
    """Return the installed ``forest_acoustics`` package version."""
    return forest_acoustics.__version__


def collect_software_environment() -> dict[str, str]:
    """Collect a snapshot of the software environment for provenance.

    Includes the Python version, platform description, and the installed
    version of each package in :data:`_TRACKED_PACKAGES`. A package that is
    not installed is skipped rather than raising, so this function never
    fails merely because an optional dependency is absent.
    """
    env: dict[str, str] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "forest_acoustics": simulator_version(),
    }
    for package_name in _TRACKED_PACKAGES:
        try:
            env[package_name] = importlib_metadata.version(package_name)
        except importlib_metadata.PackageNotFoundError:
            continue
    return env


def write_software_environment(output_dir: str | Path) -> Path:
    """Write ``software_environment.txt`` under ``output_dir``.

    One ``key: value`` line per entry, sorted by key for deterministic
    output. Returns the path to the written file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    env = collect_software_environment()
    path = output_dir / "software_environment.txt"
    lines = [f"{key}: {env[key]}" for key in sorted(env)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_manifest(
    output_dir: str | Path,
    *,
    run_id: str,
    config_dict: dict,
    master_seed: int,
    simulator_version: str,
    status: str = "completed",
    extra: dict | None = None,
) -> Path:
    """Write ``manifest.json`` under ``output_dir``.

    Records ``run_id``, ``master_seed``, ``simulator_version``, ``status``,
    a UTC creation timestamp, and the fully resolved ``config_dict``. Any
    ``extra`` keys are merged in on top (and must not collide with the
    fields above). Returns the path to the written file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "run_id": run_id,
        "master_seed": master_seed,
        "simulator_version": simulator_version,
        "status": status,
        "created_utc": datetime.now(UTC).isoformat(),
        "config": config_dict,
    }
    if extra:
        manifest.update(extra)
    path = output_dir / "manifest.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, sort_keys=True, indent=2)
        f.write("\n")
    return path

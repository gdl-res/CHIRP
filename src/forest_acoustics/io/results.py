"""Result-table I/O: output tree layout, provenance columns, parquet writers.

Every scenario/metric/failure row must carry the common provenance columns
in :data:`PROVENANCE_COLUMNS` (scenario, replication, seed, platform,
policy, budget type, simulator version, status) so that results can always
be traced back to the run that produced them, per
CLAUDE.md "Output and provenance".

Writers in this module are deterministic: given identical input rows, the
resulting parquet files contain identical column order, row order, and
dtypes. No wall-clock timestamps or environment information are embedded
here — that provenance lives in :mod:`forest_acoustics.io.metadata`.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

#: Common provenance columns required at the start of every scenario,
#: replication-metric, and failure row.
PROVENANCE_COLUMNS: list[str] = [
    "scenario_id",
    "replication_id",
    "seed",
    "platform",
    "policy",
    "budget_type",
    "simulator_version",
    "status",
]

_OUTPUT_SUBDIRS: tuple[str, ...] = ("logs", "checkpoints", "figures")


def create_output_tree(output_dir: str | Path) -> Path:
    """Create ``output_dir`` and its ``logs/``, ``checkpoints/``, ``figures/``
    subdirectories. Idempotent: safe to call repeatedly. Returns the root
    output directory as a :class:`Path`.
    """
    output_dir = Path(output_dir)
    for subdir in _OUTPUT_SUBDIRS:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)
    return output_dir


def _ordered_columns(rows: list[dict], required: list[str]) -> list[str]:
    """Compute deterministic column order: ``required`` first (in order),
    then any remaining keys found across ``rows``, sorted alphabetically.
    """
    extra_keys: set[str] = set()
    for row in rows:
        extra_keys.update(row.keys())
    extra_keys.difference_update(required)
    return list(required) + sorted(extra_keys)


def _rows_to_frame(
    rows: list[dict], required: list[str], sort_by: list[str] | None = None
) -> pd.DataFrame:
    """Build a DataFrame from ``rows`` with deterministic column order and,
    if ``sort_by`` is given, deterministic row order.
    """
    columns = _ordered_columns(rows, required)
    frame = pd.DataFrame(rows, columns=columns)
    if sort_by is not None and not frame.empty:
        sort_cols = [c for c in sort_by if c in frame.columns]
        if sort_cols:
            frame = frame.sort_values(by=sort_cols, kind="stable").reset_index(drop=True)
    return frame


def _write_parquet(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


def write_replication_metrics(rows: list[dict], output_dir: str | Path) -> Path:
    """Write ``replication_metrics.parquet`` under ``output_dir``.

    Column order is :data:`PROVENANCE_COLUMNS` followed by any additional
    metric keys in sorted order. Rows are sorted by
    ``(scenario_id, replication_id)`` for deterministic ordering.
    """
    output_dir = Path(output_dir)
    frame = _rows_to_frame(rows, PROVENANCE_COLUMNS, sort_by=["scenario_id", "replication_id"])
    return _write_parquet(frame, output_dir / "replication_metrics.parquet")


def write_scenario_table(rows: list[dict], output_dir: str | Path) -> Path:
    """Write ``scenario_table.parquet`` under ``output_dir``, using the same
    provenance-first column-ordering discipline as
    :func:`write_replication_metrics`.
    """
    output_dir = Path(output_dir)
    frame = _rows_to_frame(rows, PROVENANCE_COLUMNS, sort_by=["scenario_id"])
    return _write_parquet(frame, output_dir / "scenario_table.parquet")


def write_aggregated_metrics(rows: list[dict], output_dir: str | Path) -> Path:
    """Write ``aggregated_metrics.parquet`` under ``output_dir``, using the
    same provenance-first column-ordering discipline as
    :func:`write_replication_metrics`.
    """
    output_dir = Path(output_dir)
    frame = _rows_to_frame(rows, PROVENANCE_COLUMNS, sort_by=["scenario_id"])
    return _write_parquet(frame, output_dir / "aggregated_metrics.parquet")


#: Required columns for `observations.parquet` (see `write_observations`).
#: Not part of `PROVENANCE_COLUMNS`: this table is occasion-level ecological
#: observation data, not a scenario/replication-metric/failure row, so it
#: does not carry the platform-comparison provenance fields (those live in
#: `replication_metrics.parquet`, joinable via the run's `manifest.json`).
_OBSERVATION_COLUMNS: list[str] = [
    "species_id",
    "site_id",
    "occasion_index",
    "occasion_time_s",
    "detected",
    "z_true",
    "habitat_covariate",
]


def write_observations(rows: list[dict], output_dir: str | Path) -> Path:
    """Write ``observations.parquet`` under ``output_dir``.

    One row per ``(species, site, occasion)`` triple (aggregated, not
    one-row-per-call; see
    :func:`forest_acoustics.simulation.survey.build_observation_rows`).
    Column order is :data:`_OBSERVATION_COLUMNS` followed by any additional
    keys (e.g. a caller-added ``replication_id``) in sorted order. Rows are
    sorted by ``(species_id, site_id, occasion_index)`` for deterministic
    ordering.
    """
    output_dir = Path(output_dir)
    frame = _rows_to_frame(
        rows, _OBSERVATION_COLUMNS, sort_by=["species_id", "site_id", "occasion_index"]
    )
    return _write_parquet(frame, output_dir / "observations.parquet")


def write_failures(rows: list[dict], output_dir: str | Path) -> Path:
    """Write ``failures.parquet`` under ``output_dir``.

    Failed runs must never be silently dropped: if ``rows`` is empty, a
    valid, empty parquet table is still written with at least
    :data:`PROVENANCE_COLUMNS` plus an ``error`` column, so downstream
    aggregation code can rely on the schema being present.
    """
    output_dir = Path(output_dir)
    required = [*PROVENANCE_COLUMNS, "error"]
    frame = _rows_to_frame(rows, required, sort_by=["scenario_id", "replication_id"])
    return _write_parquet(frame, output_dir / "failures.parquet")


def read_parquet(path: str | Path) -> pd.DataFrame:
    """Read a parquet file into a :class:`pandas.DataFrame`."""
    return pd.read_parquet(Path(path))


def get_logger(name: str) -> logging.Logger:
    """Return a logger configured with a single stable :class:`StreamHandler`.

    Safe to call repeatedly with the same ``name``: a handler is attached
    only the first time, so no duplicate log lines are produced on
    subsequent calls.
    """
    logger = logging.getLogger(name)
    if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger

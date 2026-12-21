"""Experiment aggregation: per-cell metrics -> experiment-level tables.

Reads the fixed on-disk contract produced by the experiment runner (see
:mod:`forest_acoustics.experiments.matrix` and
:mod:`forest_acoustics.io.results`):

.. code-block:: text

    <output_dir>/
        scenario_table.parquet
        cells/<scenario_id>/replication_metrics.parquet

and produces three additional tables:

``replication_metrics.parquet``
    All per-cell replication rows combined into one long table, with the
    matrix's ``factor_<name>`` columns joined in from ``scenario_table``.
``aggregated_metrics.parquet``
    One row per (scenario, platform, factor levels), with the mean and
    standard error of every numeric metric column across replications.
``platform_comparison.parquet``
    The platform-selection / phase-diagram input: for every combination of
    non-platform factor levels, the primary metric for each platform present
    and the winning platform.

Different platforms emit different operational metric columns (a UAV cell
has no UGV traversal columns, etc.); this module treats the union of all
columns seen across cells as the schema, filling missing values with NaN
(an outer join across heterogeneous per-platform schemas) rather than
requiring a single fixed metric set.
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from forest_acoustics.io.results import read_parquet

__all__ = [
    "ECOLOGICAL_METRICS",
    "aggregate_experiment",
    "aggregate_metrics",
    "collect_replication_metrics",
    "platform_comparison",
    "prune_cells",
]


def prune_cells(output_dir: str | Path) -> int:
    """Delete every per-cell ``cells/<id>/`` subdirectory under `output_dir`.

    Intended to run AFTER aggregation has produced the combined experiment-level
    tables: it reclaims disk space from a large batch while keeping the
    experiment-level ``*.parquet``/``manifest.json`` outputs intact. Returns the
    number of cell directories removed; safe (returns 0) if no ``cells/``
    directory exists.
    """
    cells_dir = Path(output_dir) / "cells"
    if not cells_dir.is_dir():
        return 0
    removed = 0
    for child in sorted(cells_dir.iterdir()):
        if child.is_dir():
            shutil.rmtree(child)
            removed += 1
    return removed


#: Ecological metric columns shared by every platform (see CLAUDE.md
#: "Ecological metrics"); these are the columns compared and ranked across
#: platforms, as opposed to platform-specific operational columns (which
#: vary between static/UAV/UGV cells and are aggregated too, but are not
#: used for cross-platform ranking).
ECOLOGICAL_METRICS: list[str] = [
    "occupancy_rmse",
    "richness_recall",
    "rare_species_detection_probability",
    "false_absence_rate",
    "vertical_guild_bias",
    "canopy_ground_detection_ratio",
    "habitat_effect_bias",
    "habitat_effect_sign_recovery",
    "n_detections",
]

# Ordered (not a set) so the leading provenance-column order in the combined
# `replication_metrics.parquet` is deterministic across processes; a frozenset's
# iteration order depends on PYTHONHASHSEED. Order matches
# `forest_acoustics.io.results.PROVENANCE_COLUMNS`.
_NON_METRIC_COLUMNS: tuple[str, ...] = (
    "scenario_id",
    "replication_id",
    "seed",
    "platform",
    "policy",
    "budget_type",
    "simulator_version",
    "status",
)


def _factor_columns(columns: Iterable[object]) -> list[str]:
    return sorted(c for c in columns if isinstance(c, str) and c.startswith("factor_"))


#: Scenario-table columns that are not factors but must still be joined onto the
#: replication metrics. ``comparison_group_id`` identifies the set of cells that
#: differ only in platform and therefore share one latent truth; without it on
#: each row the paired cross-platform analysis has no key to pair *on*.
_JOINED_SCENARIO_COLUMNS: tuple[str, ...] = ("comparison_group_id",)


def collect_replication_metrics(output_dir: str | Path) -> pd.DataFrame:
    """Combine every ``cells/*/replication_metrics.parquet`` into one table.

    Reads ``<output_dir>/scenario_table.parquet`` for the ``factor_<name>``
    columns of each scenario, and every
    ``<output_dir>/cells/<scenario_id>/replication_metrics.parquet``. Columns
    are unioned across cells (heterogeneous per-platform operational
    columns become NaN where absent, rather than raising or silently
    dropping data). Rows are sorted by ``(scenario_id, replication_id)`` for
    determinism.

    The combined table is also written to
    ``<output_dir>/replication_metrics.parquet``.
    """
    output_dir = Path(output_dir)
    scenario_table = read_parquet(output_dir / "scenario_table.parquet")
    factor_cols = _factor_columns(scenario_table.columns) + [
        c for c in _JOINED_SCENARIO_COLUMNS if c in scenario_table.columns
    ]
    factor_lookup = scenario_table.set_index("scenario_id")[factor_cols] if factor_cols else None

    cells_dir = output_dir / "cells"
    cell_frames: list[pd.DataFrame] = []
    for scenario_id in sorted(scenario_table["scenario_id"].astype(str)):
        cell_path = cells_dir / scenario_id / "replication_metrics.parquet"
        if not cell_path.exists():
            continue
        frame = read_parquet(cell_path)
        # The per-cell ``replication_metrics.parquet`` carries ``run_simulation``'s
        # own internal ``scenario_id`` (a hash of that cell's resolved config),
        # which differs from the EXPERIMENT scenario id used by the runner for the
        # cell directory name and by ``scenario_table``. Relabel to the directory
        # (experiment) scenario id so the factor-column join and per-scenario
        # grouping key onto the experiment matrix rather than the internal id.
        frame["scenario_id"] = scenario_id
        cell_frames.append(frame)

    if cell_frames:
        combined = pd.concat(cell_frames, axis=0, ignore_index=True, sort=False)
    else:
        combined = pd.DataFrame(columns=list(_NON_METRIC_COLUMNS))

    if factor_lookup is not None and not combined.empty:
        combined = combined.join(factor_lookup, on="scenario_id")

    sort_cols = [c for c in ("scenario_id", "replication_id") if c in combined.columns]
    if sort_cols:
        combined = combined.sort_values(by=sort_cols, kind="stable").reset_index(drop=True)

    ordered = list(_NON_METRIC_COLUMNS) + sorted(
        c for c in combined.columns if c not in _NON_METRIC_COLUMNS
    )
    ordered = [c for c in ordered if c in combined.columns]
    combined = combined[ordered]

    combined.to_parquet(output_dir / "replication_metrics.parquet", index=False)
    return combined


def _standard_error(series: pd.Series) -> float:
    n = series.count()
    if n <= 1:
        return 0.0
    std = series.std(ddof=1)
    if std is None or (isinstance(std, float) and math.isnan(std)):
        return 0.0
    return float(std) / math.sqrt(n)


def aggregate_metrics(output_dir: str | Path) -> pd.DataFrame:
    """Aggregate replication-level metrics to one row per scenario cell.

    Groups :func:`collect_replication_metrics` output by
    ``(scenario_id, platform, *factor_<name> columns)`` and computes, for
    every numeric metric column (any column not in the provenance/grouping
    set), the across-replication mean and standard error
    (``std(ddof=1) / sqrt(n)``, ``0.0`` when ``n == 1``). Also records
    ``n_replications`` per group.

    Row order is deterministic: sorted by ``scenario_id``.

    Writes the result to ``<output_dir>/aggregated_metrics.parquet``.
    """
    output_dir = Path(output_dir)
    replication_metrics = collect_replication_metrics(output_dir)

    factor_cols = _factor_columns(replication_metrics.columns)
    group_cols = ["scenario_id", "platform", *factor_cols]
    group_cols = [c for c in group_cols if c in replication_metrics.columns]

    non_metric = set(_NON_METRIC_COLUMNS) | set(factor_cols)
    metric_cols = [
        c
        for c in replication_metrics.columns
        if c not in non_metric and pd.api.types.is_numeric_dtype(replication_metrics[c])
    ]

    grouped = replication_metrics.groupby(group_cols, dropna=False, sort=False)

    records: list[dict[str, object]] = []
    for key, group in grouped:
        key_values = key if isinstance(key, tuple) else (key,)
        row: dict[str, object] = dict(zip(group_cols, key_values, strict=True))
        row["n_replications"] = int(len(group))
        for metric in metric_cols:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_se"] = _standard_error(group[metric])
        records.append(row)

    ordered_columns = (
        group_cols
        + ["n_replications"]
        + [f"{m}{suffix}" for m in metric_cols for suffix in ("_mean", "_se")]
    )
    aggregated = pd.DataFrame(records, columns=ordered_columns)
    if not aggregated.empty:
        aggregated = aggregated.sort_values(by=["scenario_id"], kind="stable").reset_index(
            drop=True
        )

    aggregated.to_parquet(output_dir / "aggregated_metrics.parquet", index=False)
    return aggregated


def platform_comparison(
    output_dir: str | Path,
    *,
    primary_metric: str = "richness_recall",
    higher_is_better: bool = True,
) -> pd.DataFrame:
    """Rank platforms by ``primary_metric`` for every non-platform factor combo.

    Reads (or computes) :func:`aggregate_metrics`, then for each distinct
    combination of the ``factor_<name>`` columns (excluding ``platform``
    itself, which is not a factor column but its own grouping column),
    pivots the platforms' ``<primary_metric>_mean`` values into one column
    per platform and determines ``best_platform`` / ``best_value``.

    Ties are broken deterministically by choosing the alphabetically-first
    platform name among those tied for the best value. Platforms missing
    for a given factor combination appear as NaN in their column and are
    excluded from the winner search (an all-NaN row yields
    ``best_platform`` / ``best_value`` of ``None`` / ``NaN``).

    If the manifest itself defines a factor named ``platform`` (as the
    Priority-1 pilot manifest does, to select which single platform is
    enabled per cell), the resulting ``factor_platform`` column duplicates
    the ``platform`` grouping column one-for-one and is excluded from the
    "non-platform factor columns" used to group rows here -- grouping on it
    would put every platform in its own singleton group and defeat the
    cross-platform comparison entirely.

    ``higher_is_better=False`` (e.g. for an error-like metric such as
    ``occupancy_rmse``) selects the minimum value instead of the maximum.

    Writes the result to ``<output_dir>/platform_comparison.parquet``.
    """
    output_dir = Path(output_dir)
    aggregated = aggregate_metrics(output_dir)

    mean_col = f"{primary_metric}_mean"
    if mean_col not in aggregated.columns:
        raise KeyError(
            f"primary_metric {primary_metric!r} has no {mean_col!r} column in the "
            f"aggregated metrics table; available metric-mean columns: "
            f"{sorted(c for c in aggregated.columns if c.endswith('_mean'))}"
        )

    factor_cols = [c for c in _factor_columns(aggregated.columns) if c != "factor_platform"]

    if aggregated.empty or "platform" not in aggregated.columns:
        empty = pd.DataFrame(columns=[*factor_cols, "best_platform", "best_value"])
        empty.to_parquet(output_dir / "platform_comparison.parquet", index=False)
        return empty

    platforms = sorted(aggregated["platform"].dropna().unique().tolist())

    if factor_cols:
        pivot = aggregated.pivot_table(
            index=factor_cols,
            columns="platform",
            values=mean_col,
            aggfunc="mean",
        )
        pivot = pivot.reindex(columns=platforms)
        result = pivot.reset_index()
    else:
        # No non-platform factor columns: a single combination (the whole
        # experiment), one row.
        single_row = {
            p: aggregated.loc[aggregated["platform"] == p, mean_col].mean() for p in platforms
        }
        result = pd.DataFrame([single_row])

    result = result.rename(columns={p: f"{primary_metric}_mean__{p}" for p in platforms})
    value_cols = [f"{primary_metric}_mean__{p}" for p in platforms]

    best_platforms: list[object] = []
    best_values: list[object] = []
    for _, result_row in result.iterrows():
        values = {p: result_row[f"{primary_metric}_mean__{p}"] for p in platforms}
        valid = {p: v for p, v in values.items() if v is not None and not pd.isna(v)}
        if not valid:
            best_platforms.append(None)
            best_values.append(math.nan)
            continue
        target = max(valid.values()) if higher_is_better else min(valid.values())
        tied = sorted(p for p, v in valid.items() if v == target)
        best_platforms.append(tied[0])
        best_values.append(target)

    result["best_platform"] = pd.Series(best_platforms, index=result.index)
    result["best_value"] = pd.Series(best_values, index=result.index)

    ordered = [*factor_cols, *value_cols, "best_platform", "best_value"]
    result = result[ordered]
    if factor_cols:
        result = result.sort_values(by=factor_cols, kind="stable").reset_index(drop=True)

    result.to_parquet(output_dir / "platform_comparison.parquet", index=False)
    return result


def aggregate_experiment(
    output_dir: str | Path,
    *,
    primary_metric: str = "richness_recall",
    higher_is_better: bool = True,
) -> Path:
    """Run collect -> aggregate -> compare, writing all three parquet files.

    Returns ``output_dir`` (as a :class:`~pathlib.Path`) once
    ``replication_metrics.parquet``, ``aggregated_metrics.parquet``, and
    ``platform_comparison.parquet`` have all been written under it.
    """
    output_dir = Path(output_dir)
    collect_replication_metrics(output_dir)
    aggregate_metrics(output_dir)
    platform_comparison(
        output_dir, primary_metric=primary_metric, higher_is_better=higher_is_better
    )
    return output_dir

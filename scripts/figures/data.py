"""Loading, metric policy, and paired uncertainty for the manuscript figures.

Three rules are enforced here rather than left to each figure module:

**Manifest platform identity.** Grouping always uses ``factor_platform``. The
engine's ``platform`` column reports a UGV carrying a microphone array as plain
``ugv``, so grouping on it silently merges two distinct configurations.

**Metric policy.** The corrected outputs contain metrics that are valid
diagnostics but invalid as platform-selection evidence -- occupancy RMSE
variants (every platform scores worse than a constant-prevalence null), the
subset-scoped legacy ``richness_recall`` (its denominator is the sampling design,
so it can exceed 1), the ``-inf``-prone ``vertical_guild_bias``, and the
localization proxy (whose array advantage is built into its definition).
:func:`assert_headline` makes a main-text figure fail loudly if one reaches it.
Note that the ``headline_metric`` column in ``analysis/*_comparison.parquet`` is
*not* this allowlist: it marks the occupancy metrics as headline.

**Paired uncertainty.** Every platform in a comparison group observes one shared
latent truth per replication, so uncertainty is estimated by resampling
``truth_id`` *blocks*, not rows. A resample draws a set of truths and takes
every platform's value on those truths, which is what preserves the pairing that
the corrected model exists to provide.

Nothing here hard-codes a pilot number, a replication count, or a factor level
list that would need editing when the 100-replication outputs replace these.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from forest_acoustics.io import read_parquet

__all__ = [
    "DIAGNOSTIC_ONLY",
    "FigureContext",
    "FigureData",
    "HEADLINE_METRICS",
    "METRIC_LABELS",
    "PLATFORM_COL",
    "assert_headline",
    "completed",
    "discover_tiers",
    "factor_levels",
    "infeasibility_share",
    "load_comparison",
    "load_replications",
    "manifest_level_value",
    "metric_label",
    "paired_block_bootstrap",
    "platforms_in",
    "pretty_level",
]

#: The manifest platform identity. Never group on the engine `platform` column.
PLATFORM_COL = "factor_platform"

_STRATA = ("ground", "understory", "mid_canopy", "high_canopy")

#: Metrics permitted to carry a platform-selection claim.
HEADLINE_METRICS: frozenset[str] = frozenset(
    {
        "support_richness_recall",
        "rare_species_detection_probability",
        "false_absence_rate",
        "source_recall",
        *(f"{s}_richness_recall" for s in _STRATA),
        *(f"{s}_false_absence_rate" for s in _STRATA),
    }
)

#: Reported, but never as platform-selection evidence. See the module docstring.
DIAGNOSTIC_ONLY: frozenset[str] = frozenset(
    {
        "occupancy_map_rmse",
        "support_occupancy_rmse",
        "occupancy_rmse",
        "richness_recall",
        "vertical_guild_bias",
        "canopy_ground_detection_ratio",
        "localization_capability_proxy_m",
        "localization_error_m",
    }
)

#: Higher is better? Used to orient "winner" and CI reasoning.
HIGHER_IS_BETTER: dict[str, bool] = {
    "support_richness_recall": True,
    "rare_species_detection_probability": True,
    "source_recall": True,
    "false_absence_rate": False,
    "occupancy_map_rmse": False,
    "support_occupancy_rmse": False,
    **{f"{s}_richness_recall": True for s in _STRATA},
    **{f"{s}_false_absence_rate": False for s in _STRATA},
}

#: Full names for axes: abbreviations are defined in the figure, not assumed.
METRIC_LABELS: dict[str, str] = {
    "support_richness_recall": "Support richness recall",
    "rare_species_detection_probability": "Rare-species detection probability",
    "false_absence_rate": "False-absence rate",
    "source_recall": "Source recall",
    "support_occupancy_rmse": "Support occupancy RMSE",
    "occupancy_map_rmse": "Occupancy map RMSE",
    "n_detections": "Detections per replication",
    **{
        f"{s}_richness_recall": f"{s.replace('_', ' ').capitalize()} richness recall"
        for s in _STRATA
    },
    **{
        f"{s}_false_absence_rate": f"{s.replace('_', ' ').capitalize()} false-absence rate"
        for s in _STRATA
    },
}

#: Display order for known factor levels. Anything unseen sorts after these,
#: alphabetically, so a new level renders instead of raising.
FACTOR_ORDER: dict[str, tuple[str, ...]] = {
    "traversability": ("high", "medium", "low"),
    "area": ("small", "medium", "large"),
    "duration": ("d1", "d7", "d30"),
    "budget": ("equal_calendar_time", "equal_total_cost", "equal_human_labor"),
    "sensor": ("equal", "payload"),
    "community": ("balanced", "cryptic"),
    "temporal": ("common", "rare"),
    "disturbance": ("none", "no_masking", "corrected"),
    "propagation": ("midpoint", "path_integrated"),
    "attrition": ("none", "mod", "high"),
    "platform": ("static", "uav", "ugv", "ugv_array"),
}

#: Human-readable level names, for axis ticks and facet titles.
LEVEL_LABELS: dict[str, str] = {
    "equal_calendar_time": "equal calendar time",
    "equal_total_cost": "equal total cost",
    "equal_human_labor": "equal human labour",
    "d1": "1 d",
    "d7": "7 d",
    "d30": "30 d",
    "path_integrated": "path-integrated",
    "midpoint": "midpoint canopy",
    "no_masking": "behavioural only",
    "none": "masking only",
    "corrected": "masking + behavioural",
    "mid_canopy": "mid-canopy",
    "high_canopy": "high canopy",
    "ugv_array": "UGV array",
    "uav": "UAV",
    "ugv": "UGV",
    "static": "static",
}


def metric_label(metric: str) -> str:
    """Axis label for ``metric`` (full name, never a bare column name)."""
    return METRIC_LABELS.get(metric, metric.replace("_", " ").capitalize())


def pretty_level(level: str) -> str:
    """Display form of a factor level."""
    return LEVEL_LABELS.get(level, str(level).replace("_", " "))


def assert_headline(metric: str) -> str:
    """Raise if ``metric`` may not carry a platform-selection claim."""
    if metric in DIAGNOSTIC_ONLY:
        raise ValueError(
            f"{metric!r} is a diagnostic and must not appear in a platform-selection "
            "figure; it may be shown only in a labelled supplementary diagnostic"
        )
    if metric not in HEADLINE_METRICS:
        raise ValueError(f"{metric!r} is not in the headline allowlist")
    return metric


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def discover_tiers(results_dir: str | Path) -> list[str]:
    """Corrected tier names present under ``results_dir``.

    Globbed rather than hard-coded so a re-run with more replications, or with
    tiers added or removed, needs no code change.
    """
    root = Path(results_dir)
    found = [
        p.parent.name.removeprefix("corrected_")
        for p in sorted(root.glob("corrected_*/replication_metrics.parquet"))
    ]
    return found


def load_replications(results_dir: str | Path, tier: str) -> pd.DataFrame | None:
    """Replication-level rows for one corrected tier, or ``None`` if absent."""
    path = Path(results_dir) / f"corrected_{tier}" / "replication_metrics.parquet"
    if not path.exists():
        return None
    return read_parquet(path)


def load_comparison(results_dir: str | Path, tier: str) -> pd.DataFrame | None:
    """Corrected-vs-legacy comparison table for one tier, or ``None``."""
    path = Path(results_dir) / "analysis" / f"{tier}_comparison.parquet"
    if not path.exists():
        return None
    return read_parquet(path)


def manifest_level_value(
    manifest_path: str | Path, factor: str, level: str, key_path: tuple[str, ...]
) -> Any:
    """Read a configured value out of an experiment manifest's factor level.

    Used so figure annotations (attrition rate, vegetation coefficient) come
    from the configuration that was actually run rather than from a number typed
    into the plotting code.
    """
    import yaml

    path = Path(manifest_path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as handle:
        manifest = yaml.safe_load(handle) or {}
    node: Any = manifest.get("levels", {}).get(factor, {}).get(level, {})
    for key in key_path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


# --------------------------------------------------------------------------
# Filtering and grouping
# --------------------------------------------------------------------------


def completed(frame: pd.DataFrame) -> pd.DataFrame:
    """Replications that produced a survey.

    Infeasible rows carry no metric values, so they are excluded from metric
    means -- but never from an infeasibility denominator, and the count of what
    was excluded is always reported alongside.
    """
    if "status" not in frame.columns:
        return frame
    return frame[frame["status"] == "completed"]


def infeasibility_share(frame: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Share of replications that could not be run, grouped by ``by``.

    The denominator is *all* replications in the group, including the infeasible
    ones: an inability to deploy is an outcome of the design, not missing data.
    """
    if "status" not in frame.columns:
        return pd.DataFrame(columns=[*by, "infeasible_share", "n_total", "n_infeasible"])
    work = frame.assign(_bad=(frame["status"] != "completed").astype(float))
    grouped = work.groupby(by, dropna=False)["_bad"].agg(["mean", "size", "sum"])
    return grouped.rename(
        columns={"mean": "infeasible_share", "size": "n_total", "sum": "n_infeasible"}
    ).reset_index()


def factor_levels(frame: pd.DataFrame, factor: str) -> list[str]:
    """Levels of ``factor`` present in ``frame``, in display order."""
    column = factor if factor.startswith("factor_") else f"factor_{factor}"
    if column not in frame.columns:
        return []
    present = [str(v) for v in pd.unique(frame[column].dropna())]
    bare = column.removeprefix("factor_")
    known = FACTOR_ORDER.get(bare, ())
    ordered = [level for level in known if level in present]
    ordered += sorted(level for level in present if level not in known)
    return ordered


def platforms_in(frame: pd.DataFrame) -> list[str]:
    """Manifest platform identities present, in canonical order."""
    return factor_levels(frame, "platform")


# --------------------------------------------------------------------------
# Paired uncertainty
# --------------------------------------------------------------------------


def paired_block_bootstrap(
    frame: pd.DataFrame,
    metric: str,
    by: list[str],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    block_column: str = "truth_id",
) -> pd.DataFrame:
    """Group means with a block-bootstrap interval over shared truths.

    Resampling ``truth_id`` blocks (rather than rows) keeps the platforms in a
    comparison group tied to the same drawn realizations, so the intervals
    reflect the paired design. Falls back to a row bootstrap only if the block
    column is absent, and records which was used.

    Returns one row per group with ``mean``, ``ci_low``, ``ci_high``, ``n`` and
    ``n_blocks``.
    """
    if metric not in frame.columns:
        return pd.DataFrame(columns=[*by, "mean", "ci_low", "ci_high", "n", "n_blocks"])

    work = frame[[*by, metric] + ([block_column] if block_column in frame.columns else [])].copy()
    work[metric] = pd.to_numeric(work[metric], errors="coerce")
    work = work[np.isfinite(work[metric])]
    if work.empty:
        return pd.DataFrame(columns=[*by, "mean", "ci_low", "ci_high", "n", "n_blocks"])

    blocked = block_column in work.columns
    gen = np.random.default_rng(seed)

    rows: list[dict[str, Any]] = []
    for key, group in work.groupby(by, dropna=False, sort=False):
        key_tuple = key if isinstance(key, tuple) else (key,)
        values = group[metric].to_numpy(dtype=float)
        record = dict(zip(by, key_tuple, strict=True))
        record["mean"] = float(values.mean())
        record["n"] = int(values.size)

        if blocked:
            blocks = group[block_column].to_numpy()
            unique_blocks, inverse = np.unique(blocks, return_inverse=True)
            record["n_blocks"] = int(unique_blocks.size)
            # Per-block means first, so every block contributes equally however
            # many rows it happens to have.
            block_means = np.zeros(unique_blocks.size, dtype=float)
            np.add.at(block_means, inverse, values)
            counts = np.bincount(inverse, minlength=unique_blocks.size).astype(float)
            block_means /= np.maximum(counts, 1.0)
            pool = block_means
        else:
            record["n_blocks"] = int(values.size)
            pool = values

        if pool.size <= 1:
            record["ci_low"] = record["ci_high"] = float(pool[0]) if pool.size else float("nan")
        else:
            draws = gen.choice(pool, size=(n_boot, pool.size), replace=True).mean(axis=1)
            record["ci_low"] = float(np.quantile(draws, alpha / 2.0))
            record["ci_high"] = float(np.quantile(draws, 1.0 - alpha / 2.0))
        rows.append(record)

    return pd.DataFrame(rows)


def paired_difference(
    frame: pd.DataFrame,
    metric: str,
    platform_a: str,
    platform_b: str,
    *,
    block_column: str = "truth_id",
) -> pd.Series:
    """Per-block ``a - b`` differences on matched truths."""
    subset = frame[frame[PLATFORM_COL].isin([platform_a, platform_b])]
    wide = subset.pivot_table(index=block_column, columns=PLATFORM_COL, values=metric)
    if platform_a not in wide.columns or platform_b not in wide.columns:
        return pd.Series(dtype=float)
    difference = wide[platform_a] - wide[platform_b]
    return difference[np.isfinite(difference)]


# --------------------------------------------------------------------------
# Figure bookkeeping
# --------------------------------------------------------------------------


@dataclass
class FigureContext:
    """Everything a figure module needs, and where to put what it produces."""

    results_dir: Path
    output_dir: Path
    formats: tuple[str, ...]
    seed: int = 0
    n_boot: int = 2000
    repo_root: Path = field(default_factory=lambda: Path.cwd())
    #: Where this programme's analysis CSVs live. Builders read their inputs
    #: from here, so a figure module is bound to a programme by its context
    #: rather than by a module-level constant. ``None`` keeps the historical
    #: behaviour of falling back to the sensitivity programme's tables.
    analysis_dir: Path | None = None

    @property
    def data_dir(self) -> Path:
        """Where this figure's plotted-values CSV is written."""
        return self.output_dir / "data"


@dataclass
class FigureData:
    """What a figure module returns: files written, plotted values, provenance."""

    stem: str
    title: str
    paths: list[Path]
    table: pd.DataFrame
    #: Prose the README needs: sources, factors held fixed, factors pooled and
    #: why, exclusions, and any runtime-verified claim the figure annotates.
    notes: list[str]

    def write_table(self, ctx: FigureContext) -> Path | None:
        if self.table is None or self.table.empty:
            return None
        ctx.data_dir.mkdir(parents=True, exist_ok=True)
        path = ctx.data_dir / f"{self.stem}.csv"
        self.table.to_csv(path, index=False)
        return path

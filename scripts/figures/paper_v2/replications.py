"""Replication-level loading for the figures that show simulation spread.

The aggregated analysis tables carry means. Figures 4, 5 and 6 also need the
*spread* behind those means -- the brief's rule is that simulation variability
must stay visible -- so they read the per-replication parquet instead.

Two constraints shape this module.

**Pairing must survive.** Uncertainty is a percentile bootstrap over matched
ecological-realisation blocks (``truth_id``): a draw takes or leaves a whole
realisation, never one platform's row out of it. ``figures.data`` already
implements exactly that, so this module wraps it rather than reimplementing it,
and *raises* if the block column is missing. The shared helper's silent
fall-back to a row bootstrap would quietly discard the pairing and report an
interval that is too narrow, which is worse than no interval at all.

**A missing arm degrades, it does not crash.** Every loader returns ``None``
when the results directory is absent, so a builder falls back to the aggregated
table, drops its raw cloud, and says so in its notes. A figure set that cannot
be rebuilt without the full results tree would be useless to a reader who has
only the analysis CSVs.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from figures.data import FigureContext, paired_block_bootstrap

__all__ = [
    "BLOCK",
    "COLUMNS_ALLOCATION",
    "COLUMNS_FEASIBILITY",
    "COLUMNS_MECHANISM",
    "add_sites_x_passes",
    "block_bootstrap",
    "feasibility_indicator",
    "load_arm",
]

#: The matched ecological realisation. Blocks are resampled whole.
BLOCK = "truth_id"

ARM_ALLOCATION = "paper_d_ugv_opportunity"
ARM_MECHANISM = "paper_g_disturbance"
ARM_STRESS = "paper_e_feasibility_stress"
ARM_CORE = "paper_b_comparison"

#: Column projections. The parquet files are small (0.3-1.2 MB), so this is for
#: legibility rather than speed: it states at the top of each figure exactly
#: which quantities that figure is entitled to read.
COLUMNS_ALLOCATION = (
    BLOCK,
    "status",
    "factor_platform",
    "factor_backdrop",
    "factor_duration",
    "factor_ugv_waypoints",
    "factor_ugv_policy",
    "factor_ugv_mast",
    "factor_community_vertical",
    "waypoints_planned",
    "waypoints_visited",
    "n_passes",
    "n_sorties",
    "distance_m",
)

COLUMNS_MECHANISM = (
    BLOCK,
    "status",
    "factor_platform",
    "factor_disturbance",
    "factor_context",
    "factor_duration",
    "n_detections",
    "source_recall",
    "support_richness_recall",
)

COLUMNS_FEASIBILITY = (
    BLOCK,
    "status",
    "infeasible_reason",
    "factor_platform",
    "factor_context",
    "factor_duration",
    "source_recall",
)


def _available(path: Path, wanted: Sequence[str]) -> list[str]:
    """Intersect ``wanted`` with the file's schema, preserving order.

    A renamed or absent column makes the figure fall back to aggregated values
    rather than aborting the batch mid-draw.
    """
    import pyarrow.parquet as pq

    present = set(pq.ParquetFile(path).schema_arrow.names)
    return [column for column in wanted if column in present]


def load_arm(
    results_dir: Path,
    arm: str,
    columns: Sequence[str],
    *,
    completed_only: bool = True,
) -> pd.DataFrame | None:
    """Replication-level rows for one experiment arm, or ``None`` if absent.

    ``completed_only`` must be False wherever infeasibility is the *outcome*
    being measured: dropping infeasible runs there would silently condition the
    denominator on success and report a deployability of 1.0 everywhere.
    """
    path = Path(results_dir) / arm / "replication_metrics.parquet"
    if not path.exists():
        return None
    frame = pd.read_parquet(path, columns=_available(path, columns))
    if completed_only and "status" in frame.columns:
        frame = frame[frame["status"] == "completed"]
    return frame if len(frame) else None


def block_bootstrap(
    frame: pd.DataFrame,
    metric: str,
    by: list[str],
    *,
    ctx: FigureContext,
) -> pd.DataFrame:
    """Group means with a matched-block percentile interval.

    ``by`` must name every factor that varies but is not drawn, or the interval
    silently pools across conditions. Whatever is deliberately pooled has to be
    recorded in the figure's notes -- an unexplained pooled interval is
    indistinguishable from a mistake.
    """
    if BLOCK not in frame.columns:
        raise ValueError(
            f"{BLOCK!r} is absent, so a resample could not preserve the paired design; "
            "refusing to fall back to a row bootstrap, which would understate the interval"
        )
    return paired_block_bootstrap(
        frame,
        metric,
        by,
        n_boot=ctx.n_boot,
        seed=ctx.seed,
        block_column=BLOCK,
    )


def add_sites_x_passes(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-replication sites x passes, the total sampling opportunity.

    Computed per replication rather than as a product of means, so the spread
    drawn behind the summary is the spread of the quantity itself.
    """
    out = frame.copy()
    out["sites_x_passes"] = out["waypoints_visited"] * out["n_passes"]
    return out


def feasibility_indicator(frame: pd.DataFrame) -> pd.DataFrame:
    """A 0/1 deployability column over the full attempted denominator.

    Software failures are excluded -- they are not a property of the platform --
    while operational infeasibility is retained as a zero, because that is the
    outcome the panel reports.
    """
    out = frame[frame["status"] != "failed"].copy() if "status" in frame else frame.copy()
    out["deployable"] = (out["status"] == "completed").astype(float)
    return out

"""Programme D: what the UGV can do when terrain is not the constraint.

Two questions, two figures. Where in the (waypoints, mast, community, policy)
space does the UGV beat the static network — and what does buying more waypoints
actually buy, given that the platform trades spatial coverage against repeat
visits rather than simply sampling more.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))


from figures.core_v3 import DATA_DIR  # noqa: E402
from figures.data import FigureContext, FigureData, assert_headline  # noqa: E402
from figures.sensitivity.common import (  # noqa: E402
    diverging_cmap,
    load_table,
    metric_label,
    panel_letter,
    pivot_grid,
    require_denominator,
)
from figures.style import panel_label, save_figure  # noqa: E402

PRIMARY_METRIC = "support_richness_recall"
DENOMINATORS = ["n_pairs", "n_a", "n_b"]

COMMUNITY_ORDER = ["ground_dominated", "balanced", "canopy_dominated"]


def build_opportunity(ctx: FigureContext) -> FigureData | None:
    """UGV minus Static across waypoints and mast height, by community."""
    import matplotlib.pyplot as plt

    table = load_table("ugv_opportunity", DATA_DIR)
    if table is None:
        return None
    assert_headline(PRIMARY_METRIC)

    subset = table[
        (table["metric"] == PRIMARY_METRIC)
        & (table["platform_a"] == "ugv")
        & (table["platform_b"] == "static")
    ].copy()
    subset = require_denominator(subset, DENOMINATORS)
    if subset.empty:
        return None

    # Route policy is averaged in this view and shown separately below: three
    # policies would triple an already-large facet grid, and the policy effect
    # turns out to be the smallest of the four levers.
    communities = [c for c in COMMUNITY_ORDER if c in set(subset["factor_community_vertical"])]
    rows = [
        (backdrop, days)
        for backdrop in sorted(subset["factor_backdrop"].unique())
        for days in sorted(subset["survey_days"].dropna().unique())
    ]
    n_rows, n_cols = len(rows), len(communities)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(1.7 * n_cols + 2.0, 1.9 * n_rows + 1.0),
        squeeze=False, layout="constrained",
    )
    limit = float(np.nanmax(np.abs(subset["mean_difference"]))) or 1.0
    cmap = diverging_cmap()
    mesh = None
    out_rows: list[dict[str, object]] = []

    for r, (backdrop, days) in enumerate(rows):
        for c, community in enumerate(communities):
            ax = axes[r][c]
            cell = subset[
                (subset["factor_backdrop"] == backdrop)
                & (subset["survey_days"] == days)
                & (subset["factor_community_vertical"] == community)
            ]
            grid = pivot_grid(
                cell, index="ugv_mast_height_m",
                columns="ugv_waypoint_multiplier", values="mean_difference",
            )
            grid = grid.reindex(index=sorted(grid.index), columns=sorted(grid.columns))
            mesh = ax.imshow(
                grid.to_numpy(dtype=float), cmap=cmap, vmin=-limit, vmax=limit,
                aspect="auto", origin="lower",
            )
            values = grid.to_numpy(dtype=float)
            if np.isfinite(values).sum() > 3 and np.nanmin(values) < 0 < np.nanmax(values):
                ax.contour(np.ma.masked_invalid(values), levels=[0.0],
                           colors="#1a1a1a", linewidths=1.2)
            ax.set_xticks(range(len(grid.columns)))
            ax.set_xticklabels([f"{k}x" for k in grid.columns], fontsize=6)
            ax.set_yticks(range(len(grid.index)))
            ax.set_yticklabels([f"{k:g}" for k in grid.index], fontsize=6)
            if r == 0:
                ax.set_title(str(community).replace("_", " "), fontsize=6)
            if c == 0:
                ax.set_ylabel(
                    f"Mast height (m)\n({backdrop.replace('_', ' ')}, {int(days)} d)",
                    fontsize=5.5,
                )
            if r == n_rows - 1:
                ax.set_xlabel("Waypoint multiplier", fontsize=6)
            panel_label(ax, panel_letter(r * n_cols + c), x=-0.2, y=1.04)
            out_rows.extend(cell.to_dict("records"))

    if mesh is not None:
        bar = fig.colorbar(mesh, ax=axes, shrink=0.75, pad=0.015)
        bar.set_label(
            f"{metric_label(PRIMARY_METRIC)}:\nUGV minus Static", fontsize=6
        )
        bar.ax.tick_params(labelsize=6)

    fig.suptitle(
        "Where the UGV beats the static network on traversable terrain", fontsize=8
    )
    paths = save_figure(fig, ctx.output_dir, "fig_ugv_opportunity", formats=ctx.formats)
    plt.close(fig)

    return FigureData(
        stem="fig_ugv_opportunity",
        title="Where the UGV beats the static network on traversable terrain",
        paths=paths,
        table=pd.DataFrame(out_rows),
        notes=[
            "Source: analysis/core_v3/data/ugv_opportunity.csv.",
            "Positive (gold) favours the UGV. The contour marks the zero of the "
            "paired difference; its absence means the preference does not change "
            "anywhere in that panel.",
            "Route policy is averaged in this view and shown separately in "
            "fig_ugv_coverage_tradeoff; the unpooled values are in the CSV.",
            "Backdrops are traversable on purpose — Analysis 4 established that "
            "extreme terrain simply stops the platform, so this asks what it can "
            "do where it can drive.",
            "Waypoint levels are multipliers: the configured count is scaled by "
            "survey area, so the realized count differs between backdrops. "
            "Realized coverage is in ugv_realized_coverage.csv.",
            f"Metric: {metric_label(PRIMARY_METRIC)}.",
        ],
    )


def build_coverage_tradeoff(ctx: FigureContext) -> FigureData | None:
    """What more waypoints actually buy: sites visited against repeat visits."""
    import matplotlib.pyplot as plt

    coverage = load_table("ugv_realized_coverage", DATA_DIR)
    outcome = load_table("ugv_opportunity", DATA_DIR)
    if coverage is None or outcome is None:
        return None

    visited = "waypoints_visited_mean"
    passes = "n_passes_mean"
    if visited not in coverage.columns or passes not in coverage.columns:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.0))

    # (a) the trade-off itself
    ax = axes[0]
    for policy, series in coverage.groupby("factor_ugv_policy"):
        ax.scatter(
            series[visited], series[passes], s=18, alpha=0.7,
            label=str(policy), edgecolor="#ffffff", linewidth=0.4,
        )
    ax.set_xlabel("Sites visited per pass", fontsize=7)
    ax.set_ylabel("Passes over the survey window", fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(fontsize=6, frameon=False, title="route policy", title_fontsize=6)
    panel_label(ax, "a", x=-0.16, y=1.05)

    # (b) does more coverage pay?
    ax = axes[1]
    merged = outcome[
        (outcome["metric"] == PRIMARY_METRIC)
        & (outcome["platform_a"] == "ugv")
        & (outcome["platform_b"] == "static")
    ]
    for community, series in merged.groupby("factor_community_vertical"):
        grouped = series.groupby("ugv_waypoint_multiplier")["mean_difference"].mean()
        ax.plot(
            [str(i) for i in grouped.index], grouped.to_numpy(), marker="o",
            markersize=4, linewidth=1.4, label=str(community).replace("_", " "),
        )
    ax.axhline(0.0, color="#1a1a1a", linewidth=0.8)
    ax.set_xlabel("Waypoint multiplier", fontsize=7)
    ax.set_ylabel(f"UGV minus Static\n{metric_label(PRIMARY_METRIC)}", fontsize=7)
    ax.legend(fontsize=6, frameon=False)
    panel_label(ax, "b", x=-0.16, y=1.05)

    # (c) mast height, the lever with an obvious vertical mechanism
    ax = axes[2]
    for community, series in merged.groupby("factor_community_vertical"):
        grouped = series.groupby("ugv_mast_height_m")["mean_difference"].mean()
        ax.plot(
            grouped.index, grouped.to_numpy(), marker="s", markersize=4,
            linewidth=1.4, label=str(community).replace("_", " "),
        )
    ax.axhline(0.0, color="#1a1a1a", linewidth=0.8)
    ax.set_xlabel("Mast height (m)", fontsize=7)
    ax.set_ylabel(f"UGV minus Static\n{metric_label(PRIMARY_METRIC)}", fontsize=7)
    panel_label(ax, "c", x=-0.16, y=1.05)

    for ax in axes:
        ax.tick_params(labelsize=6)
    fig.suptitle(
        "What more waypoints buy, and what mast height buys", fontsize=8
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    paths = save_figure(
        fig, ctx.output_dir, "fig_ugv_coverage_tradeoff", formats=ctx.formats
    )
    plt.close(fig)

    return FigureData(
        stem="fig_ugv_coverage_tradeoff",
        title="What more waypoints buy, and what mast height buys",
        paths=paths,
        table=coverage,
        notes=[
            "Sources: ugv_realized_coverage.csv and ugv_opportunity.csv.",
            "Panel (a) is the trade-off the waypoint axis actually controls: a "
            "platform that visits more sites per pass completes fewer passes in "
            "the same window, so spatial coverage is bought with temporal "
            "replication. Both axes are logarithmic.",
            "Panels (b) and (c) pool contexts to show the marginal effect of "
            "each lever; the unpooled views are fig_ugv_opportunity and the CSVs.",
            "Realized values throughout, not requested levels: the configured "
            "waypoint count is area-scaled and then bounded by endurance.",
        ],
    )


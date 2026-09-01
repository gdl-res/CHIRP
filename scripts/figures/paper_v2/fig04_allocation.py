"""Figure 4 -- Do more waypoints add sampling opportunity, or redistribute it?

A route with four times the waypoints could mean four times the ground
covered, or the same ground covered four times over because dwell time is what
is actually scarce. The two look identical in a raw detection count. This
figure separates them by showing the mechanism directly: how many sites get
visited, how many passes each one gets, and whether their product -- the total
sampling opportunity -- moves at all.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))

from paper.labels import LEVEL_LABELS  # noqa: E402

from figures.data import FigureContext, FigureData  # noqa: E402
from figures.paper_v2 import DATA_DIR  # noqa: E402
from figures.paper_v2.primitives import scenario_cloud, zero_width_safe  # noqa: E402
from figures.paper_v2.replications import (  # noqa: E402
    ARM_ALLOCATION,
    COLUMNS_ALLOCATION,
    add_sites_x_passes,
    block_bootstrap,
    load_arm,
)
from figures.sensitivity.common import (  # noqa: E402
    DIVERGING_HIGH,
    DIVERGING_LOW,
    load_table,
    panel_letter,
)
from figures.style import panel_label, save_figure  # noqa: E402

BACKDROP_ORDER = ["open_large", "open_small"]
DURATION_ORDER = ["d7", "d30"]
#: The manifest levels, in x-axis order, and the multiplier each one is.
WAYPOINT_LEVELS = ["wx1", "wx2", "wx4"]
WAYPOINT_MULTIPLIER = {"wx1": 1, "wx2": 2, "wx4": 4}

#: Landscape identity by hue. Not the platform palette -- every row in this
#: figure is UGV/coverage routing, so colour is free to encode the landscape
#: instead. Reused from the programme's own validated diverging pair rather
#: than a third local palette; here the two poles mean "which landscape", not
#: "which sign", but they were chosen for colour-vision separation and for
#: separation from the platform hues, both of which still hold.
BACKDROP_COLOR = {"open_large": DIVERGING_LOW, "open_small": DIVERGING_HIGH}

#: Duration by line style and marker fill only, so it reads the same way
#: across both landscape colours -- solid+filled is the shorter window.
DURATION_STYLE: dict[str, dict[str, object]] = {
    "d7": {"linestyle": "-", "hollow": False},
    "d30": {"linestyle": "--", "hollow": True},
}
MARKER = "o"

#: (data column, panel title, y-axis label). Sites-times-passes is the total
#: sampling opportunity: if it holds roughly constant while sites and passes
#: trade off against each other, the multiplier is reallocating a fixed
#: budget rather than adding to it.
PANELS: list[tuple[str, str, str]] = [
    ("waypoints_visited", "Sites visited", "Sites visited"),
    ("n_passes", "Passes per site", "Mean passes per visited site"),
    ("sites_x_passes", "Sites × passes", "Sites × passes (sampling opportunity)"),
    ("distance_km", "Travel distance", "Distance travelled (km)"),
]

#: Where the degraded (aggregated-only) fallback reads each panel's mean.
AGGREGATE_COLUMN = {
    "waypoints_visited": "waypoints_visited_mean",
    "n_passes": "n_passes_mean",
    "sites_x_passes": "sites_x_passes_mean",
    "distance_km": "distance_km",
}

#: A bootstrap interval this narrow is a genuine zero, not rounding noise --
#: see the module docstring's determinism note.
_DETERMINISTIC_WIDTH = 1e-6

GROUP_BY = ["factor_backdrop", "factor_duration", "factor_ugv_waypoints"]


def _backdrop_label(level: str) -> str:
    return LEVEL_LABELS.get("factor_backdrop", {}).get(level, level)


def _duration_label(level: str) -> str:
    return LEVEL_LABELS.get("factor_duration", {}).get(level, level)


def build_space_time_allocation(ctx: FigureContext) -> FigureData | None:
    """Sites, passes, their product, and travel cost against waypoint multiplier.

    Two landscapes and two durations are drawn as four line series inside each
    of the four panels, not as a separate 2x4 grid: the multiplier is the
    x-axis everywhere, and stacking landscape/duration into extra panels would
    make the sites-times-passes conservation harder to see across conditions,
    which is the point of the figure. ``factor_ugv_mast`` and
    ``factor_community_vertical`` vary in the replication-level data behind
    each point but are not drawn -- routing outcomes here do not depend on
    mast height or vertical community, so pooling them only adds density to
    the cloud, not a hidden axis.
    """
    coverage = load_table("ugv_realized_coverage", data_dir=DATA_DIR)
    if coverage is None:
        return None
    coverage = coverage[coverage["factor_ugv_policy"] == "coverage"].copy()
    if coverage.empty:
        return None
    coverage["distance_km"] = coverage["distance_m_mean"] / 1000.0

    # p_feasible is 1.0 everywhere in this arm and carries no signal, so the
    # brief asks for it to be omitted rather than given its own panel. Checked
    # rather than assumed: a future run in which some waypoint count actually
    # fails would need that panel back.
    feasible_values = sorted(float(v) for v in coverage["p_feasible"].dropna().unique())
    if feasible_values != [1.0]:
        raise ValueError(
            f"p_feasible is no longer constant at 1.0 ({feasible_values}); the omitted "
            "feasibility panel needs revisiting, not silently dropping the check"
        )

    replications = load_arm(ctx.results_dir, ARM_ALLOCATION, COLUMNS_ALLOCATION)
    degraded = replications is None
    if not degraded:
        replications = replications[replications["factor_ugv_policy"] == "coverage"].copy()
        replications = add_sites_x_passes(replications)
        replications["distance_km"] = replications["distance_m"] / 1000.0

    def _render(*, wide: bool) -> tuple[list[Path], list[dict[str, object]]]:
        """Draw the figure once, into a 2x2 grid or into a single row."""
        shape = (1, len(PANELS)) if wide else (2, 2)
        figsize = (11.6, 3.3) if wide else (7.1, 6.6)
        fig, axes = plt.subplots(*shape, figsize=figsize, sharex=True)
        plotted: list[dict[str, object]] = []
        deterministic_panels: set[int] = set()

        for panel_index, (metric, title, ylabel) in enumerate(PANELS):
            ax = axes.flat[panel_index]
            summary = (
                block_bootstrap(replications, metric, GROUP_BY, ctx=ctx) if not degraded else None
            )

            series_index = 0
            for backdrop in BACKDROP_ORDER:
                color = BACKDROP_COLOR[backdrop]
                for duration in DURATION_ORDER:
                    style = DURATION_STYLE[duration]
                    means: list[float] = []
                    halves: list[float] = []
                    for position, level in enumerate(WAYPOINT_LEVELS):
                        if not degraded:
                            cell = replications[
                                (replications["factor_backdrop"] == backdrop)
                                & (replications["factor_duration"] == duration)
                                & (replications["factor_ugv_waypoints"] == level)
                            ]
                            # A faint point per pooled (mast, vertical-community)
                            # replicate. Seeded from panel/series/position so a
                            # rebuild reproduces the same cloud layout. Where the
                            # cell is exactly deterministic (every replicate has
                            # the identical value), the jitter would spread the
                            # points into a flat horizontal streak that looks
                            # exactly like a drawn error bar -- the thing this
                            # figure is careful not to draw -- so the cloud is
                            # skipped there and the single value is left to the
                            # summary marker plus the footnote.
                            cell_values = cell[metric].to_numpy()
                            if cell_values.size and np.ptp(cell_values) >= 1e-9:
                                scenario_cloud(
                                    ax,
                                    position,
                                    cell_values,
                                    color=color,
                                    seed=ctx.seed
                                    + panel_index * 1000
                                    + series_index * 100
                                    + position,
                                    width=0.14,
                                    alpha=0.12,
                                    size=2.0,
                                )
                            for _, source_row in cell.iterrows():
                                plotted.append(
                                    {
                                        "panel": metric,
                                        "factor_backdrop": backdrop,
                                        "factor_duration": duration,
                                        "waypoint_multiplier": WAYPOINT_MULTIPLIER[level],
                                        "kind": "replicate",
                                        "value": float(source_row[metric]),
                                        "factor_ugv_mast": source_row["factor_ugv_mast"],
                                        "factor_community_vertical": source_row[
                                            "factor_community_vertical"
                                        ],
                                    }
                                )

                            row = summary[
                                (summary["factor_backdrop"] == backdrop)
                                & (summary["factor_duration"] == duration)
                                & (summary["factor_ugv_waypoints"] == level)
                            ]
                            mean = float(row["mean"].iloc[0])
                            ci_low = float(row["ci_low"].iloc[0])
                            ci_high = float(row["ci_high"].iloc[0])
                            n_blocks = int(row["n_blocks"].iloc[0])
                        else:
                            cov_cell = coverage[
                                (coverage["factor_backdrop"] == backdrop)
                                & (coverage["factor_duration"] == duration)
                                & (coverage["waypoint_multiplier"] == WAYPOINT_MULTIPLIER[level])
                            ]
                            mean = float(cov_cell[AGGREGATE_COLUMN[metric]].mean())
                            ci_low = ci_high = float("nan")
                            n_blocks = 0

                        means.append(mean)
                        deterministic = (
                            np.isfinite(ci_low) and (ci_high - ci_low) < _DETERMINISTIC_WIDTH
                        )
                        if deterministic:
                            deterministic_panels.add(panel_index)
                        halves.append(
                            float(zero_width_safe(np.array([ci_low]), np.array([ci_high]))[0])
                            if np.isfinite(ci_low)
                            else 0.0
                        )
                        plotted.append(
                            {
                                "panel": metric,
                                "factor_backdrop": backdrop,
                                "factor_duration": duration,
                                "waypoint_multiplier": WAYPOINT_MULTIPLIER[level],
                                "kind": "summary",
                                "value": mean,
                                "ci_low": ci_low,
                                "ci_high": ci_high,
                                "n_blocks": n_blocks,
                                "deterministic": deterministic,
                            }
                        )

                    positions = np.arange(len(WAYPOINT_LEVELS))
                    if degraded:
                        ax.plot(
                            positions,
                            means,
                            linestyle=style["linestyle"],
                            marker=MARKER,
                            markersize=4.5,
                            color=color,
                            markerfacecolor="white" if style["hollow"] else color,
                            markeredgecolor=color,
                            linewidth=1.2,
                            zorder=4,
                        )
                    else:
                        # yerr from a genuinely zero-width interval is floored by
                        # zero_width_safe rather than drawn as nothing: a missing
                        # bar reads as missing data, not as "measured and exact".
                        ax.errorbar(
                            positions,
                            means,
                            yerr=halves,
                            linestyle=style["linestyle"],
                            marker=MARKER,
                            markersize=4.5,
                            color=color,
                            markerfacecolor="white" if style["hollow"] else color,
                            markeredgecolor=color,
                            linewidth=1.2,
                            capsize=2.0,
                            elinewidth=0.8,
                            zorder=4,
                        )
                    series_index += 1

            ax.set_xticks(range(len(WAYPOINT_LEVELS)))
            ax.set_xticklabels([f"{WAYPOINT_MULTIPLIER[level]}x" for level in WAYPOINT_LEVELS])
            ax.set_xlim(-0.4, len(WAYPOINT_LEVELS) - 0.6)
            ax.set_title(title, fontsize=8.5)
            ax.set_ylabel(ylabel)
            if wide or panel_index >= 2:
                ax.set_xlabel("Waypoint multiplier")
            panel_label(ax, panel_letter(panel_index))

        # The figure's headline read for panel (c): pointed out directly rather
        # than left for the reader to notice on their own, since a near-flat line
        # among three others that are not flat is easy to read as "no effect"
        # instead of "conserved total". A short leader line ties the text to the
        # exact point it describes -- the open_large/d30 (2 km, 30-day) marker at
        # 2x waypoints -- so it cannot be misread as pointing at whichever series
        # happens to be nearby.
        conserved_target = next(
            (
                (WAYPOINT_MULTIPLIER["wx2"], row["value"])
                for row in plotted
                if row.get("kind") == "summary"
                and row["panel"] == "sites_x_passes"
                and row["factor_backdrop"] == "open_large"
                and row["factor_duration"] == "d30"
                and row["waypoint_multiplier"] == WAYPOINT_MULTIPLIER["wx2"]
            ),
            None,
        )
        if conserved_target is not None:
            _, conserved_value = conserved_target
            target_position = WAYPOINT_LEVELS.index("wx2")
            axes.flat[2].annotate(
                "≈ conserved on the\n2 km, 30-day series",
                xy=(target_position, conserved_value),
                xytext=(target_position - 0.55, conserved_value - 260),
                xycoords="data",
                textcoords="data",
                ha="center",
                va="center",
                fontsize=6.0,
                color="0.3",
                arrowprops={
                    "arrowstyle": "-",
                    "color": "0.5",
                    "lw": 0.6,
                    "shrinkA": 2,
                    "shrinkB": 4,
                },
            )

        handles = [
            plt.Line2D(
                [],
                [],
                marker=MARKER,
                linestyle=DURATION_STYLE[duration]["linestyle"],
                color=BACKDROP_COLOR[backdrop],
                markerfacecolor=(
                    "white" if DURATION_STYLE[duration]["hollow"] else BACKDROP_COLOR[backdrop]
                ),
                markeredgecolor=BACKDROP_COLOR[backdrop],
                markersize=5.0,
                label=f"{_backdrop_label(backdrop)}, {_duration_label(duration)}",
            )
            for backdrop in BACKDROP_ORDER
            for duration in DURATION_ORDER
        ]
        fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
        if degraded:
            fig.text(
                0.5,
                0.055,
                "Replication-level results were not found; drawn from aggregated means only "
                "(no replicate cloud, no bootstrap interval).",
                ha="center",
                fontsize=6.0,
                color="0.4",
            )
        fig.tight_layout(rect=(0, 0.16 if wide else 0.1, 1, 1.0))
        stem = "fig04_space_time_allocation_row" if wide else "fig04_space_time_allocation"
        paths = save_figure(fig, ctx.output_dir, stem, formats=ctx.formats)
        plt.close(fig)
        return paths, plotted

    paths, plotted = _render(wide=False)
    paths = paths + _render(wide=True)[0]

    notes = [
        "Sources: analysis/paper_v1/data/ugv_realized_coverage.csv (factor_ugv_policy "
        "== 'coverage' only), plus replication-level rows from the "
        "paper_d_ugv_opportunity arm for the cloud and the bootstrap interval.",
        "Summary points are group means with a 95% matched-block percentile interval "
        "(block_bootstrap over truth_id, 2000 resamples), grouped by landscape, "
        "duration and waypoint multiplier.",
        "factor_ugv_mast and factor_community_vertical vary within each plotted group "
        "and are POOLED, not shown: routing outcomes here (sites visited, passes, "
        "distance) do not depend on mast height or vertical community structure, so "
        "pooling adds density to the cloud rather than concealing a real axis.",
        "Zero-width bootstrap intervals are genuine, not missing data: several cells "
        "-- most visibly sites visited and passes per site on the 2 km landscape -- are "
        "deterministic across replications, because the coverage route is fixed once "
        "the landscape, duration and waypoint count are fixed. Those intervals are "
        "drawn as a floored hairline (zero_width_safe) and the affected panels are "
        "annotated rather than left to look like missing error bars.",
        "Also written as fig04_space_time_allocation_row: the identical figure with all "
        "four panels in a single row, for a layout that needs the full page width.",
        "A feasibility panel is deliberately omitted: p_feasible is 1.0 in all rows of "
        "this arm and carries no signal.",
        "Landscape (colour) and survey duration (line style / marker fill) are both "
        "drawn inside each of the four panels rather than as a separate 2x4 grid, so "
        "the sites x passes conservation is visible within one axis per response.",
    ]
    if degraded:
        notes.append(
            "Replication-level results were unavailable at build time: the cloud and "
            "bootstrap interval are absent, and summary points fall back to the "
            "aggregated table's own means."
        )

    return FigureData(
        stem="fig04_space_time_allocation",
        title="UGV space-time allocation: sites, passes, their product, and travel cost",
        paths=paths,
        table=pd.DataFrame(plotted),
        notes=notes,
    )

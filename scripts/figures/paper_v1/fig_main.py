"""The three main-text figures.

Figure 2 -- the core preference map, the paper's principal quantitative result.
Figure 3 -- the static microphone ladder against the UGV array.
Figure 4 -- what more UGV waypoints actually buy.

Every panel that plots a preference also reports how much of the underlying
metric sat at its ceiling. That is not decoration: a censored response
compresses paired differences toward zero, so a tolerance rule marks cells
"practically equivalent" for a reason that has nothing to do with the
platforms. A reader who cannot see the saturation cannot discount it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))

from paper.labels import LEVEL_LABELS, METRIC_LABELS, PLATFORM_LABELS  # noqa: E402

from figures.data import FigureContext, FigureData, assert_headline  # noqa: E402
from figures.paper_v1 import DATA_DIR  # noqa: E402
from figures.sensitivity.common import (  # noqa: E402
    load_table,
    panel_letter,
    preference_colors,
    preference_handles,
)
from figures.style import panel_label, platform_style, save_figure, shared_legend  # noqa: E402

PRIMARY = "support_richness_recall"
CO_PRIMARY = "source_recall"

MAIN_PAIRS = [("static", "uav"), ("static", "ugv"), ("ugv", "ugv_array")]
DURATION_ORDER = ["d1", "d7", "d30"]
ATTENUATION_ORDER = ["none", "moderate", "dense"]


def _short(level: str, factor: str) -> str:
    return LEVEL_LABELS.get(factor, {}).get(level, level)


def _pair_label(a: str, b: str) -> str:
    return f"{PLATFORM_LABELS.get(a, a)} vs {PLATFORM_LABELS.get(b, b)}"


def _saturation_by_cell(metric: str) -> pd.DataFrame | None:
    frame = load_table("metric_saturation", data_dir=DATA_DIR)
    if frame is None:
        return None
    sub = frame[frame["metric"] == metric]
    weighted = sub.assign(w=sub["share_at_one"] * sub["n"])
    grouped = weighted.groupby(["factor_context", "factor_attenuation", "factor_duration"])
    out = (grouped["w"].sum() / grouped["n"].sum()).rename("share_at_one").reset_index()
    return out


def build_preference_map(
    ctx: FigureContext, metric: str = PRIMARY, stem: str = "fig02_preference_map"
):
    """Preferred platform over context x duration, faceted by attenuation."""
    assert_headline(metric)
    table = load_table("core_comparison", data_dir=DATA_DIR)
    if table is None:
        return None
    sub = table[table["metric"] == metric]
    if sub.empty:
        return None

    contexts = [c for c in LEVEL_LABELS["factor_context"] if c in set(sub["factor_context"])]
    saturation = _saturation_by_cell(metric)

    n_rows, n_cols = len(MAIN_PAIRS), len(ATTENUATION_ORDER)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(3.0 * n_cols + 2.6, 2.1 * n_rows + 1.6), sharey=True
    )
    axes = np.atleast_2d(axes)

    plotted, index = [], 0
    for r, (a, b) in enumerate(MAIN_PAIRS):
        for c, attenuation in enumerate(ATTENUATION_ORDER):
            ax = axes[r, c]
            cell = sub[
                (sub["platform_a"] == a)
                & (sub["platform_b"] == b)
                & (sub["factor_attenuation"] == attenuation)
            ]
            grid = cell.pivot_table(
                index="factor_context",
                columns="factor_duration",
                values="preferred_platform",
                aggfunc="first",
            ).reindex(index=contexts, columns=DURATION_ORDER)

            for i, context in enumerate(contexts):
                for j, duration in enumerate(DURATION_ORDER):
                    value = grid.loc[context, duration] if context in grid.index else None
                    colour = preference_colors(pd.Series([value]))[0]
                    ax.add_patch(
                        plt.Rectangle(
                            (j, i), 1, 1, facecolor=colour, edgecolor="white", linewidth=1.2
                        )
                    )
                    if saturation is not None:
                        hit = saturation[
                            (saturation["factor_context"] == context)
                            & (saturation["factor_attenuation"] == attenuation)
                            & (saturation["factor_duration"] == duration)
                        ]
                        if len(hit) and float(hit["share_at_one"].iloc[0]) >= 0.5:
                            # A dot, not a number: the panel's job is the
                            # preference, and the marker only has to say "read
                            # this one with the ceiling in mind".
                            ax.plot(
                                j + 0.5,
                                i + 0.5,
                                marker="o",
                                markersize=2.6,
                                color="white",
                                markeredgecolor="0.25",
                                markeredgewidth=0.5,
                            )
                    plotted.append(
                        {
                            "pair": _pair_label(a, b),
                            "factor_attenuation": attenuation,
                            "factor_context": context,
                            "factor_duration": duration,
                            "preferred_platform": value,
                        }
                    )
            ax.set_xlim(0, len(DURATION_ORDER))
            ax.set_ylim(0, len(contexts))
            ax.set_xticks(np.arange(len(DURATION_ORDER)) + 0.5)
            ax.set_xticklabels([_short(d, "factor_duration") for d in DURATION_ORDER])
            ax.set_yticks(np.arange(len(contexts)) + 0.5)
            if c == 0:
                ax.set_yticklabels([_short(x, "factor_context") for x in contexts], fontsize=6)
                ax.set_ylabel(_pair_label(a, b), fontsize=7)
            ax.invert_yaxis()
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                ax.set_title(_short(attenuation, "factor_attenuation"), fontsize=8)
            panel_label(ax, panel_letter(index))
            index += 1

    values = sorted({v for v in sub["preferred_platform"].dropna().unique()})
    handles = preference_handles(values)
    handles.append(
        plt.Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=4,
            color="white",
            markeredgecolor="0.25",
            label="Metric at ceiling in >=50% of replications",
        )
    )
    shared_legend(fig, handles, ncol=4)
    fig.suptitle(f"Preferred platform — {METRIC_LABELS.get(metric, metric)}", fontsize=10, y=0.99)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    paths = save_figure(fig, ctx.output_dir, stem, formats=ctx.formats)
    plt.close(fig)

    return FigureData(
        stem=stem,
        title=f"Preferred platform across context, survey window and attenuation "
        f"({METRIC_LABELS.get(metric, metric)})",
        paths=paths,
        table=pd.DataFrame(plotted),
        notes=[
            "Source: analysis/paper_v1/data/core_comparison.csv.",
            "Three pairwise contrasts; a four-platform winner is NOT inferred from pairwise "
            "results, which need not be transitive.",
            "'Practically equivalent' is an effect-size tolerance of 0.02, not a test of "
            "statistical equivalence.",
            "A white dot marks cells where the metric sat at its ceiling in at least half of "
            "replications; there, paired differences are censored toward zero and ties are "
            "partly an artefact of the response.",
        ],
    )


def build_preference_map_source_recall(ctx: FigureContext):
    """The co-primary metric. Kept in the main text, not the supplement.

    Species richness recall saturates in 42% of replications and source recall
    in 8%, so this panel is where the Static-UGV comparison is actually
    resolved rather than compressed.
    """
    return build_preference_map(ctx, metric=CO_PRIMARY, stem="fig02b_preference_map_source_recall")


def build_microphone_ladder(ctx: FigureContext):
    """Does matching microphone inventory remove the UGV-array advantage?"""
    table = load_table("microphone_ladder", data_dir=DATA_DIR)
    if table is None:
        return None
    arrays = table[table["platform_b"].str.startswith("ugv_array", na=False)].copy()
    if arrays.empty:
        return None

    metrics = [PRIMARY, CO_PRIMARY]
    qualities = ["nominal", "matched"]
    fig, axes = plt.subplots(
        len(metrics),
        len(qualities),
        figsize=(4.2 * len(qualities), 3.0 * len(metrics)),
        sharex=True,
    )
    axes = np.atleast_2d(axes)
    plotted, index = [], 0

    for r, metric in enumerate(metrics):
        for c, quality in enumerate(qualities):
            ax = axes[r, c]
            cell = arrays[
                (arrays["metric"] == metric) & (arrays["factor_static_mic_quality"] == quality)
            ]
            ax.axhspan(-0.02, 0.02, color="0.88", zorder=0)
            ax.axhline(0.0, color="0.35", linewidth=0.8, zorder=1)
            for opponent, marker in (("ugv_array_phys", "o"), ("ugv_array_opti", "s")):
                series = cell[cell["platform_b"] == opponent]
                if series.empty:
                    continue
                grouped = series.groupby("static_microphones")["mean_difference"]
                mean, count = grouped.mean(), grouped.size()
                style = platform_style("ugv_array")
                ax.plot(
                    mean.index,
                    mean.to_numpy(),
                    marker=marker,
                    color=style.color,
                    linestyle="-" if opponent.endswith("phys") else "--",
                    label=PLATFORM_LABELS.get(opponent, opponent),
                )
                for mics, value in mean.items():
                    plotted.append(
                        {
                            "metric": metric,
                            "static_self_noise": quality,
                            "opponent": opponent,
                            "static_microphones": int(mics),
                            "mean_difference": float(value),
                            "n_cells": int(count.loc[mics]),
                        }
                    )
            ax.set_xticks([1, 2, 4])
            if r == len(metrics) - 1:
                ax.set_xlabel("Microphones per static station")
            if c == 0:
                ax.set_ylabel(f"Static − array\n{METRIC_LABELS.get(metric, metric)}", fontsize=7)
            if r == 0:
                ax.set_title(_short(quality, "factor_static_mic_quality"), fontsize=8)
            panel_label(ax, panel_letter(index))
            index += 1

    handles, labels = axes[0, 0].get_legend_handles_labels()
    shared_legend(fig, handles, ncol=2)
    fig.suptitle(
        "Does matching microphone inventory remove the UGV-array advantage?", fontsize=10, y=0.99
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    paths = save_figure(fig, ctx.output_dir, "fig03_microphone_ladder", formats=ctx.formats)
    plt.close(fig)

    return FigureData(
        stem="fig03_microphone_ladder",
        title="Static microphone count against the UGV array, at equal hardware",
        paths=paths,
        table=pd.DataFrame(plotted),
        notes=[
            "Source: analysis/paper_v1/data/microphone_ladder.csv.",
            "Positive means the static network is ahead. The grey band is the 0.02 tolerance.",
            "Microphones are unpriced in this cost model, which charges for stations and "
            "waypoints, so this is a capability comparison at equal hardware and NOT a "
            "cost-matched procurement one.",
            "Means pool scenario contexts to show the ladder's shape; the unpooled view is "
            "Table S5.",
        ],
    )


def build_space_time_allocation(ctx: FigureContext):
    """Do more waypoints add sampling, or only redistribute it?"""
    coverage = load_table("ugv_realized_coverage", data_dir=DATA_DIR)
    if coverage is None:
        return None
    cov = coverage[coverage["factor_ugv_policy"] == "coverage"].copy()
    if cov.empty:
        return None

    backdrops = ["open_large", "open_small"]
    fig, axes = plt.subplots(2, len(backdrops), figsize=(4.3 * len(backdrops), 5.6))
    plotted = []
    for c, backdrop in enumerate(backdrops):
        cell = cov[cov["factor_backdrop"] == backdrop]
        for duration, marker in (("d7", "o"), ("d30", "s")):
            series = cell[cell["factor_duration"] == duration].sort_values("waypoint_multiplier")
            if series.empty:
                continue
            grouped = series.groupby("waypoint_multiplier")
            sites = grouped["waypoints_visited_mean"].mean()
            passes = grouped["n_passes_mean"].mean()
            product = grouped["sites_x_passes_mean"].mean()

            axes[0, c].plot(
                sites.index,
                sites.to_numpy(),
                marker=marker,
                color="0.2",
                linestyle="-" if duration == "d7" else "--",
                label=f"Sites visited, {_short(duration, 'factor_duration')}",
            )
            axes[0, c].plot(
                passes.index,
                passes.to_numpy(),
                marker=marker,
                color="0.55",
                linestyle="-" if duration == "d7" else "--",
                label=f"Passes per site, {_short(duration, 'factor_duration')}",
            )
            axes[1, c].plot(
                product.index,
                product.to_numpy(),
                marker=marker,
                color="0.2",
                linestyle="-" if duration == "d7" else "--",
                label=_short(duration, "factor_duration"),
            )
            for multiplier in sites.index:
                plotted.append(
                    {
                        "factor_backdrop": backdrop,
                        "factor_duration": duration,
                        "waypoint_multiplier": int(multiplier),
                        "waypoints_visited": float(sites.loc[multiplier]),
                        "n_passes": float(passes.loc[multiplier]),
                        "sites_x_passes": float(product.loc[multiplier]),
                    }
                )
        axes[0, c].set_yscale("log")
        axes[0, c].set_title(_short(backdrop, "factor_backdrop"), fontsize=8)
        axes[1, c].set_xlabel("Waypoint multiplier")
        for row in (0, 1):
            axes[row, c].set_xticks([1, 2, 4])
            panel_label(axes[row, c], panel_letter(row * len(backdrops) + c))
    axes[0, 0].set_ylabel("Sites visited / passes per site")
    axes[1, 0].set_ylabel("Sites × passes\n(total sampling opportunity)")

    handles, _ = axes[0, 0].get_legend_handles_labels()
    shared_legend(fig, handles, ncol=2)
    fig.suptitle("Do more waypoints add sampling, or redistribute it?", fontsize=10, y=0.99)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    paths = save_figure(fig, ctx.output_dir, "fig04_space_time_allocation", formats=ctx.formats)
    plt.close(fig)

    return FigureData(
        stem="fig04_space_time_allocation",
        title="UGV space-time allocation: sites visited against repeated passes",
        paths=paths,
        table=pd.DataFrame(plotted),
        notes=[
            "Source: analysis/paper_v1/data/ugv_realized_coverage.csv, coverage routing only.",
            "Top row is log-scaled: sites and passes move in opposite directions by the same "
            "factor, which is the trade-off the figure exists to show.",
            "The bottom row is their product. A flat line means the waypoint lever moves "
            "sampling between space and time without adding any.",
            "On the small landscape the lever saturates once the available site set is "
            "exhausted, so 2x and 4x realize the same survey.",
        ],
    )

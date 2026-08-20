"""Figure 2 -- Static against UGV through survey duration, by response metric.

This is the figure that has to work. The previous round showed this comparison
as a categorical map of which platform won, which cannot show either of the two
things the revision turns on: how far apart the platforms actually are, and how
much more the richness metric compresses toward zero than source recall does.
Both are effect-size statements, so the figure plots effect sizes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))

from paper.labels import LEVEL_LABELS  # noqa: E402

from figures.data import FigureContext, FigureData, assert_headline  # noqa: E402
from figures.paper_v2 import DATA_DIR, TOLERANCE, metric_label  # noqa: E402
from figures.paper_v2.primitives import (  # noqa: E402
    ceiling_note,
    count_note,
    equivalence_band,
    jitter,
    summary_overlay,
)
from figures.sensitivity.common import DIVERGING_LOW, load_table, panel_letter  # noqa: E402
from figures.style import panel_label, save_figure  # noqa: E402

PRIMARY = "support_richness_recall"
CO_PRIMARY = "source_recall"
DURATION_ORDER = ["d1", "d7", "d30"]
ATTENUATION_ORDER = ["none", "moderate", "dense"]

#: Attenuation is encoded as marker shade, not as extra panels. The manuscript
#: result is that attenuation barely matters, so it must not compete with
#: duration and metric for the reader's attention. All three stay light enough
#: that no scenario point can be mistaken for the summary symbol.
ATTENUATION_SHADE = {"none": "#c4c4c4", "moderate": "#8f8f8f", "dense": "#5a5a5a"}

#: The across-cell median. Deliberately NOT a platform colour: it summarises a
#: contrast between two platforms and must not read as either one. This navy is
#: the diverging pole already validated in the sensitivity programme as well
#: separated from every categorical platform hue and from the greys above.
SUMMARY_COLOR = DIVERGING_LOW


def _short(level: str, factor: str) -> str:
    return LEVEL_LABELS.get(factor, {}).get(level, level)


def _ceiling_share(metric: str) -> float | None:
    """N-weighted share of completed replications at the metric's upper bound."""
    frame = load_table("metric_saturation", data_dir=DATA_DIR)
    if frame is None:
        return None
    sub = frame[frame["metric"] == metric]
    if sub.empty:
        return None
    return float((sub["share_at_one"] * sub["n"]).sum() / sub["n"].sum())


def build_static_ugv_duration(ctx: FigureContext) -> FigureData | None:
    """How does the Static-UGV comparison change with survey duration?

    Each duration carries all 27 evaluated cells (9 ecological/operational
    contexts x 3 attenuations), never collapsed to a single point: the spread
    across contexts is the result, not noise around it. The large symbol is a
    descriptive median across those cells and deliberately carries no interval
    -- the cells are heterogeneous conditions, not replicates of one quantity,
    so a pooled interval would assert something the design cannot support. The
    per-cell bootstrap intervals that *are* defensible already live in the
    source table and are shown in Table S4.
    """
    assert_headline(PRIMARY)
    assert_headline(CO_PRIMARY)
    table = load_table("core_comparison", data_dir=DATA_DIR)
    if table is None:
        return None

    pair = table[(table["platform_a"] == "static") & (table["platform_b"] == "ugv")]
    if pair.empty:
        return None

    metrics = [PRIMARY, CO_PRIMARY]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.5), sharey=True)
    plotted: list[dict[str, object]] = []

    for index, metric in enumerate(metrics):
        ax = axes[index]
        cell_metric = pair[pair["metric"] == metric]
        equivalence_band(ax, tol=TOLERANCE)

        counts: list[str] = []
        for position, duration in enumerate(DURATION_ORDER):
            cell = cell_metric[cell_metric["factor_duration"] == duration]
            if cell.empty:
                counts.append("")
                continue

            # One jittered cloud per duration, coloured by attenuation.
            # Jittering the three attenuations separately would split each
            # duration into three visible sub-columns and invent structure the
            # result does not have.
            offsets = jitter(len(cell), width=0.17, seed=ctx.seed + position * 17 + index * 101)
            ax.scatter(
                position + offsets,
                cell["mean_difference"].to_numpy(),
                s=3.0**2,
                c=[ATTENUATION_SHADE[a] for a in cell["factor_attenuation"]],
                alpha=0.75,
                linewidths=0.0,
                zorder=2,
            )

            median = summary_overlay(
                ax,
                position,
                cell["mean_difference"].to_numpy(),
                color=SUMMARY_COLOR,
                marker="o",
                size=7.5,
            )

            tally = cell["preferred_platform"].value_counts().to_dict()
            n_static = int(tally.get("static", 0))
            n_equivalent = int(tally.get("equivalent", 0))
            n_ugv = int(tally.get("ugv", 0))
            counts.append(f"{n_static} / {n_equivalent} / {n_ugv}")

            for _, row in cell.iterrows():
                plotted.append(
                    {
                        "metric": metric,
                        "factor_duration": duration,
                        "factor_context": row["factor_context"],
                        "factor_attenuation": row["factor_attenuation"],
                        "mean_difference": float(row["mean_difference"]),
                        "ci_low": float(row["ci_low"]),
                        "ci_high": float(row["ci_high"]),
                        "preferred_platform": row["preferred_platform"],
                        "n_pairs": int(row["n_pairs"]),
                    }
                )
            plotted.append(
                {
                    "metric": metric,
                    "factor_duration": duration,
                    "factor_context": "ALL (descriptive median)",
                    "factor_attenuation": "ALL",
                    "mean_difference": median,
                    "ci_low": float("nan"),
                    "ci_high": float("nan"),
                    "preferred_platform": f"{n_static}/{n_equivalent}/{n_ugv}",
                    "n_pairs": int(len(cell)),
                }
            )

        ax.set_xticks(range(len(DURATION_ORDER)))
        ax.set_xticklabels([_short(d, "factor_duration") for d in DURATION_ORDER])
        ax.set_xlim(-0.5, len(DURATION_ORDER) - 0.5)
        ax.set_title(metric_label(metric), fontsize=8.5)
        if index == 0:
            ax.set_ylabel("Paired difference, Static − UGV")
        share = _ceiling_share(metric)
        if share is not None:
            ceiling_note(ax, share)
        count_note(ax, list(range(len(DURATION_ORDER))), counts)
        panel_label(ax, panel_letter(index))

    # Direction, stated on the axis rather than left to the caption alone.
    axes[0].annotate(
        "Static better",
        xy=(0.015, 0.99),
        xycoords="axes fraction",
        ha="left",
        va="top",
        fontsize=6.5,
        color="0.35",
    )
    axes[0].annotate(
        "UGV better",
        xy=(0.015, 0.01),
        xycoords="axes fraction",
        ha="left",
        va="bottom",
        fontsize=6.5,
        color="0.35",
    )

    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=3.4,
            color=ATTENUATION_SHADE[a],
            label=f"Scenario cell, {_short(a, 'factor_attenuation')}",
        )
        for a in ATTENUATION_ORDER
    ]
    handles.append(
        plt.Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=7.0,
            color=SUMMARY_COLOR,
            markeredgecolor="white",
            markeredgewidth=0.7,
            label="Median across the 27 cells",
        )
    )
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    fig.text(
        0.5,
        0.075,
        "Counts below each window are cells preferring Static / practically equivalent"
        " / preferring UGV.",
        ha="center",
        fontsize=6.0,
        color="0.4",
    )
    fig.tight_layout(rect=(0, 0.14, 1, 1.0))
    paths = save_figure(fig, ctx.output_dir, "fig02_static_ugv_duration", formats=ctx.formats)
    plt.close(fig)

    return FigureData(
        stem="fig02_static_ugv_duration",
        title="Static against UGV across survey duration, for both headline metrics",
        paths=paths,
        table=pd.DataFrame(plotted),
        notes=[
            "Source: analysis/paper_v1/data/core_comparison.csv, Static vs UGV only.",
            "Each duration carries all 27 evaluated cells (9 ecological/operational "
            "contexts x 3 vegetation attenuations). Points are jittered horizontally; "
            "the jitter is seeded from the figure context and is reproducible.",
            "The large symbol is a DESCRIPTIVE MEDIAN across those 27 cells. It carries "
            "no interval on purpose: the cells are heterogeneous conditions rather than "
            "replicates of one quantity, so a pooled interval would be an inferential "
            "claim the design does not support. Per-cell 95% bootstrap intervals are in "
            "the plotted-values CSV and in Table S4.",
            "The shaded band is the predefined +/-0.02 effect-size tolerance. It is NOT "
            "a statistical equivalence interval.",
            "Positive favours Static, negative favours UGV. Both metrics are "
            "higher-is-better, so the direction rule is uniform here; it is not for "
            "false-absence rate, which is not shown.",
            "Attenuation is encoded as marker shade rather than as separate panels: its "
            "effect is small, and duration and metric should dominate the reading.",
        ],
    )

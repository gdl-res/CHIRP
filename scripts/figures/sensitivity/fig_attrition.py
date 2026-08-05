"""Analysis-2 figure: where static attrition hands the survey to a mobile platform.

The x axis is the daily attrition probability, the y axis the Static-minus-UGV
paired difference, and the shaded band is the practical-equivalence region. A
crossover is therefore read as *the interval within which the curve enters and
leaves the band*, not as a single point the grid cannot resolve.

Survey durations are separate curves in one panel, because the question is
explicitly how the threshold moves with duration. Resource conditions are
facets, never pooled.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))

from figures.data import FigureContext, FigureData, assert_headline  # noqa: E402
from figures.sensitivity.common import (  # noqa: E402
    context_label,
    load_table,
    metric_label,
    panel_letter,
    require_denominator,
)
from figures.style import TIE_COLOR, panel_label, save_figure, shared_legend  # noqa: E402

#: One panel row per metric, as the specification asks: support richness recall
#: and rare-species detection reported separately, never combined.
PANEL_METRICS = ("support_richness_recall", "rare_species_detection_probability")

#: Distinguished by dash pattern as well as lightness, so the three durations
#: separate in greyscale and under colour-vision deficiency.
DURATION_STYLE = {
    "d1": ("#9ecae1", (0, (1, 1)), "1 day"),
    "d7": ("#4292c6", (0, (4, 1.5)), "7 days"),
    "d30": ("#08519c", "-", "30 days"),
}


def build(ctx: FigureContext) -> FigureData | None:
    import matplotlib.pyplot as plt

    table = load_table("attrition_threshold")
    if table is None:
        return None

    subset = table[
        ((table["platform_a"] == "static") & (table["platform_b"] == "ugv"))
        | ((table["platform_a"] == "ugv") & (table["platform_b"] == "static"))
    ].copy()
    subset = subset[subset["metric"].isin(PANEL_METRICS)]
    if subset.empty:
        return None
    subset = require_denominator(subset, ["n_pairs"])
    if subset.empty:
        return None

    # Orient every curve as Static minus UGV, on the metric's own scale.
    flip = subset["platform_a"] == "ugv"
    subset["static_minus_ugv"] = subset["mean_difference"] * np.where(flip, -1.0, 1.0)
    subset["ci_low_oriented"] = np.where(
        flip, -subset["ci_high"], subset["ci_low"]
    )
    subset["ci_high_oriented"] = np.where(
        flip, -subset["ci_low"], subset["ci_high"]
    )

    contexts = sorted(subset["factor_context"].unique())
    attenuations = sorted(subset["factor_attenuation"].unique())
    columns = [(c, a) for c in contexts for a in attenuations]
    metrics = [m for m in PANEL_METRICS if m in set(subset["metric"])]

    fig, axes = plt.subplots(
        len(metrics), len(columns),
        figsize=(2.1 * len(columns) + 0.8, 2.1 * len(metrics) + 1.2),
        # Shared y within a metric row: the practical-equivalence band is a
        # fixed +/-0.02, so per-panel autoscaling would draw it filling a
        # degenerate panel and as a hairline in an active one, inviting the
        # reader to compare band widths that are all the same number.
        squeeze=False, sharex=True, sharey="row",
    )
    threshold = float(subset["equivalence_threshold"].iloc[0])
    seen_durations: set[str] = set()

    for r, metric in enumerate(metrics):
        assert_headline(metric)
        for c, (context, attenuation) in enumerate(columns):
            ax = axes[r][c]
            ax.axhspan(-threshold, threshold, color=TIE_COLOR, zorder=0, linewidth=0)
            ax.axhline(0.0, color="#1a1a1a", linewidth=0.8, zorder=1)

            cell = subset[
                (subset["metric"] == metric)
                & (subset["factor_context"] == context)
                & (subset["factor_attenuation"] == attenuation)
            ]
            for duration, series in cell.groupby("factor_duration"):
                color, dash, label = DURATION_STYLE.get(
                    str(duration), ("#6a6a6a", "-", str(duration))
                )
                seen_durations.add(str(duration))
                ordered = series.sort_values("attrition_rate_per_day")
                ax.plot(
                    ordered["attrition_rate_per_day"], ordered["static_minus_ugv"],
                    color=color, linestyle=dash, marker="o", markersize=3,
                    linewidth=1.5, label=label, zorder=3,
                )
                ax.fill_between(
                    ordered["attrition_rate_per_day"],
                    ordered["ci_low_oriented"], ordered["ci_high_oriented"],
                    color=color, alpha=0.15, linewidth=0, zorder=2,
                )
                crossings = ordered[ordered["sign_change_to_next"].astype(bool)]
                for _, crossing in crossings.iterrows():
                    ax.annotate(
                        f"{crossing['attrition_rate_per_day']:.3g}–"
                        f"{crossing['next_attrition_rate']:.3g}",
                        xy=(crossing["attrition_rate_per_day"], 0.0),
                        xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=5.5, color="#1a1a1a",
                        arrowprops=dict(arrowstyle="-", lw=0.6, color="#1a1a1a"),
                    )

            ax.tick_params(labelsize=6)
            if r == 0:
                ax.set_title(
                    f"{context_label(context)}\nattenuation: {attenuation}",
                    fontsize=6, linespacing=1.3,
                )
            if c == 0:
                ax.set_ylabel(
                    f"Static minus UGV\n{metric_label(metric)}", fontsize=6
                )
            if r == len(metrics) - 1:
                ax.set_xlabel("Daily station attrition probability", fontsize=6)
            panel_label(ax, panel_letter(r * len(columns) + c), x=-0.22, y=1.03)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [
        Line2D([0], [0], color=DURATION_STYLE[d][0], linestyle=DURATION_STYLE[d][1],
               marker="o", markersize=3.5, label=DURATION_STYLE[d][2])
        for d in ("d1", "d7", "d30")
        if d in seen_durations
    ]
    handles.append(
        Patch(facecolor=TIE_COLOR, edgecolor="none",
              label=f"Practically equivalent (±{threshold:g})")
    )
    shared_legend(fig, handles, ncol=len(handles))
    fig.suptitle(
        "Static-station attrition and the static-versus-UGV crossover",
        fontsize=8, y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.10, 1.0, 0.95))
    paths = save_figure(fig, ctx.output_dir, "fig_attrition_threshold", formats=ctx.formats)
    plt.close(fig)

    keep = [
        "factor_duration", "factor_context", "factor_attenuation",
        "attrition_rate_per_day", "metric", "static_minus_ugv",
        "ci_low_oriented", "ci_high_oriented", "n_pairs",
        "probability_a_better", "preferred_platform",
        "sign_change_to_next", "next_attrition_rate", "crossover_bracket_width",
        "equivalence_threshold",
    ]
    return FigureData(
        stem="fig_attrition_threshold",
        title="Static-station attrition and the static-versus-UGV crossover",
        paths=paths,
        table=pd.DataFrame(subset[[c for c in keep if c in subset.columns]]),
        notes=[
            "Source: analysis/platform_sensitivity_v1/data/attrition_threshold.csv.",
            "Positive values favour the static network. The shaded band is the "
            f"practical-equivalence region at ±{threshold:g} on the metric scale.",
            "Annotations bracket each sign change between adjacent attrition "
            "levels; the grid resolves an interval, not a point estimate.",
            "Contexts, attenuation levels and resource conditions are faceted. "
            "Durations share a panel because the question is how the threshold "
            "moves with survey length.",
            "Attrition reaches only the static network, so the mobile "
            "comparators are run once per duration and joined on truth_id.",
        ],
    )

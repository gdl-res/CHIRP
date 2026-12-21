"""Figure 3 -- Does matching microphone inventory remove the UGV-array advantage?

The array's edge over a single-microphone static station could be array gain, or
it could just be "more microphones". This ladder walks the static station up to
the same microphone count and asks whether the paired difference collapses into
the tolerance band. It is drawn once per static self-noise level, because a
station that also had the UGV array's quieter preamps would close some of the
gap for free, and conflating that with the microphone-count effect would credit
the array comparison with a change nothing in this ladder actually varies.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))

from paper.labels import LEVEL_LABELS, PLATFORM_LABELS  # noqa: E402

from figures.data import FigureContext, FigureData, assert_headline  # noqa: E402
from figures.paper_v2 import DATA_DIR, TOLERANCE, metric_label  # noqa: E402
from figures.paper_v2.primitives import (  # noqa: E402
    equivalence_band,
    scenario_cloud,
    summary_overlay,
)
from figures.sensitivity.common import load_table, panel_letter  # noqa: E402
from figures.style import panel_label, platform_style, save_figure  # noqa: E402

PRIMARY = "support_richness_recall"
CO_PRIMARY = "source_recall"
METRIC_ORDER = [PRIMARY, CO_PRIMARY]
QUALITY_ORDER = ["nominal", "matched"]
MIC_ORDER = [1, 2, 4]
COMPARATORS = ["ugv_array_phys", "ugv_array_opti"]

#: Both comparators are Static against the same physical platform (a UGV
#: carrying a microphone array); only the assumed array gain differs. They
#: therefore share one colour -- the platform-pair identity -- and are told
#: apart by line style and marker fill only, never by hue.
ARRAY_COLOR = platform_style("ugv_array").color
ARRAY_MARKER = platform_style("ugv_array").marker

#: Solid+filled for the physical (measured) gain model, dashed+hollow for the
#: optimistic one -- optimistic is drawn "lighter" in the sense of an open
#: symbol, without touching colour.
SERIES_STYLE: dict[str, dict[str, object]] = {
    "ugv_array_phys": {"linestyle": "-", "hollow": False},
    "ugv_array_opti": {"linestyle": "--", "hollow": True},
}


def _quality_label(quality: str) -> str:
    return LEVEL_LABELS.get("factor_static_mic_quality", {}).get(quality, quality)


def build_microphone_ladder(ctx: FigureContext) -> FigureData | None:
    """Walk the static microphone count up against the UGV array, per self-noise.

    Every cloud pools context x vegetation attenuation x survey duration, and at
    2 and 4 microphones also pools the static array's own gain assumption
    (physical vs optimistic) -- that fourth dimension only exists once the
    static station itself has more than one microphone, which is why the
    number of contrasts is 16 at the first rung and 32 at the next two rather
    than constant. Getting this wrong would let a reader assume the ladder is
    an equal-n sequence when it is not, so it is annotated on every panel.
    """
    assert_headline(PRIMARY)
    assert_headline(CO_PRIMARY)
    ladder = load_table("microphone_ladder", data_dir=DATA_DIR)
    if ladder is None:
        return None

    pair = ladder[(ladder["platform_a"] == "static") & (ladder["platform_b"].isin(COMPARATORS))]
    if pair.empty:
        return None

    # sharey="row" rather than a single shared axis: source recall spans a
    # wider range than support richness recall, and forcing one scale would
    # flatten the richness row toward the zero line for no scientific reason.
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6), sharex=True, sharey="row")
    plotted: list[dict[str, object]] = []

    panel_index = 0
    for row, metric in enumerate(METRIC_ORDER):
        for col, quality in enumerate(QUALITY_ORDER):
            ax = axes[row, col]
            cell_metric_quality = pair[
                (pair["metric"] == metric) & (pair["factor_static_mic_quality"] == quality)
            ]
            equivalence_band(ax, tol=TOLERANCE)

            for comparator_index, comparator in enumerate(COMPARATORS):
                style = SERIES_STYLE[comparator]
                medians: list[float] = []
                for position, mic_count in enumerate(MIC_ORDER):
                    cell = cell_metric_quality[
                        (cell_metric_quality["platform_b"] == comparator)
                        & (cell_metric_quality["static_microphones"] == mic_count)
                    ]
                    if cell.empty:
                        medians.append(float("nan"))
                        continue

                    seed = ctx.seed + row * 1000 + col * 100 + position * 10 + comparator_index
                    scenario_cloud(
                        ax,
                        position,
                        cell["mean_difference"].to_numpy(),
                        color=ARRAY_COLOR,
                        seed=seed,
                    )
                    median = summary_overlay(
                        ax,
                        position,
                        cell["mean_difference"].to_numpy(),
                        color=ARRAY_COLOR,
                        marker=ARRAY_MARKER,
                        size=6.5,
                    )
                    if style["hollow"]:
                        # summary_overlay always draws a filled marker with a
                        # white edge; hollow it out in place so fill, not
                        # colour, carries the phys/opti distinction.
                        drawn = ax.lines[-1]
                        drawn.set_markerfacecolor("white")
                        drawn.set_markeredgecolor(ARRAY_COLOR)
                    medians.append(median)

                    for _, source_row in cell.iterrows():
                        plotted.append(
                            {
                                "metric": metric,
                                "factor_static_mic_quality": quality,
                                "platform_b": comparator,
                                "static_microphones": mic_count,
                                "factor_context": source_row["factor_context"],
                                "factor_attenuation": source_row["factor_attenuation"],
                                "factor_duration": source_row["factor_duration"],
                                "factor_static_array": source_row["factor_static_array"],
                                "mean_difference": float(source_row["mean_difference"]),
                                "ci_low": float(source_row["ci_low"]),
                                "ci_high": float(source_row["ci_high"]),
                                "preferred_platform": source_row["preferred_platform"],
                                "n_pairs": int(source_row["n_pairs"]),
                            }
                        )
                    plotted.append(
                        {
                            "metric": metric,
                            "factor_static_mic_quality": quality,
                            "platform_b": comparator,
                            "static_microphones": mic_count,
                            "factor_context": "ALL (descriptive median)",
                            "factor_attenuation": "ALL",
                            "factor_duration": "ALL",
                            "factor_static_array": "ALL",
                            "mean_difference": median,
                            "ci_low": float("nan"),
                            "ci_high": float("nan"),
                            "preferred_platform": "",
                            "n_pairs": int(len(cell)),
                        }
                    )

                ax.plot(
                    range(len(MIC_ORDER)),
                    medians,
                    linestyle=style["linestyle"],
                    color=ARRAY_COLOR,
                    linewidth=1.1,
                    zorder=3,
                )

            ax.set_xticks(range(len(MIC_ORDER)))
            ax.set_xticklabels([str(m) for m in MIC_ORDER])
            ax.set_xlim(-0.5, len(MIC_ORDER) - 0.5)
            if row == 0:
                ax.set_title(_quality_label(quality), fontsize=8.5)
            if col == 0:
                # One label, not two: the metric identity and the fixed
                # "paired difference" text were previously drawn as separate
                # stacked rotated texts, which read as redundant. A single
                # two-line label says both without the extra element.
                ax.set_ylabel(f"{metric_label(metric)}\nPaired difference, Static − UGV array")
            else:
                ax.tick_params(labelleft=False)
            if row == len(METRIC_ORDER) - 1:
                ax.set_xlabel("Microphones per static station")
            ax.annotate(
                "n = 16 / 32 / 32",
                xy=(0.97, 0.04),
                xycoords="axes fraction",
                ha="right",
                va="bottom",
                fontsize=6.0,
                color="0.4",
            )
            panel_label(ax, panel_letter(panel_index))
            panel_index += 1

    # Direction, stated once next to the data rather than left to the caption.
    axes[0, 0].annotate(
        "Static better",
        xy=(0.03, 0.97),
        xycoords="axes fraction",
        ha="left",
        va="top",
        fontsize=6.5,
        color="0.35",
    )
    axes[0, 0].annotate(
        "UGV array better",
        xy=(0.03, 0.03),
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
            marker=ARRAY_MARKER,
            linestyle=SERIES_STYLE[comparator]["linestyle"],
            color=ARRAY_COLOR,
            markerfacecolor="white" if SERIES_STYLE[comparator]["hollow"] else ARRAY_COLOR,
            markeredgecolor=ARRAY_COLOR,
            markersize=6.0,
            label=PLATFORM_LABELS.get(comparator, comparator),
        )
        for comparator in COMPARATORS
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
    fig.text(
        0.5,
        0.055,
        "n counts context x attenuation x duration cells, doubling at 2 and 4 "
        "microphones because the static array's own gain assumption then also varies.",
        ha="center",
        fontsize=6.0,
        color="0.4",
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1.0))
    paths = save_figure(fig, ctx.output_dir, "fig03_microphone_ladder", formats=ctx.formats)
    plt.close(fig)

    return FigureData(
        stem="fig03_microphone_ladder",
        title="Static microphone ladder against the UGV array, by self-noise level",
        paths=paths,
        table=pd.DataFrame(plotted),
        notes=[
            "Source: analysis/paper_v1/data/microphone_ladder.csv, Static vs the UGV "
            "array (physical and optimistic gain models) only.",
            "This ladder is a REDUCED design relative to the core comparison: it "
            "covers 4 of the 9 evaluated ecological/operational contexts (anchor, "
            "rare_calls, cryptic_hard, cryptic_rare_hard), vegetation attenuation "
            "restricted to {0, 0.02 dB/m} (no dense arm), and survey duration "
            "restricted to {1 day, 7 days} -- there is no 30-day arm here.",
            "The number of contrasts behind each summary is NOT constant across the "
            "x-axis: n = 16 at 1 microphone (4 contexts x 2 attenuations x 2 "
            "durations) but n = 32 at 2 and 4 microphones, because those rungs also "
            "split by the static array's own gain assumption (physical vs "
            "optimistic), which has only the single 'n1' level at 1 microphone. This "
            "holds per self-noise level and per UGV-array comparator series "
            "separately, and is annotated on every panel.",
            "The large symbols are DESCRIPTIVE MEDIANS across the cells at each "
            "microphone count. They carry no interval: the cells are heterogeneous "
            "conditions, not replicates of one quantity, so a pooled interval would "
            "assert something the design does not support.",
            "The shaded band is the predefined +/-0.02 effect-size tolerance. It is "
            "NOT a statistical equivalence interval.",
            "Table S5b (microphone_crossovers.csv) reports, per context/attenuation/"
            "duration cell, the smallest microphone count at which the paired "
            "difference's 95% bootstrap interval is fully inside tolerance -- a "
            "stronger, per-cell criterion than the +/-0.02 mean-difference tolerance "
            "shown as the band here, and NOT the same claim as 'equivalent'. It is "
            "not plotted on this figure because it does not pool cleanly across the "
            "four contexts shown: some reach it at 1 microphone, several never reach "
            "it within this ladder.",
            "ugv_array_phys and ugv_array_opti share one colour because they are the "
            "same platform pair (Static vs UGV array); line style (solid/dashed) and "
            "marker fill (filled/hollow) distinguish the physical and optimistic "
            "array-gain assumptions.",
            "Positive favours Static, negative favours the UGV array. Both metrics "
            "are higher-is-better.",
        ],
    )

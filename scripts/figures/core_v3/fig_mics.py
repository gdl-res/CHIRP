"""Programme C: does the UGV array's advantage survive equal hardware?

The static network carries one microphone at 20 dB self-noise; the UGV array
carries four at 14 dB with array gain on top. These figures ask what happens
when the static network is given the same hardware, and split the answer into
*how many* microphones and *how good* each one is — because those are different
purchases with different costs, and the model conflates them today.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))

from figures.core_v3 import DATA_DIR  # noqa: E402
from figures.data import FigureContext, FigureData, assert_headline  # noqa: E402
from figures.sensitivity.common import (  # noqa: E402
    load_table,
    metric_label,
    panel_letter,
    require_denominator,
)
from figures.style import (  # noqa: E402
    TIE_COLOR,
    panel_label,
    platform_style,
    save_figure,
    shared_legend,
)

PRIMARY_METRIC = "support_richness_recall"
DENOMINATORS = ["n_pairs", "n_a", "n_b"]

#: Per-microphone quality: solid for the static network's own 20 dB microphone,
#: dashed once it is upgraded to the UGV array's 14 dB one.
QUALITY_STYLE = {"nominal": ("-", "20 dB mic (static's own)"),
                 "matched": ((0, (4, 1.5)), "14 dB mic (UGV array's)")}

#: Which comparator each gain model must be read against. Comparing static under
#: one gain rule with the UGV array under another would not be equal hardware.
GAIN_MODEL_COMPARATOR = {"phys": "ugv_array_phys", "opti": "ugv_array_opti"}


def _gain_model(level: str) -> str:
    """The gain model a static array level belongs to; `n1` belongs to both."""
    if level.endswith("_phys"):
        return "phys"
    if level.endswith("_opti"):
        return "opti"
    return "both"


def build_ladder(ctx: FigureContext) -> FigureData | None:
    """Static performance against microphone count, by per-microphone quality."""
    import matplotlib.pyplot as plt

    table = load_table("static_microphone_ladder", DATA_DIR)
    if table is None:
        return None
    assert_headline(PRIMARY_METRIC)

    subset = table[
        (table["metric"] == PRIMARY_METRIC) & (table["platform_a"] == "static")
    ].copy()
    subset = require_denominator(subset, DENOMINATORS)
    if subset.empty:
        return None
    subset["gain_model"] = subset["factor_static_array"].map(_gain_model)

    contexts = sorted(subset["factor_context"].unique())
    rows = [
        (attenuation, days)
        for attenuation in sorted(subset["factor_attenuation"].unique())
        for days in sorted(subset["survey_days"].dropna().unique())
    ]
    n_rows, n_cols = len(rows), len(contexts)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(1.55 * n_cols + 1.6, 1.9 * n_rows + 1.2),
        squeeze=False, sharey=True, sharex=True,
    )

    for r, (attenuation, days) in enumerate(rows):
        for c, context in enumerate(contexts):
            ax = axes[r][c]
            ax.axhline(0.0, color="#1a1a1a", linewidth=0.8)
            cell = subset[
                (subset["factor_attenuation"] == attenuation)
                & (subset["survey_days"] == days)
                & (subset["factor_context"] == context)
            ]
            # Only the matched comparator for each gain model, so every point is
            # an equal-hardware contrast.
            for (quality, model), series in cell.groupby(
                ["factor_static_mic_quality", "gain_model"]
            ):
                if model == "both":
                    continue
                matched = series[series["platform_b"] == GAIN_MODEL_COMPARATOR[model]]
                baseline = cell[
                    (cell["factor_static_mic_quality"] == quality)
                    & (cell["gain_model"] == "both")
                    & (cell["platform_b"] == GAIN_MODEL_COMPARATOR[model])
                ]
                ordered = pd.concat([baseline, matched]).sort_values("static_microphones")
                if ordered.empty:
                    continue
                dash, _ = QUALITY_STYLE[str(quality)]
                color = "#2a6f97" if model == "phys" else "#a35c00"
                ax.plot(
                    ordered["static_microphones"], ordered["mean_difference"],
                    color=color, linestyle=dash, marker="o", markersize=3.5,
                    linewidth=1.4,
                )
                ax.fill_between(
                    ordered["static_microphones"], ordered["ci_low"], ordered["ci_high"],
                    color=color, alpha=0.13, linewidth=0,
                )
            ax.set_xticks([1, 2, 4])
            ax.tick_params(labelsize=6)
            if r == 0:
                ax.set_title(str(context).replace("_", " "), fontsize=6)
            if c == 0:
                ax.set_ylabel(
                    f"Static minus UGV array\n{metric_label(PRIMARY_METRIC)}\n"
                    f"({attenuation}, {int(days)} d)",
                    fontsize=5.5,
                )
            if r == n_rows - 1:
                ax.set_xlabel("Microphones per static station", fontsize=6)
            panel_label(ax, panel_letter(r * n_cols + c), x=-0.2, y=1.04)

    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], color="#2a6f97", linestyle="-", marker="o", markersize=4,
               label="10·log₁₀(N) gain"),
        Line2D([0], [0], color="#a35c00", linestyle="-", marker="o", markersize=4,
               label="Repo's 9 dB-at-4 gain"),
        Line2D([0], [0], color="#6a6a6a", linestyle=QUALITY_STYLE["nominal"][0],
               label=QUALITY_STYLE["nominal"][1]),
        Line2D([0], [0], color="#6a6a6a", linestyle=QUALITY_STYLE["matched"][0],
               label=QUALITY_STYLE["matched"][1]),
    ]
    shared_legend(fig, handles, ncol=4)
    fig.suptitle(
        "Static microphone count against the UGV array, at equal hardware",
        fontsize=8, y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.09, 1.0, 0.95))
    paths = save_figure(
        fig, ctx.output_dir, "fig_static_microphone_ladder", formats=ctx.formats
    )
    plt.close(fig)

    keep = [
        "factor_context", "factor_attenuation", "survey_days", "gain_model",
        "factor_static_array", "factor_static_mic_quality", "static_microphones",
        "static_array_gain_db", "static_self_noise_db", "platform_a", "platform_b",
        "mean_difference", "ci_low", "ci_high", "n_pairs", "mean_a", "mean_b",
        "preferred_platform",
    ]
    return FigureData(
        stem="fig_static_microphone_ladder",
        title="Static microphone count against the UGV array, at equal hardware",
        paths=paths,
        table=subset[[c for c in keep if c in subset.columns]],
        notes=[
            "Source: analysis/core_v3/data/static_microphone_ladder.csv.",
            "Positive values favour the static network. Each curve compares "
            "static against the UGV array under the SAME array-gain rule; "
            "mixing rules across the two platforms would not be equal hardware.",
            "Line colour is the gain model, dash pattern the per-microphone "
            "quality, so the count axis and the quality axis stay separable.",
            "Microphones are free in this model's cost accounting, which prices "
            "stations and waypoints only. These panels answer a capability "
            "question, not a cost-matched one.",
            f"Metric: {metric_label(PRIMARY_METRIC)}.",
        ],
    )


def build_advantage_decomposition(ctx: FigureContext) -> FigureData | None:
    """How much of the UGV array's lead is count, and how much is quality?"""
    import matplotlib.pyplot as plt

    table = load_table("static_microphone_ladder", DATA_DIR)
    if table is None:
        return None

    subset = table[
        (table["metric"] == PRIMARY_METRIC)
        & (table["platform_a"] == "static")
        & (table["platform_b"] == GAIN_MODEL_COMPARATOR["phys"])
    ].copy()
    subset = subset[
        subset["factor_static_array"].isin(["n1", "n4_phys"])
    ]
    if subset.empty:
        return None

    # Four rungs: the static network as it is, plus each upgrade alone, plus
    # both. The gap between "both" and zero is what hardware cannot explain.
    rungs = {
        ("n1", "nominal"): "as deployed\n1 mic, 20 dB",
        ("n4_phys", "nominal"): "count only\n4 mics, 20 dB",
        ("n1", "matched"): "quality only\n1 mic, 14 dB",
        ("n4_phys", "matched"): "both\n4 mics, 14 dB",
    }
    grouped = (
        subset.groupby(["factor_static_array", "factor_static_mic_quality"])
        ["mean_difference"].agg(["mean", "count"])
    )

    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    labels, values, counts = [], [], []
    for key, label in rungs.items():
        if key not in grouped.index:
            continue
        labels.append(label)
        values.append(float(grouped.loc[key, "mean"]))
        counts.append(int(grouped.loc[key, "count"]))

    colors = [
        platform_style("ugv_array").color if v < 0 else platform_style("static").color
        for v in values
    ]
    ax.bar(range(len(values)), values, color=colors, edgecolor="#ffffff", linewidth=0.8)
    ax.axhspan(-0.02, 0.02, color=TIE_COLOR, zorder=0, linewidth=0)
    ax.axhline(0.0, color="#1a1a1a", linewidth=0.9)
    for i, (v, n) in enumerate(zip(values, counts, strict=True)):
        ax.text(i, v, f"{v:+.3f}\n(n={n})", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=6, color="#1a1a1a")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel(
        f"Static minus UGV array\n{metric_label(PRIMARY_METRIC)}", fontsize=7
    )
    ax.tick_params(labelsize=6)
    fig.suptitle("Decomposing the UGV array's sensing advantage", fontsize=8)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    paths = save_figure(
        fig, ctx.output_dir, "fig_hardware_advantage_decomposition", formats=ctx.formats
    )
    plt.close(fig)

    out = grouped.reset_index()
    return FigureData(
        stem="fig_hardware_advantage_decomposition",
        title="Decomposing the UGV array's sensing advantage",
        paths=paths,
        table=out,
        notes=[
            "Source: analysis/core_v3/data/static_microphone_ladder.csv, "
            "physical gain model only.",
            "Pooled across contexts, attenuations and survey windows to give one "
            "number per rung — the only figure here that pools, because the "
            "question is the size of a hardware effect rather than where it "
            "occurs. The unpooled view is fig_static_microphone_ladder.",
            "Bars below zero mean the UGV array still leads. The residual at the "
            "'both' rung is the part of its advantage that equal microphones do "
            "not explain: mast height, per-site dwell, and the payload quality "
            "gain, which static has no equivalent of.",
            "Shading marks the practical-equivalence region.",
        ],
    )


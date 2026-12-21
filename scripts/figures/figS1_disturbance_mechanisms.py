"""Figure S1 -- acoustic masking versus behavioural disturbance.

A mobile platform degrades its own measurement two ways: its self-noise masks
calls at the receiver (an observation-process effect) and its presence suppresses
calling (a latent-process effect). The Stage-B module matrix runs all three
combinations, which is what makes them separable.

The configuration level names are not self-describing and are relabelled here:

===============  ==========================================
`none`           masking only (self-noise on, amplitude 0)
`no_masking`     behavioural only (self-noise off)
`corrected`      masking + behavioural
===============  ==========================================

Note in particular that `none` is *not* "no disturbance": it is the condition the
legacy programme ran, with platform self-noise present.

Panel (b) normalises within platform by the masking-only condition, so it reads
as "what fraction of the masking-only detection count survives", and the
denominator is named on the axis rather than left implicit.
"""

from __future__ import annotations

import pandas as pd

from figures.data import (
    PLATFORM_COL,
    FigureContext,
    FigureData,
    completed,
    factor_levels,
    load_replications,
    paired_block_bootstrap,
    platforms_in,
    pretty_level,
)
from figures.style import panel_label, platform_handles, platform_style, save_figure

TIER = "b_modules"
METRIC = "n_detections"
X_FACTOR = "disturbance"
FACET_FACTOR = "area"
#: The normalisation reference; relabelled "masking only" in the figure.
REFERENCE_LEVEL = "none"


def build(ctx: FigureContext) -> FigureData | None:
    import matplotlib.pyplot as plt

    frame = load_replications(ctx.results_dir, TIER)
    if frame is None or METRIC not in frame.columns:
        return None

    levels = factor_levels(frame, X_FACTOR)
    if len(levels) < 2:
        return None
    platforms = platforms_in(frame)
    facets = factor_levels(frame, FACET_FACTOR) or [""]
    ok = completed(frame)

    group_cols = [f"factor_{FACET_FACTOR}", f"factor_{X_FACTOR}", PLATFORM_COL]
    stats = paired_block_bootstrap(ok, METRIC, group_cols, n_boot=ctx.n_boot, seed=ctx.seed)

    fig, axes = plt.subplots(
        2, len(facets), figsize=(2.4 * len(facets) + 1.0, 4.6), squeeze=False
    )
    x_pos = {level: i for i, level in enumerate(levels)}
    records: list[dict] = []
    letters = "abcdefgh"

    for ci, facet in enumerate(facets):
        subset = stats[stats[f"factor_{FACET_FACTOR}"] == facet] if facet else stats

        # ---- (a) absolute detections, log scale ---------------------------
        ax = axes[0][ci]
        for platform in platforms:
            series = subset[subset[PLATFORM_COL] == platform]
            if series.empty:
                continue
            series = series.assign(_x=series[f"factor_{X_FACTOR}"].map(x_pos)).sort_values("_x")
            style = platform_style(platform)
            ax.errorbar(
                series["_x"],
                series["mean"],
                yerr=[series["mean"] - series["ci_low"], series["ci_high"] - series["mean"]],
                color=style.color,
                marker=style.marker,
                linestyle=style.linestyle,
                markerfacecolor="white" if platform != "static" else style.color,
                elinewidth=0.8,
            )
        ax.set_yscale("log")
        ax.set_xticks(list(x_pos.values()))
        ax.set_xticklabels([pretty_level(level) for level in levels], rotation=20, ha="right")
        if ci == 0:
            ax.set_ylabel("Detections per replication\n(log scale)", fontsize=7.5)
        ax.set_title(f"{FACET_FACTOR} = {pretty_level(facet)}", fontsize=7.5)
        panel_label(ax, letters[ci], x=-0.18, y=1.04)

        # ---- (b) retention within platform -------------------------------
        ax2 = axes[1][ci]
        for platform in platforms:
            series = subset[subset[PLATFORM_COL] == platform]
            if series.empty:
                continue
            ref = series[series[f"factor_{X_FACTOR}"] == REFERENCE_LEVEL]["mean"]
            if ref.empty or float(ref.iloc[0]) == 0.0:
                continue
            denom = float(ref.iloc[0])
            series = series.assign(
                _x=series[f"factor_{X_FACTOR}"].map(x_pos),
                retention=series["mean"] / denom,
                retention_low=series["ci_low"] / denom,
                retention_high=series["ci_high"] / denom,
            ).sort_values("_x")
            style = platform_style(platform)
            ax2.errorbar(
                series["_x"],
                series["retention"],
                yerr=[
                    series["retention"] - series["retention_low"],
                    series["retention_high"] - series["retention"],
                ],
                color=style.color,
                marker=style.marker,
                linestyle=style.linestyle,
                markerfacecolor="white" if platform != "static" else style.color,
                elinewidth=0.8,
            )
            for _, row in series.iterrows():
                records.append(
                    {
                        FACET_FACTOR: facet,
                        X_FACTOR: row[f"factor_{X_FACTOR}"],
                        "condition": pretty_level(row[f"factor_{X_FACTOR}"]),
                        "platform": platform,
                        "mean_detections": row["mean"],
                        "ci_low": row["ci_low"],
                        "ci_high": row["ci_high"],
                        "retention_vs_masking_only": row["retention"],
                        "n": row["n"],
                    }
                )
        ax2.axhline(1.0, color="#999999", linewidth=0.5, linestyle=":")
        ax2.set_xticks(list(x_pos.values()))
        ax2.set_xticklabels([pretty_level(level) for level in levels], rotation=20, ha="right")
        if ci == 0:
            ax2.set_ylabel(
                "Detection retention\n(÷ masking only)",
                fontsize=7.5,
            )
        panel_label(ax2, letters[len(facets) + ci], x=-0.18, y=1.04)

    pooled = [
        f for f in ("traversability", "temporal", "sensor", "budget")
        if len(factor_levels(frame, f)) > 1
    ]
    fig.text(
        0.5,
        0.05,
        f"pooled over {', '.join(pooled)}" if pooled else "",
        ha="center",
        fontsize=6.5,
        color="#444444",
    )
    fig.legend(
        handles=platform_handles(platforms),
        loc="lower center",
        ncol=len(platforms),
        bbox_to_anchor=(0.5, -0.005),
    )
    fig.tight_layout(rect=(0.0, 0.09, 1.0, 1.0))
    paths = save_figure(fig, ctx.output_dir, "figS1_disturbance_mechanisms", formats=ctx.formats)
    plt.close(fig)

    table = pd.DataFrame(records)
    notes = [
        f"source: `corrected_{TIER}/replication_metrics.parquet` (Stage-B module matrix)",
        "condition relabelling: `none` → masking only (self-noise on, suppression "
        "amplitude 0 — the condition the legacy programme ran); `no_masking` → "
        "behavioural only; `corrected` → masking + behavioural",
        "panel (a): mean detections per replication, log axis, 95% `truth_id`-block "
        "bootstrap intervals",
        f"panel (b): the same means divided, within platform, by that platform's "
        f"`{REFERENCE_LEVEL}` (masking-only) value; the denominator is named on the axis",
        f"faceted by {FACET_FACTOR}; pooled over {', '.join(pooled) if pooled else 'nothing'} "
        "— these change detection counts but not the ordering of the three conditions",
    ]
    return FigureData(
        stem="figS1_disturbance_mechanisms",
        title="Acoustic masking versus behavioural disturbance",
        paths=paths,
        table=table,
        notes=notes,
    )

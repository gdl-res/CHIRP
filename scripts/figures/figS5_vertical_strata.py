"""Figure S5 -- vertical-stratum outcomes, in absolute terms.

Whether a platform recovers canopy guilds is reported here as the absolute
richness recall and false-absence rate *within each stratum*, not as a
canopy-to-ground ratio. A ratio of two detection counts is undefined whenever the
ground count is zero and takes an infinite fallback in a non-negligible fraction
of replications, which then decides a cell mean on its own; and a healthy-looking
ratio can rest on almost no detections at either height.

Guilds are assigned to a stratum by their mean true source height, so the
partition is a property of the shared latent truth and is identical for every
platform in a comparison group.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from figures.data import (
    PLATFORM_COL,
    FigureContext,
    FigureData,
    assert_headline,
    completed,
    load_replications,
    paired_block_bootstrap,
    platforms_in,
    pretty_level,
)
from figures.style import panel_label, platform_handles, platform_style, save_figure

TIER = "c_t1"
STRATA = ("ground", "understory", "mid_canopy", "high_canopy")
FAMILIES = (
    ("richness_recall", "Richness recall", True),
    ("false_absence_rate", "False-absence rate", False),
)


def build(ctx: FigureContext) -> FigureData | None:
    import matplotlib.pyplot as plt

    frame = load_replications(ctx.results_dir, TIER)
    if frame is None:
        return None

    available = {
        family: [s for s in STRATA if f"{s}_{family}" in frame.columns]
        for family, _, _ in FAMILIES
    }
    if not any(available.values()):
        return None

    ok = completed(frame)
    platforms = platforms_in(ok)

    fig, axes = plt.subplots(
        1, len(FAMILIES), figsize=(3.0 * len(FAMILIES) + 0.8, 2.6), squeeze=False
    )
    records: list[dict] = []

    for idx, (family, label, _higher) in enumerate(FAMILIES):
        ax = axes[0][idx]
        strata = available[family]
        if not strata:
            ax.axis("off")
            continue

        width = 0.8 / max(len(platforms), 1)
        for pi, platform in enumerate(platforms):
            means, los, his = [], [], []
            for stratum in strata:
                metric = f"{stratum}_{family}"
                assert_headline(metric)
                stats = paired_block_bootstrap(
                    ok[ok[PLATFORM_COL] == platform],
                    metric,
                    [PLATFORM_COL],
                    n_boot=ctx.n_boot,
                    seed=ctx.seed + idx,
                )
                if stats.empty:
                    means.append(np.nan)
                    los.append(np.nan)
                    his.append(np.nan)
                    continue
                row = stats.iloc[0]
                means.append(float(row["mean"]))
                los.append(float(row["mean"] - row["ci_low"]))
                his.append(float(row["ci_high"] - row["mean"]))
                records.append(
                    {
                        "family": family,
                        "stratum": stratum,
                        "platform": platform,
                        "mean": row["mean"],
                        "ci_low": row["ci_low"],
                        "ci_high": row["ci_high"],
                        "n": row["n"],
                    }
                )

            style = platform_style(platform)
            xs = np.arange(len(strata)) + pi * width - 0.4 + width / 2
            ax.bar(
                xs,
                means,
                width=width * 0.9,
                yerr=[los, his],
                color=style.color,
                edgecolor="black",
                linewidth=0.3,
                error_kw={"elinewidth": 0.7},
            )

        ax.set_xticks(np.arange(len(strata)))
        ax.set_xticklabels([pretty_level(s) for s in strata], fontsize=6.5, rotation=20, ha="right")
        ax.set_ylabel(label, fontsize=7.5)
        ax.set_xlabel("Vertical stratum (by mean true source height)", fontsize=7)
        panel_label(ax, "ab"[idx])

    fig.legend(
        handles=platform_handles(platforms, line=False),
        loc="lower center",
        ncol=len(platforms),
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.tight_layout(rect=(0.0, 0.12, 1.0, 1.0))
    paths = save_figure(fig, ctx.output_dir, "figS5_vertical_strata", formats=ctx.formats)
    plt.close(fig)

    table = pd.DataFrame(records)
    notes = [
        f"source: `corrected_{TIER}/replication_metrics.parquet`",
        "absolute per-stratum richness recall and false-absence rate; no "
        "canopy-to-ground ratio is used anywhere (the ratio is undefined when ground "
        "detections are zero and takes an infinite fallback)",
        "guild-to-stratum assignment is by mean true source height, a property of the "
        "shared truth, so it is identical across platforms within a comparison group",
        "means over completed replications with 95% `truth_id`-block bootstrap intervals",
        "pooled over the tier's remaining factors (area, traversability, budget, "
        "community, temporal regime); the stratum contrast is the subject here and "
        "Figure 2 carries the factor-resolved view",
    ]
    return FigureData(
        stem="figS5_vertical_strata",
        title="Vertical-stratum outcomes by platform",
        paths=paths,
        table=table,
        notes=notes,
    )

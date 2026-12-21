"""Analysis-5 figures: how much the conclusions depend on the equivalence threshold.

Three complementary views, because "is 0.02 defensible?" decomposes into three
separate questions:

* how the tie count and the winner counts move as the threshold moves;
* where 0.02 sits on the *observed* distribution of effect sizes, which is what
  makes it interpretable rather than arbitrary;
* whether individual contrasts keep their verdict across the whole grid, which
  is what distinguishes "conclusions are stable" from "the average is stable".
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))

from figures.data import FigureContext, FigureData  # noqa: E402
from figures.sensitivity.common import (  # noqa: E402
    load_table,
    metric_label,
    panel_letter,
)
from figures.style import (  # noqa: E402
    PLATFORM_ORDER,
    TIE_COLOR,
    panel_label,
    platform_style,
    save_figure,
    shared_legend,
)

#: The threshold the programme reports as its headline convention.
HEADLINE_THRESHOLD = 0.02


def build_threshold_sensitivity(ctx: FigureContext) -> FigureData | None:
    import matplotlib.pyplot as plt

    table = load_table("equivalence_threshold")
    if table is None:
        return None

    metrics = sorted(table["metric"].unique())
    fig, axes = plt.subplots(
        2, len(metrics),
        figsize=(2.0 * len(metrics) + 0.8, 4.6), squeeze=False, sharex=True,
    )
    win_columns = [c for c in table.columns if c.startswith("wins_")]
    seen: set[str] = set()

    for c, metric in enumerate(metrics):
        cell = (
            table[table["metric"] == metric]
            .groupby("equivalence_threshold")[["n_contrasts", "n_equivalent", *win_columns]]
            .sum()
            .sort_index()
        )
        proportion = cell["n_equivalent"] / cell["n_contrasts"]

        top = axes[0][c]
        top.plot(
            cell.index, proportion, color="#1a1a1a", marker="o",
            markersize=3.5, linewidth=1.5,
        )
        top.axvline(HEADLINE_THRESHOLD, color=TIE_COLOR, linewidth=6, zorder=0)
        top.set_ylim(0, 1.02)
        top.set_title(metric_label(metric), fontsize=6)
        if c == 0:
            top.set_ylabel("Proportion practically\nequivalent", fontsize=6)

        bottom = axes[1][c]
        bottom.axvline(HEADLINE_THRESHOLD, color=TIE_COLOR, linewidth=6, zorder=0)
        for column in win_columns:
            platform = column.removeprefix("wins_")
            if cell[column].sum() == 0:
                continue
            seen.add(platform)
            style = platform_style(platform)
            bottom.plot(
                cell.index, cell[column] / cell["n_contrasts"],
                color=style.color, marker=style.marker, linestyle=style.linestyle,
                markersize=3.5, linewidth=1.4,
            )
        bottom.set_ylim(0, 1.02)
        bottom.set_xlabel("Practical-equivalence threshold", fontsize=6)
        if c == 0:
            bottom.set_ylabel("Proportion of contrasts won", fontsize=6)

        for r in (0, 1):
            axes[r][c].tick_params(labelsize=6)
            panel_label(axes[r][c], panel_letter(r * len(metrics) + c), x=-0.24, y=1.04)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [
        Line2D([0], [0], color=platform_style(p).color, marker=platform_style(p).marker,
               linestyle=platform_style(p).linestyle, markersize=4,
               label=platform_style(p).label)
        for p in PLATFORM_ORDER if p in seen
    ]
    handles.append(
        Patch(facecolor=TIE_COLOR, edgecolor="none",
              label=f"Reported threshold ({HEADLINE_THRESHOLD:g})")
    )
    shared_legend(fig, handles, ncol=len(handles))
    fig.suptitle(
        "Tie frequency and winner counts across the equivalence threshold",
        fontsize=8, y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.10, 1.0, 0.95))
    paths = save_figure(
        fig, ctx.output_dir, "fig_equivalence_threshold_sensitivity", formats=ctx.formats
    )
    plt.close(fig)

    return FigureData(
        stem="fig_equivalence_threshold_sensitivity",
        title="Tie frequency and winner counts across the equivalence threshold",
        paths=paths,
        table=table,
        notes=[
            "Source: analysis/platform_sensitivity_v1/data/equivalence_threshold.csv.",
            "Threshold 0 is winner-takes-all except for exact ties.",
            "Summed across the analysis tables within each metric; the per-table "
            "breakdown is in the CSV.",
            "The threshold is a stated decision tolerance — two percentage "
            "points on a 0-1 response scale — not a biological constant.",
        ],
    )


def build_effect_sizes(ctx: FigureContext) -> FigureData | None:
    """Where the tested thresholds fall on the observed effect-size distribution."""
    import matplotlib.pyplot as plt

    table = load_table("effect_size_distribution")
    if table is None:
        return None

    thresholds = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05)
    metrics = sorted(table["metric"].unique())
    fig, axes = plt.subplots(
        1, len(metrics), figsize=(2.2 * len(metrics) + 0.6, 2.6), squeeze=False, sharey=True
    )

    for c, metric in enumerate(metrics):
        ax = axes[0][c]
        values = table.loc[table["metric"] == metric, "absolute_difference"].dropna()
        if values.empty:
            continue
        ax.hist(
            values, bins=40, color="#bdbdbd", edgecolor="#ffffff", linewidth=0.4
        )
        for threshold in thresholds:
            if threshold == 0:
                continue
            ax.axvline(
                threshold,
                color="#1a1a1a" if threshold == HEADLINE_THRESHOLD else "#8c8c8c",
                linewidth=1.4 if threshold == HEADLINE_THRESHOLD else 0.8,
                linestyle="-" if threshold == HEADLINE_THRESHOLD else (0, (2, 2)),
            )
        below = float((values <= HEADLINE_THRESHOLD).mean())
        ax.set_title(
            f"{metric_label(metric)}\n{below:.0%} at or below {HEADLINE_THRESHOLD:g}",
            fontsize=6, linespacing=1.3,
        )
        ax.set_xlabel("|mean paired difference|", fontsize=6)
        if c == 0:
            ax.set_ylabel("Contrasts", fontsize=6)
        ax.tick_params(labelsize=6)
        panel_label(ax, panel_letter(c), x=-0.16, y=1.06)

    fig.suptitle("Observed effect sizes, with every tested threshold marked", fontsize=8)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    paths = save_figure(
        fig, ctx.output_dir, "fig_effect_size_distribution", formats=ctx.formats
    )
    plt.close(fig)

    return FigureData(
        stem="fig_effect_size_distribution",
        title="Observed effect sizes, with every tested threshold marked",
        paths=paths,
        table=table,
        notes=[
            "Source: analysis/platform_sensitivity_v1/data/effect_size_distribution.csv.",
            "Solid rule is the reported threshold; dashed rules are the other "
            "tested values. This is what makes the threshold interpretable on "
            "the observed effect scale rather than asserted.",
        ],
    )


def build_preference_stability(ctx: FigureContext) -> FigureData | None:
    """Which contrasts keep their verdict across the whole threshold grid."""
    import matplotlib.pyplot as plt

    table = load_table("preference_stability")
    if table is None:
        return None

    threshold_columns = [c for c in table.columns if c.startswith("threshold_")]
    if not threshold_columns:
        return None

    summary = (
        table.groupby(["analysis_table", "metric"])["stable_across_grid"]
        .agg(["sum", "count"])
        .reset_index()
    )
    summary["proportion_stable"] = summary["sum"] / summary["count"]
    summary = summary.sort_values(["analysis_table", "metric"])

    fig, ax = plt.subplots(figsize=(5.0, 0.3 * len(summary) + 1.8))
    grid = summary["proportion_stable"].to_numpy().reshape(-1, 1)
    mesh = ax.imshow(grid, cmap="Greys", vmin=0.0, vmax=1.0, aspect="auto")
    for y, value in enumerate(summary["proportion_stable"]):
        ax.text(
            0, y, f"{value:.0%}  (n={int(summary['count'].iloc[y])})",
            ha="center", va="center", fontsize=6,
            color="#ffffff" if value > 0.6 else "#1a1a1a",
        )
    ax.set_xticks([])
    ax.set_yticks(range(len(summary)))
    ax.set_yticklabels(
        [
            f"{row['analysis_table'].replace('_', ' ')} — {metric_label(row['metric'])}"
            for _, row in summary.iterrows()
        ],
        fontsize=5.5,
    )
    bar = fig.colorbar(mesh, ax=ax, shrink=0.6, pad=0.02)
    bar.set_label("Proportion of contrasts whose verdict never changes", fontsize=6)
    bar.ax.tick_params(labelsize=6)
    fig.suptitle(
        "Classification stability across thresholds 0 to 0.05", fontsize=8
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    paths = save_figure(fig, ctx.output_dir, "fig_preference_stability", formats=ctx.formats)
    plt.close(fig)

    return FigureData(
        stem="fig_preference_stability",
        title="Classification stability across thresholds 0 to 0.05",
        paths=paths,
        table=summary.assign(
            thresholds_tested=", ".join(c.removeprefix("threshold_") for c in threshold_columns)
        ),
        notes=[
            "Source: analysis/platform_sensitivity_v1/data/preference_stability.csv.",
            "A contrast is stable when its verdict — a named platform or "
            "'equivalent' — is identical at every tested threshold.",
            "Magnitude encoding: one hue, light to dark, with the value written "
            "in ink beside its denominator.",
        ],
    )

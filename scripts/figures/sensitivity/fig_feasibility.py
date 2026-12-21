"""Analysis-4 figures: feasibility reported alongside ecological performance.

The specification is explicit that these must not collapse into one score, so
the two-part figure puts `P(feasible)` and `E[M | feasible]` side by side on
their own axes, and the trade-off figure puts them on two axes of one scatter
with a Pareto frontier — which is a way of comparing them without weighting them
against each other.

The feasibility-adjusted view is drawn *beside* the conditional one, never
instead of it, and is labelled everywhere as a decision convention rather than
an ecological observation.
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
    load_table,
    metric_label,
    panel_letter,
    preference_colors,
    preference_handles,
)
from figures.style import (  # noqa: E402
    PLATFORM_ORDER,
    panel_label,
    platform_style,
    save_figure,
    shared_legend,
)

PRIMARY_METRIC = "support_richness_recall"


def _ordered_platforms(values: set[str]) -> list[str]:
    return [p for p in PLATFORM_ORDER if p in values]


def build_two_part(ctx: FigureContext) -> FigureData | None:
    """Feasibility probability beside conditional ecological performance."""
    import matplotlib.pyplot as plt

    table = load_table("feasibility_two_part")
    if table is None:
        return None
    assert_headline(PRIMARY_METRIC)

    mean_column = f"{PRIMARY_METRIC}__conditional_mean"
    n_column = f"{PRIMARY_METRIC}__n"
    if mean_column not in table.columns:
        return None

    stress = table[table["source"] == "a4_stress"] if "source" in table else table
    if stress.empty:
        stress = table
    contexts = sorted(stress["factor_context"].unique())
    platforms = _ordered_platforms(set(stress["factor_platform"]))
    # Vegetation attenuation is a factor of this programme, so it is faceted.
    # Collapsing it here would silently report one level as if it were both.
    attenuations = sorted(stress["factor_attenuation"].unique())

    fig, axes = plt.subplots(
        2, len(attenuations),
        figsize=(0.62 * len(contexts) * len(attenuations) + 2.2, 4.8),
        squeeze=False, sharex="col", sharey="row",
    )
    width = 0.8 / max(1, len(platforms))

    for c, attenuation in enumerate(attenuations):
        for i, context in enumerate(contexts):
            for j, platform in enumerate(platforms):
                row = stress[
                    (stress["factor_context"] == context)
                    & (stress["factor_platform"] == platform)
                    & (stress["factor_attenuation"] == attenuation)
                ]
                if row.empty:
                    continue
                offset = (j - (len(platforms) - 1) / 2) * width
                style = platform_style(platform)
                axes[0][c].bar(
                    i + offset, float(row["p_feasible"].iloc[0]), width=width * 0.9,
                    color=style.color, edgecolor="#ffffff", linewidth=0.8,
                )
                mean = float(row[mean_column].iloc[0])
                if np.isfinite(mean):
                    axes[1][c].bar(
                        i + offset, mean, width=width * 0.9,
                        color=style.color, edgecolor="#ffffff", linewidth=0.8,
                    )
                    denominator = int(row[n_column].iloc[0]) if n_column in row else 0
                    axes[1][c].text(
                        i + offset, mean, f"{denominator}",
                        ha="center", va="bottom", fontsize=4.5, color="#6a6a6a",
                        rotation=90,
                    )

        axes[0][c].set_title(f"attenuation: {attenuation}", fontsize=6)
        axes[0][c].set_ylim(0, 1.08)
        axes[1][c].set_ylim(0, 1.18)
        axes[1][c].set_xticks(range(len(contexts)))
        # The context *name*, not its expanded description: nine expanded
        # labels collide with each other. The key is in the notes.
        axes[1][c].set_xticklabels(
            [str(x).replace("_", " ") for x in contexts],
            fontsize=5.5, rotation=35, ha="right",
        )
        for r in (0, 1):
            axes[r][c].tick_params(labelsize=6)
            panel_label(axes[r][c], panel_letter(r * len(attenuations) + c),
                        x=-0.06, y=1.16)

    axes[0][0].set_ylabel("P(feasible)\nall attempted replications", fontsize=6)
    axes[1][0].set_ylabel(
        f"E[{metric_label(PRIMARY_METRIC)} | feasible]\ncompleted replications only",
        fontsize=6,
    )

    shared_legend(
        fig,
        [
            plt.Line2D([0], [0], color=platform_style(p).color, linewidth=6,
                       label=platform_style(p).label)
            for p in platforms
        ],
        ncol=len(platforms),
    )
    fig.suptitle(
        "Mission feasibility and conditional ecological performance", fontsize=8, y=0.995
    )
    fig.tight_layout(rect=(0.0, 0.11, 1.0, 0.95))
    paths = save_figure(
        fig, ctx.output_dir, "fig_feasibility_performance_two_part", formats=ctx.formats
    )
    plt.close(fig)

    return FigureData(
        stem="fig_feasibility_performance_two_part",
        title="Mission feasibility and conditional ecological performance",
        paths=paths,
        table=stress,
        notes=[
            "Source: analysis/platform_sensitivity_v1/data/feasibility_two_part.csv.",
            "Panel (a) denominator is every attempted replication, including "
            "the infeasible ones; computational failures are excluded from the "
            "denominator and reported separately, never as platform "
            "infeasibility.",
            "Panel (b) is conditional on a completed mission and carries its own "
            "denominator per bar. The two panels are deliberately not combined.",
            "Contexts and attenuation levels are stratified; infeasibility is "
            "never pooled across scenario definitions.",
            "Small numerals above the lower bars are that bar's denominator.",
            "Context names are defined in analysis_plan.md section 3.1 and in "
            "scripts/sensitivity/design.py::CONTEXT_ATTRIBUTES.",
        ],
    )


def build_tradeoff(ctx: FigureContext) -> FigureData | None:
    """Feasibility against conditional performance, with the Pareto frontier."""
    import matplotlib.pyplot as plt

    table = load_table("feasibility_two_part")
    if table is None:
        return None
    mean_column = f"{PRIMARY_METRIC}__conditional_mean"
    if mean_column not in table.columns:
        return None

    points = table[np.isfinite(table[mean_column]) & np.isfinite(table["p_feasible"])].copy()
    if points.empty:
        return None

    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    for platform, series in points.groupby("factor_platform"):
        style = platform_style(str(platform))
        ax.scatter(
            series["p_feasible"], series[mean_column],
            color=style.color, marker=style.marker, s=26,
            edgecolor="#ffffff", linewidth=0.7, label=style.label, zorder=3,
        )

    # Pareto frontier: keep a point when nothing with at least its feasibility
    # also matches its conditional performance. Processing in decreasing
    # feasibility and keeping strict improvements yields the non-dominated set.
    ordered = points.sort_values(["p_feasible", mean_column], ascending=[False, False])
    frontier, best = [], -np.inf
    for _, row in ordered.iterrows():
        if row[mean_column] > best:
            frontier.append(row)
            best = row[mean_column]
    frontier_frame = pd.DataFrame(frontier).sort_values("p_feasible")

    # A single-point frontier is a real outcome -- one configuration dominates
    # every other -- but `step` draws nothing for one point, which would leave a
    # legend entry advertising a line that is not there. Mark it instead.
    if len(frontier_frame) > 1:
        ax.step(
            frontier_frame["p_feasible"], frontier_frame[mean_column],
            where="post", color="#1a1a1a", linewidth=1.2, linestyle=(0, (4, 2)),
            label="Pareto frontier", zorder=2,
        )
    else:
        ax.scatter(
            frontier_frame["p_feasible"], frontier_frame[mean_column],
            facecolor="none", edgecolor="#1a1a1a", linewidth=1.4, s=150,
            label="Dominates every other configuration", zorder=4,
        )

    # Label the points a reader would otherwise have to look up: anything that
    # is unreliable, and anything on the frontier.
    labelled = points[
        (points["p_feasible"] < 0.95) | points.index.isin(frontier_frame.index)
    ]
    for _, row in labelled.iterrows():
        ax.annotate(
            str(row["factor_context"]).replace("stress_", "").replace("_", " "),
            xy=(row["p_feasible"], row[mean_column]),
            xytext=(4, 4), textcoords="offset points", fontsize=5, color="#4d4d4d",
        )

    ax.set_xlabel("P(feasible)", fontsize=7)
    ax.set_ylabel(f"E[{metric_label(PRIMARY_METRIC)} | feasible]", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, frameon=False, loc="lower left")
    fig.suptitle("Reliability against conditional ecological performance", fontsize=8)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    paths = save_figure(fig, ctx.output_dir, "fig_feasibility_tradeoff", formats=ctx.formats)
    plt.close(fig)

    points["on_pareto_frontier"] = points.index.isin(frontier_frame.index)
    return FigureData(
        stem="fig_feasibility_tradeoff",
        title="Reliability against conditional ecological performance",
        paths=paths,
        table=points,
        notes=[
            "Source: analysis/platform_sensitivity_v1/data/feasibility_two_part.csv.",
            "One point per platform x scenario cell. A point off the frontier "
            "is dominated: some other configuration is at least as reliable and "
            "at least as informative.",
            "Points pool scenario contexts, which is legitimate for a trade-off "
            "view but not for a feasibility rate: per-context feasibility, "
            "stratified as the specification requires, is the two-part figure.",
            "Low-feasibility points are labelled with their context, because "
            "the whole content of this figure is which contexts put a platform "
            "there.",
            "No weighting between the two axes is applied or implied.",
        ],
    )


def build_adjusted_preference(ctx: FigureContext) -> FigureData | None:
    """Conditional preference beside feasibility-adjusted preference."""
    import matplotlib.pyplot as plt

    conditional = load_table("feasibility_two_part")
    adjusted = load_table("feasibility_adjusted")
    if adjusted is None or conditional is None:
        return None

    subset = adjusted[adjusted["metric"] == PRIMARY_METRIC].copy()
    if subset.empty:
        return None

    keys = ["source", "factor_context", "factor_attenuation"]
    keys = [k for k in keys if k in subset.columns]
    rows = []
    for key, cell in subset.groupby(keys):
        losers = set()
        for _, row in cell.iterrows():
            if row["preferred_platform"] == "equivalent":
                continue
            other = (
                row["platform_b"]
                if row["preferred_platform"] == row["platform_a"]
                else row["platform_a"]
            )
            losers.add(other)
        candidates = (set(cell["platform_a"]) | set(cell["platform_b"])) - losers
        rows.append({
            **dict(zip(keys, key if isinstance(key, tuple) else (key,), strict=True)),
            "preferred_platform_effective": (
                sorted(candidates)[0] if len(candidates) == 1 else "equivalent"
            ),
        })
    effective = pd.DataFrame(rows)

    # The conditional counterpart: best conditional mean, per the same cells.
    mean_column = f"{PRIMARY_METRIC}__conditional_mean"
    conditional_best = (
        conditional.sort_values(mean_column, ascending=False)
        .groupby([k for k in keys if k in conditional.columns])["factor_platform"]
        .first()
        .rename("preferred_platform_conditional")
        .reset_index()
    )
    merged = effective.merge(
        conditional_best, how="left",
        on=[k for k in keys if k in conditional_best.columns],
    )
    if merged.empty:
        return None

    labels = [
        ", ".join(str(row[k]) for k in keys if k in merged.columns)
        for _, row in merged.iterrows()
    ]
    fig, ax = plt.subplots(figsize=(5.4, 0.34 * len(merged) + 1.6))
    for y, (_, row) in enumerate(merged.iterrows()):
        for x, column in enumerate(
            ("preferred_platform_conditional", "preferred_platform_effective")
        ):
            ax.add_patch(
                plt.Rectangle(
                    (x - 0.45, y - 0.45), 0.9, 0.9,
                    facecolor=preference_colors(pd.Series([row.get(column, "")]))[0],
                    edgecolor="#ffffff", linewidth=1.0,
                )
            )
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.5, len(merged) - 0.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(
        ["Conditional on\nfeasibility", "Feasibility-adjusted\n(decision convention)"],
        fontsize=6,
    )
    ax.set_yticks(range(len(merged)))
    ax.set_yticklabels(labels, fontsize=5.5)

    values = sorted(
        set(merged["preferred_platform_effective"].dropna())
        | set(merged["preferred_platform_conditional"].dropna())
    )
    shared_legend(fig, preference_handles(values), ncol=5)
    fig.suptitle("Preference before and after penalizing mission failure", fontsize=8)
    fig.tight_layout(rect=(0.0, 0.12, 1.0, 0.94))
    paths = save_figure(
        fig, ctx.output_dir, "fig_feasibility_adjusted_preference", formats=ctx.formats
    )
    plt.close(fig)

    return FigureData(
        stem="fig_feasibility_adjusted_preference",
        title="Preference before and after penalizing mission failure",
        paths=paths,
        table=merged,
        notes=[
            "Sources: feasibility_two_part.csv (conditional) and "
            "feasibility_adjusted.csv (effective).",
            "The right column applies the convention that an infeasible mission "
            "yields no ecological information (0 for recall-like metrics, 1 for "
            "the false-absence rate). That is a decision convention, not an "
            "ecological observation.",
            "Both columns are shown; the adjusted view never replaces the "
            "conditional one.",
        ],
    )

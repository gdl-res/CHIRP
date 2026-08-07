"""Programme B: the core comparison across attenuation and survey window.

The corrected programme ran this comparison at one point of a two-dimensional
space — zero attenuation, one day — and the sensitivity results showed both
coordinates matter. These figures show the whole plane, so the reader can see
where the previously-reported result sits in it rather than taking it on trust.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))

from sensitivity import design  # noqa: E402

from figures.core_v3 import DATA_DIR  # noqa: E402
from figures.data import FigureContext, FigureData, assert_headline  # noqa: E402
from figures.sensitivity.common import (  # noqa: E402
    load_table,
    metric_label,
    panel_letter,
    preference_colors,
    preference_handles,
    require_denominator,
)
from figures.style import (  # noqa: E402
    PLATFORM_ORDER,
    panel_label,
    platform_style,
    save_figure,
    shared_legend,
)

PRIMARY_METRIC = "support_richness_recall"

#: Survey window styling: distinguished by dash pattern as well as lightness so
#: the three windows separate in greyscale and under colour-vision deficiency.
DURATION_STYLE = {
    1: ((0, (1, 1)), "1 day"),
    7: ((0, (4, 1.5)), "7 days"),
    30: ("-", "30 days"),
}


def _platform_means(table: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Per-platform conditional means, reshaped from the contrast table.

    A reshape rather than a recomputation: every contrast already carries both
    platforms' means and denominators, so this cannot disagree with the tables.
    """
    keep = [
        c for c in ("factor_context", "factor_attenuation", "factor_duration",
                    "veg_attenuation_db_per_m", "survey_days", "metric")
        if c in table.columns
    ]
    frames = []
    for side in ("a", "b"):
        columns = {
            f"platform_{side}": "platform",
            f"mean_{side}": "conditional_mean",
            f"n_{side}": "n",
        }
        present = {k: v for k, v in columns.items() if k in table.columns}
        selected = table.loc[table["metric"] == metric, [*keep, *present]]
        frames.append(selected.rename(columns=present))
    combined = pd.concat(frames, ignore_index=True)
    return combined.drop_duplicates(
        subset=[c for c in combined.columns if c not in ("conditional_mean", "n")]
    )


def build_comparison(ctx: FigureContext) -> FigureData | None:
    """Each platform's performance across attenuation, one panel per window."""
    import matplotlib.pyplot as plt

    table = load_table("core_comparison", DATA_DIR)
    if table is None:
        return None
    assert_headline(PRIMARY_METRIC)

    means = require_denominator(_platform_means(table, PRIMARY_METRIC), ["n"])
    if means.empty:
        return None

    contexts = [c for c in design.CTX_A9 if c in set(means["factor_context"])]
    durations = sorted(means["survey_days"].dropna().unique())
    n_rows, n_cols = len(durations), len(contexts)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(1.45 * n_cols + 1.4, 1.9 * n_rows + 1.2),
        squeeze=False, sharey=True, sharex=True,
    )
    seen: set[str] = set()

    for r, days in enumerate(durations):
        for c, context in enumerate(contexts):
            ax = axes[r][c]
            cell = means[
                (means["survey_days"] == days) & (means["factor_context"] == context)
            ]
            for platform, series in cell.groupby("platform"):
                seen.add(str(platform))
                style = platform_style(str(platform))
                ordered = series.sort_values("veg_attenuation_db_per_m")
                ax.plot(
                    ordered["veg_attenuation_db_per_m"], ordered["conditional_mean"],
                    color=style.color, marker=style.marker, linestyle=style.linestyle,
                    markersize=3.5, linewidth=1.4,
                )
            # The corrected programme's operating point, so its position in this
            # plane is visible rather than asserted.
            if days == 1:
                ax.axvline(0.0, color="#c0392b", linewidth=1.0, linestyle=(0, (2, 2)),
                           zorder=0)
            ax.tick_params(labelsize=6)
            if r == 0:
                ax.set_title(str(context).replace("_", " "), fontsize=6)
            if c == 0:
                ax.set_ylabel(
                    f"{metric_label(PRIMARY_METRIC)}\n({int(days)}-day survey)", fontsize=6
                )
            if r == n_rows - 1:
                ax.set_xlabel("Vegetation attenuation (dB m⁻¹)", fontsize=6)
            panel_label(ax, panel_letter(r * n_cols + c), x=-0.18, y=1.04)

    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], color=platform_style(p).color, marker=platform_style(p).marker,
               linestyle=platform_style(p).linestyle, markersize=4,
               label=platform_style(p).label)
        for p in PLATFORM_ORDER if p in seen
    ]
    handles.append(
        Line2D([0], [0], color="#c0392b", linestyle=(0, (2, 2)),
               label="Corrected programme's operating point")
    )
    shared_legend(fig, handles, ncol=len(handles))
    fig.suptitle(
        "Platform performance across forest attenuation and survey window",
        fontsize=8, y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.09, 1.0, 0.95))
    paths = save_figure(fig, ctx.output_dir, "fig_core_comparison", formats=ctx.formats)
    plt.close(fig)

    return FigureData(
        stem="fig_core_comparison",
        title="Platform performance across forest attenuation and survey window",
        paths=paths,
        table=means,
        notes=[
            "Source: analysis/core_v3/data/core_comparison.csv.",
            "The dashed red rule marks zero attenuation in the one-day panels — "
            "the single point of this plane at which the corrected programme's "
            "core comparison was run.",
            "0.02 dB m⁻¹ is a modelling convention, not a measurement: no "
            "attenuation coefficient in this repository carries a citation.",
            "Contexts and survey windows are faceted, never averaged.",
            f"Metric: {metric_label(PRIMARY_METRIC)}.",
        ],
    )


def build_preference_map(ctx: FigureContext) -> FigureData | None:
    """Preferred platform over the attenuation x survey-window plane."""
    import matplotlib.pyplot as plt

    table = load_table("core_comparison", DATA_DIR)
    if table is None:
        return None

    subset = table[table["metric"] == PRIMARY_METRIC]
    if subset.empty:
        return None

    keys = ["factor_context", "veg_attenuation_db_per_m", "survey_days"]
    rows = []
    for key, cell in subset.groupby(keys):
        losers = set()
        for _, row in cell.iterrows():
            if row["preferred_platform"] == "equivalent":
                continue
            other = (
                row["platform_b"] if row["preferred_platform"] == row["platform_a"]
                else row["platform_a"]
            )
            losers.add(other)
        candidates = (set(cell["platform_a"]) | set(cell["platform_b"])) - losers
        rows.append({
            **dict(zip(keys, key, strict=True)),
            "preferred_platform": sorted(candidates)[0] if len(candidates) == 1 else "equivalent",
        })
    preference = pd.DataFrame(rows)

    contexts = [c for c in design.CTX_A9 if c in set(preference["factor_context"])]
    attenuations = sorted(preference["veg_attenuation_db_per_m"].unique())
    durations = sorted(preference["survey_days"].unique())

    fig, axes = plt.subplots(
        1, len(contexts), figsize=(1.3 * len(contexts) + 1.2, 2.6), squeeze=False
    )
    for c, context in enumerate(contexts):
        ax = axes[0][c]
        for y, days in enumerate(durations):
            for x, veg in enumerate(attenuations):
                match = preference[
                    (preference["factor_context"] == context)
                    & (preference["survey_days"] == days)
                    & (preference["veg_attenuation_db_per_m"] == veg)
                ]
                value = match["preferred_platform"].iloc[0] if len(match) else ""
                ax.add_patch(
                    plt.Rectangle(
                        (x - 0.5, y - 0.5), 1.0, 1.0,
                        facecolor=preference_colors(pd.Series([value]))[0],
                        edgecolor="#ffffff", linewidth=1.0,
                    )
                )
        ax.set_xlim(-0.5, len(attenuations) - 0.5)
        ax.set_ylim(-0.5, len(durations) - 0.5)
        ax.set_xticks(range(len(attenuations)))
        ax.set_xticklabels([f"{v:g}" for v in attenuations], fontsize=5.5)
        ax.set_yticks(range(len(durations)))
        ax.set_yticklabels([f"{int(d)} d" for d in durations] if c == 0 else [], fontsize=6)
        ax.set_title(str(context).replace("_", " "), fontsize=6)
        ax.set_xlabel("dB m⁻¹", fontsize=5.5)
        panel_label(ax, panel_letter(c), x=-0.05, y=1.10)

    shared_legend(
        fig, preference_handles(sorted(preference["preferred_platform"].unique())), ncol=5
    )
    fig.suptitle(
        "Preferred platform across attenuation and survey window", fontsize=8, y=0.995
    )
    fig.tight_layout(rect=(0.0, 0.14, 1.0, 0.93))
    paths = save_figure(fig, ctx.output_dir, "fig_core_preference_map", formats=ctx.formats)
    plt.close(fig)

    return FigureData(
        stem="fig_core_preference_map",
        title="Preferred platform across attenuation and survey window",
        paths=paths,
        table=preference,
        notes=[
            "Source: analysis/core_v3/data/core_comparison.csv.",
            "A cell is awarded to the platform that loses no pairwise contrast "
            "in it; where no such platform exists the cell is a tie.",
            "The bottom-left cell of each panel is the corrected programme's "
            "operating point: zero attenuation, one day.",
            f"Metric: {metric_label(PRIMARY_METRIC)}.",
            "Context definitions are in analysis/platform_sensitivity_v1/"
            "analysis_plan.md section 3.1.",
        ],
    )


"""Analysis-3 figures: attenuation magnitude, and whether it reorders platforms.

The scientific distinction the figures have to carry is between attenuation
changing *absolute* detection levels — which it certainly does — and attenuation
changing the *ordering* of platforms, which is the only thing that would alter a
platform recommendation. So the magnitude figure plots each platform's own
conditional mean on one axis and marks explicitly where the preferred platform
changes, rather than leaving the reader to infer an ordering change from three
descending lines.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))

from figures.data import FigureContext, FigureData, assert_headline  # noqa: E402
from figures.sensitivity.common import (  # noqa: E402
    context_label,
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
PATH_LINESTYLE = {"midpoint": "-", "path_integrated": (0, (4, 1.5)),
                  "identical at zero": (0, (1, 1))}


def _platform_means(table: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Recover per-platform conditional means from the contrast table.

    Each contrast carries both platforms' means and denominators, so the
    per-platform view is a reshape of the same numbers the tables report --
    never a second, independently computed quantity that could disagree.
    """
    frames = []
    for side in ("a", "b"):
        columns = {
            f"platform_{side}": "platform",
            f"mean_{side}": "conditional_mean",
            f"n_{side}": "n",
            f"p_feasible_{side}": "p_feasible",
            f"probability_best_{side}": "probability_best",
        }
        present = {k: v for k, v in columns.items() if k in table.columns}
        keep = [
            c for c in (
                "factor_context", "factor_ambient", "factor_propagation",
                "veg_attenuation_db_per_m", "path_formulation", "metric",
            )
            if c in table.columns
        ]
        selected = table.loc[table["metric"] == metric, [*keep, *present]]
        frames.append(selected.rename(columns=present))
    combined = pd.concat(frames, ignore_index=True)
    return combined.drop_duplicates(
        subset=[c for c in combined.columns if c not in ("conditional_mean", "n",
                                                          "p_feasible", "probability_best")]
    )


def build_magnitude(ctx: FigureContext) -> FigureData | None:
    import matplotlib.pyplot as plt

    table = load_table("propagation_magnitude")
    if table is None:
        return None
    assert_headline(PRIMARY_METRIC)

    means = _platform_means(table, PRIMARY_METRIC)
    means = require_denominator(means, ["n"])
    if means.empty:
        return None

    contexts = sorted(means["factor_context"].unique())
    ambients = sorted(means["factor_ambient"].unique())
    fig, axes = plt.subplots(
        len(ambients), len(contexts),
        figsize=(2.1 * len(contexts) + 0.8, 2.1 * len(ambients) + 1.2),
        squeeze=False, sharey=True,
    )
    seen: set[str] = set()

    for r, ambient in enumerate(ambients):
        for c, context in enumerate(contexts):
            ax = axes[r][c]
            cell = means[
                (means["factor_ambient"] == ambient) & (means["factor_context"] == context)
            ]
            for (platform, formulation), series in cell.groupby(
                ["platform", "path_formulation"]
            ):
                seen.add(str(platform))
                style = platform_style(str(platform))
                ordered = series.sort_values("veg_attenuation_db_per_m")
                ax.plot(
                    ordered["veg_attenuation_db_per_m"], ordered["conditional_mean"],
                    color=style.color, marker=style.marker, markersize=3.5,
                    linewidth=1.4,
                    linestyle=PATH_LINESTYLE.get(str(formulation), "-"),
                )

            # Mark where the preferred platform changes along the magnitude axis.
            best = (
                cell.sort_values("conditional_mean", ascending=False)
                .groupby("veg_attenuation_db_per_m")["platform"].first()
                .sort_index()
            )
            changes = best[best != best.shift()].index[1:]
            for magnitude in changes:
                ax.axvline(float(magnitude), color="#1a1a1a", linewidth=0.8,
                           linestyle=(0, (2, 2)), zorder=0)

            ax.tick_params(labelsize=6)
            if r == 0:
                ax.set_title(context_label(context), fontsize=6, linespacing=1.3)
            if c == 0:
                ax.set_ylabel(
                    f"{metric_label(PRIMARY_METRIC)}\n(ambient: {ambient})", fontsize=6
                )
            if r == len(ambients) - 1:
                ax.set_xlabel("Vegetation attenuation (dB m⁻¹)", fontsize=6)
            panel_label(ax, panel_letter(r * len(contexts) + c), x=-0.2, y=1.03)

    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], color=platform_style(p).color, marker=platform_style(p).marker,
               markersize=4, label=platform_style(p).label)
        for p in PLATFORM_ORDER if p in seen
    ]
    handles += [
        Line2D([0], [0], color="#6a6a6a", linestyle="-", label="Midpoint canopy"),
        Line2D([0], [0], color="#6a6a6a", linestyle=(0, (4, 1.5)),
               label="Path-integrated"),
        Line2D([0], [0], color="#1a1a1a", linestyle=(0, (2, 2)),
               label="Preferred platform changes"),
    ]
    shared_legend(fig, handles, ncol=4)
    fig.suptitle(
        "Platform performance across forest attenuation magnitude", fontsize=8, y=0.995
    )
    fig.tight_layout(rect=(0.0, 0.12, 1.0, 0.95))
    paths = save_figure(fig, ctx.output_dir, "fig_propagation_magnitude", formats=ctx.formats)
    plt.close(fig)

    return FigureData(
        stem="fig_propagation_magnitude",
        title="Platform performance across forest attenuation magnitude",
        paths=paths,
        table=means,
        notes=[
            "Source: analysis/platform_sensitivity_v1/data/propagation_magnitude.csv.",
            "Zero attenuation is plotted once, not twice: with the vegetation "
            "term at zero the midpoint-canopy and path-integrated formulations "
            "are identical by construction.",
            "Dashed vertical rules mark attenuation magnitudes at which the "
            "preferred platform changes — the distinction between attenuation "
            "shifting absolute detection and attenuation reordering platforms.",
            "Vertical guild structure and platform receiver geometries are "
            "retained; nothing is averaged over source or receiver height.",
            f"Metric: {metric_label(PRIMARY_METRIC)}.",
        ],
    )


def build_preference_map(ctx: FigureContext) -> FigureData | None:
    """Preferred platform across attenuation and scenario factors.

    Emitted only when the preference actually changes somewhere — the
    specification asks for this figure conditionally, and a map of one uniform
    colour would assert a finding by omission.
    """
    import matplotlib.pyplot as plt

    table = load_table("propagation_magnitude")
    if table is None:
        return None

    subset = table[table["metric"] == PRIMARY_METRIC].copy()
    if subset.empty:
        return None

    # Reduce contrasts to one preferred platform per cell: the platform that is
    # never beaten, with ties reported as such.
    rows = []
    keys = ["factor_context", "factor_ambient", "factor_propagation"]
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
        preferred = (
            sorted(candidates)[0] if len(candidates) == 1 else "equivalent"
        )
        rows.append({
            **dict(zip(keys, key, strict=True)),
            "preferred_platform": preferred,
            "veg_attenuation_db_per_m": cell["veg_attenuation_db_per_m"].iloc[0],
            "path_formulation": cell["path_formulation"].iloc[0],
        })
    preference = pd.DataFrame(rows)

    if preference["preferred_platform"].nunique() <= 1:
        print("    preference is uniform across the propagation grid; map omitted")
        return None

    preference = preference.sort_values(["path_formulation", "veg_attenuation_db_per_m"])
    contexts = sorted(preference["factor_context"].unique())
    ambients = sorted(preference["factor_ambient"].unique())
    levels = list(dict.fromkeys(preference["factor_propagation"]))

    fig, axes = plt.subplots(
        len(ambients), 1,
        figsize=(0.42 * len(levels) + 3.2, 1.3 * len(ambients) + 1.4),
        squeeze=False,
    )
    for r, ambient in enumerate(ambients):
        ax = axes[r][0]
        for y, context in enumerate(contexts):
            for x, level in enumerate(levels):
                match = preference[
                    (preference["factor_ambient"] == ambient)
                    & (preference["factor_context"] == context)
                    & (preference["factor_propagation"] == level)
                ]
                value = match["preferred_platform"].iloc[0] if len(match) else ""
                ax.add_patch(
                    plt.Rectangle(
                        (x - 0.46, y - 0.46), 0.92, 0.92,
                        facecolor=preference_colors(pd.Series([value]))[0],
                        edgecolor="#ffffff", linewidth=1.0,
                    )
                )
        ax.set_xlim(-0.5, len(levels) - 0.5)
        ax.set_ylim(-0.5, len(contexts) - 0.5)
        ax.set_yticks(range(len(contexts)))
        ax.set_yticklabels([context_label(c).replace("\n", ", ") for c in contexts], fontsize=5.5)
        ax.set_xticks(range(len(levels)))
        magnitudes = (
            preference.drop_duplicates("factor_propagation")
            .set_index("factor_propagation")["veg_attenuation_db_per_m"]
        )
        ax.set_xticklabels([f"{magnitudes[lv]:g}" for lv in levels], fontsize=5.5)
        ax.set_title(f"ambient: {ambient}", fontsize=6)
        if r == len(ambients) - 1:
            ax.set_xlabel("Vegetation attenuation (dB m⁻¹)", fontsize=6)
        panel_label(ax, panel_letter(r), x=-0.02, y=1.08)

    shared_legend(
        fig, preference_handles(sorted(preference["preferred_platform"].unique())), ncol=5
    )
    fig.suptitle("Preferred platform across forest attenuation", fontsize=8, y=0.995)
    fig.tight_layout(rect=(0.0, 0.14, 1.0, 0.94))
    paths = save_figure(
        fig, ctx.output_dir, "fig_propagation_preference_map", formats=ctx.formats
    )
    plt.close(fig)

    return FigureData(
        stem="fig_propagation_preference_map",
        title="Preferred platform across forest attenuation",
        paths=paths,
        table=preference,
        notes=[
            "Source: analysis/platform_sensitivity_v1/data/propagation_magnitude.csv.",
            "A cell is awarded to the platform that loses no pairwise contrast "
            "in it; where no such platform exists the cell is a tie.",
            "Emitted only because the preferred platform is not uniform across "
            "the grid; a uniform map would assert that finding by omission.",
            f"Metric: {metric_label(PRIMARY_METRIC)}.",
        ],
    )

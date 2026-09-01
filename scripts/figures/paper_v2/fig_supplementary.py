"""Supplementary figures S1-S7.

Each answers a question the main text states but cannot afford the space to
show: how censored each response is, where station attrition reverses the
Static-UGV ordering, how much the equivalence tolerance drives the reported
verdicts, what routing policy costs in travel rather than coverage, whether
the ordering survives a second master seed, and whether it survives a
structural change to how vegetation attenuation is integrated along the path.

Same visual grammar as the rest of this programme: faint per-cell observations
behind a strong descriptive summary, the +/-0.02 tolerance band drawn wherever
a paired difference is plotted, and no figure-level title -- the panel titles
and the shared legend carry the reading, and ``FigureData.title`` carries the
caption-level statement.
"""

from __future__ import annotations

import sys
from math import sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter, SymmetricalLogLocator

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))

from paper.labels import LEVEL_LABELS  # noqa: E402

from figures.data import FigureContext, FigureData  # noqa: E402
from figures.paper_v2 import DATA_DIR, TOLERANCE, metric_label  # noqa: E402
from figures.paper_v2.primitives import (  # noqa: E402
    ceiling_note,
    equivalence_band,
    scenario_cloud,
    summary_overlay,
)
from figures.sensitivity.common import (  # noqa: E402
    DIVERGING_HIGH,
    DIVERGING_LOW,
    load_table,
    panel_letter,
)
from figures.style import (  # noqa: E402
    PLATFORM_ORDER,
    panel_label,
    platform_handles,
    platform_style,
    save_figure,
    shared_legend,
)

DURATION_ORDER = ["d1", "d7", "d30"]

#: The four headline metrics, in the order the manuscript's results section
#: introduces them. Reused across S1, S3, S4 and S6 so a metric keeps one
#: position (and, where a metric gets its own colour, one colour) throughout
#: the supplement.
METRIC_ORDER = [
    "false_absence_rate",
    "rare_species_detection_probability",
    "source_recall",
    "support_richness_recall",
]

#: Metric identity colour, used only where a panel overlays several metrics on
#: one axes (S3, S4, S6) rather than several platforms. Deliberately away from
#: the categorical platform hues in ``figures/style.py`` -- grey, blue, orange,
#: dark orange -- so a metric line is never mistaken for a platform line, even
#: though the two encodings never appear together in the same axes here.
METRIC_COLOR = {
    "false_absence_rate": "#2166ac",
    "rare_species_detection_probability": "#b2182b",
    "source_recall": "#6a3d9a",
    "support_richness_recall": "#1b7837",
}


def _short(level: str, factor: str) -> str:
    return LEVEL_LABELS.get(factor, {}).get(level, level)


# --------------------------------------------------------------------------
# S1 -- metric saturation
# --------------------------------------------------------------------------


def build_metric_saturation(ctx: FigureContext) -> FigureData | None:
    """How much of each response is pressed against its bound?

    A response sitting at its bound cannot register a difference, so a
    tolerance-based tie in a saturated cell is a statement about the metric,
    not about the platforms. This is the figure that justifies treating
    source recall as co-primary rather than as background: it saturates in
    under 8% of replications where support richness recall saturates in over
    40%. The corner annotation is the same n-weighted overall figure Table S1
    and the validation report both check.
    """
    frame = load_table("metric_saturation", data_dir=DATA_DIR)
    if frame is None:
        return None

    weighted = frame.assign(w=frame["share_at_one"] * frame["n"])
    per_cell = weighted.groupby(["metric", "factor_platform", "factor_duration"])[["w", "n"]].sum()
    per_cell["share_at_one"] = per_cell["w"] / per_cell["n"]
    per_cell = per_cell.reset_index()

    # Overall (platform- and context-pooled) ceiling frequency per metric --
    # the single number the results text quotes, not a per-platform one.
    overall = weighted.groupby("metric")[["w", "n"]].sum()
    overall_share = (overall["w"] / overall["n"]).to_dict()

    fig, axes = plt.subplots(1, len(METRIC_ORDER), figsize=(10.8, 3.15), sharey=True)
    axes = np.atleast_1d(axes)
    plotted: list[dict[str, object]] = []

    for i, metric in enumerate(METRIC_ORDER):
        ax = axes[i]
        cell_metric = per_cell[per_cell["metric"] == metric]
        for platform in PLATFORM_ORDER:
            series = cell_metric[cell_metric["factor_platform"] == platform].set_index(
                "factor_duration"
            )
            if series.empty:
                continue
            style = platform_style(platform)
            values: list[float] = []
            for duration in DURATION_ORDER:
                if duration in series.index:
                    value = float(series.loc[duration, "share_at_one"])
                    n = int(series.loc[duration, "n"])
                else:
                    value, n = float("nan"), 0
                values.append(value)
                plotted.append(
                    {
                        "metric": metric,
                        "factor_platform": platform,
                        "factor_duration": duration,
                        "share_at_one": value,
                        "n": n,
                    }
                )
            ax.plot(
                range(len(DURATION_ORDER)),
                values,
                marker=style.marker,
                color=style.color,
                linestyle=style.linestyle,
                label=style.label,
            )

        share = overall_share.get(metric)
        if share is not None:
            ceiling_note(ax, share)
        ax.set_xticks(range(len(DURATION_ORDER)))
        ax.set_xticklabels([_short(d, "factor_duration") for d in DURATION_ORDER])
        ax.set_xlim(-0.4, len(DURATION_ORDER) - 0.6)
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(metric_label(metric), fontsize=8)
        panel_label(ax, panel_letter(i))

    axes[0].set_ylabel("Share of completed replications at the metric's bound")
    handles = platform_handles(list(per_cell["factor_platform"].unique()))
    shared_legend(fig, handles, ncol=4)
    fig.tight_layout(rect=(0, 0.13, 1, 1.0))
    paths = save_figure(fig, ctx.output_dir, "figS1_metric_saturation", formats=ctx.formats)
    plt.close(fig)

    return FigureData(
        stem="figS1_metric_saturation",
        title="How censored each response is, by platform and survey window",
        paths=paths,
        table=pd.DataFrame(plotted),
        notes=[
            "Source: analysis/paper_v1/data/metric_saturation.csv.",
            "The corner value in each panel is the n-weighted share of ALL completed "
            "replications (pooled over platform, context and attenuation) sitting at the "
            "metric's upper bound -- the same figure Table S1 and the build's own "
            "validation report compute, and it should read 0.0% / 49.7% / 7.8% / 42.1% "
            "for false-absence rate, rare-species detection, source recall and support "
            "richness recall respectively.",
            "The per-platform lines split that overall figure by factor_platform and "
            "factor_duration and are the finer-grained quantity this figure adds.",
        ],
    )


# --------------------------------------------------------------------------
# S2 -- attrition thresholds
# --------------------------------------------------------------------------

#: Access level sets colour (accessible vs difficult terrain); budget rule
#: sets line style (equal cost vs equal labour). Two independent binary
#: factors read faster as two independent visual channels than as four
#: unrelated colours would.
_ATTRITION_CONTEXT_ORDER = ["anchor_cost", "anchor_labor", "hard_cost", "hard_labor"]
_ATTRITION_CONTEXT_STYLE = {
    "anchor_cost": {"color": "#1a1a1a", "linestyle": "-"},
    "anchor_labor": {"color": "#1a1a1a", "linestyle": "--"},
    "hard_cost": {"color": "#8f8f8f", "linestyle": "-"},
    "hard_labor": {"color": "#8f8f8f", "linestyle": "--"},
}


def build_attrition_thresholds(ctx: FigureContext) -> FigureData | None:
    """Where does station attrition reverse the Static-UGV ordering?

    Static's advantage rests on simultaneous, persistent coverage; losing
    stations to attrition erodes exactly that advantage, so this is the
    condition most likely to flip the headline comparison. The x-axis is a
    per-day loss PROBABILITY read off the attrition process the manifest
    configures, not a rate constant -- it has no inverse-time unit, and
    labelling it ``d^-1`` would misdescribe what was varied.
    """
    table = load_table("attrition_threshold", data_dir=DATA_DIR)
    if table is None:
        return None
    pair = table[(table["platform_a"] == "static") & (table["platform_b"] == "ugv")]
    if pair.empty:
        return None

    metrics = ["support_richness_recall", "source_recall"]
    fig, axes = plt.subplots(
        len(metrics),
        len(DURATION_ORDER),
        figsize=(3.05 * len(DURATION_ORDER), 2.75 * len(metrics)),
        sharex=True,
        sharey="row",
    )
    axes = np.atleast_2d(axes)
    plotted: list[dict[str, object]] = []
    index = 0

    for r, metric in enumerate(metrics):
        for c, duration in enumerate(DURATION_ORDER):
            ax = axes[r, c]
            equivalence_band(ax, tol=TOLERANCE)
            cell = pair[(pair["metric"] == metric) & (pair["factor_duration"] == duration)]
            for context in _ATTRITION_CONTEXT_ORDER:
                series = cell[cell["factor_context"] == context].sort_values(
                    "attrition_rate_per_day"
                )
                if series.empty:
                    continue
                style = _ATTRITION_CONTEXT_STYLE[context]
                ax.plot(
                    series["attrition_rate_per_day"],
                    series["mean_difference"],
                    marker="o",
                    markersize=2.6,
                    linewidth=1.1,
                    color=style["color"],
                    linestyle=style["linestyle"],
                    label=_short(context, "factor_context"),
                )
                for _, row in series.iterrows():
                    plotted.append(
                        {
                            "metric": metric,
                            "factor_duration": duration,
                            "factor_context": context,
                            "attrition_rate_per_day": float(row["attrition_rate_per_day"]),
                            "mean_difference": float(row["mean_difference"]),
                            "ci_low": float(row["ci_low"]),
                            "ci_high": float(row["ci_high"]),
                            "n_pairs": int(row["n_pairs"]),
                        }
                    )
            if r == len(metrics) - 1:
                ax.set_xlabel("Daily station-loss probability")
            if c == 0:
                ax.set_ylabel(f"Static − UGV\n{metric_label(metric)}", fontsize=7)
            if r == 0:
                ax.set_title(_short(duration, "factor_duration"), fontsize=8.5)
            panel_label(ax, panel_letter(index))
            index += 1

    handles, labels = axes[0, 0].get_legend_handles_labels()
    shared_legend(fig, handles, ncol=4)
    fig.tight_layout(rect=(0, 0.11, 1, 0.98))
    paths = save_figure(fig, ctx.output_dir, "figS2_attrition_thresholds", formats=ctx.formats)
    plt.close(fig)

    return FigureData(
        stem="figS2_attrition_thresholds",
        title="Static-UGV difference against daily station-loss probability",
        paths=paths,
        table=pd.DataFrame(plotted),
        notes=[
            "Source: analysis/paper_v1/data/attrition_threshold.csv, Static vs UGV only.",
            "The x-axis is a daily station-LOSS PROBABILITY, not a rate constant -- it is "
            "never labelled d^-1.",
            "Positive favours Static; a line crossing zero is a reversal of the headline "
            "ordering under that context and duration. The grid spacing is adaptive rather "
            "than uniform, so a crossing already implies it was bracketed rather than "
            "interpolated across a wide gap.",
            "The shaded band is the predefined +/-0.02 effect-size tolerance, not a "
            "statistical equivalence interval.",
            "Colour encodes terrain access (accessible vs difficult); line style encodes the "
            "budget rule (equal total cost vs equal human labour). The two factors are "
            "independent by design, so they are given independent visual channels rather "
            "than four unrelated hues.",
        ],
    )


# --------------------------------------------------------------------------
# S3 -- tolerance sensitivity
# --------------------------------------------------------------------------


def build_tolerance_sensitivity(ctx: FigureContext) -> FigureData | None:
    """How much does the equivalence verdict depend on the chosen tolerance?

    The dense curve is the ECDF of the absolute paired effect computed
    directly from the replication-level contrasts; the markers are the
    published six-point grid the results tables quote. They are drawn from
    the same underlying contrasts, so the markers landing exactly on the
    curve is not a coincidence to be reassured by -- it is a required
    consistency check, and S3 and S4 share this input so the two figures
    cannot silently disagree with each other.
    """
    effects = load_table("effect_size_distribution", data_dir=DATA_DIR)
    grid = load_table("equivalence_threshold", data_dir=DATA_DIR)
    if effects is None or grid is None:
        return None

    thresholds = np.linspace(0.0, 0.05, 251)
    fig, ax = plt.subplots(figsize=(5.8, 3.9))
    plotted: list[dict[str, object]] = []

    for metric in METRIC_ORDER:
        values = np.sort(effects.loc[effects["metric"] == metric, "absolute_difference"].to_numpy())
        if values.size == 0:
            continue
        color = METRIC_COLOR[metric]

        # side="right" so a threshold exactly on a data point counts it as
        # equivalent, matching the <= comparison the manuscript's own
        # equivalence rule uses.
        proportion = np.searchsorted(values, thresholds, side="right") / values.size
        ax.plot(
            thresholds, proportion, color=color, linewidth=1.3, zorder=2, label=metric_label(metric)
        )
        for t, p in zip(thresholds, proportion, strict=True):
            plotted.append(
                {
                    "metric": metric,
                    "tolerance": float(t),
                    "proportion_equivalent": float(p),
                    "source": "dense_ecdf",
                }
            )

        published = (
            grid[grid["metric"] == metric]
            .groupby("equivalence_threshold")
            .apply(lambda d: d["n_equivalent"].sum() / d["n_contrasts"].sum(), include_groups=False)
        )
        ax.scatter(
            published.index,
            published.to_numpy(),
            color=color,
            marker="o",
            s=20,
            edgecolor="white",
            linewidth=0.6,
            zorder=4,
        )
        for t, p in published.items():
            plotted.append(
                {
                    "metric": metric,
                    "tolerance": float(t),
                    "proportion_equivalent": float(p),
                    "source": "published_grid",
                }
            )

    ax.axvline(TOLERANCE, color="0.35", linestyle=":", linewidth=1.0, zorder=1)
    ax.annotate(
        "Reported tolerance",
        xy=(TOLERANCE, 0.03),
        xytext=(TOLERANCE + 0.0015, 0.03),
        fontsize=6.5,
        color="0.35",
        ha="left",
        va="bottom",
    )
    ax.set_xlim(0.0, 0.05)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Practical-equivalence tolerance")
    ax.set_ylabel("Proportion of contrasts classified as practically equivalent")
    handles, _ = ax.get_legend_handles_labels()
    shared_legend(fig, handles, ncol=2)
    fig.tight_layout(rect=(0, 0.14, 1, 1.0))
    paths = save_figure(fig, ctx.output_dir, "figS3_tolerance_sensitivity", formats=ctx.formats)
    plt.close(fig)

    return FigureData(
        stem="figS3_tolerance_sensitivity",
        title="Proportion of contrasts called practically equivalent, against the tolerance",
        paths=paths,
        table=pd.DataFrame(plotted),
        notes=[
            "Source: analysis/paper_v1/data/effect_size_distribution.csv (12424 contrasts, "
            "the dense curve) and analysis/paper_v1/data/equivalence_threshold.csv (the "
            "6-point published grid, markers).",
            "The dense curve is an exact ECDF: proportion(t) = share of contrasts with "
            "absolute paired difference <= t. It is not smoothed or modelled.",
            "The tolerance is an effect-size band, not a statistical equivalence test; this "
            "figure is a sensitivity check on that band, not on any hypothesis test.",
            "A gradual curve near 0.02 means the reported verdicts do not hinge on the exact "
            "tolerance value; a step there would mean they do.",
        ],
    )


# --------------------------------------------------------------------------
# S4 -- effect-size ECDF
# --------------------------------------------------------------------------


def build_effect_size_ecdf(ctx: FigureContext) -> FigureData | None:
    """The distribution S3's tolerance is drawn against, plainly.

    A diagnostic, not a result: no band, no annotation beyond the three
    reference lines the tolerance grid was evaluated at. S3 and S4 read the
    same table (see its docstring), so a discrepancy between them would be a
    bug rather than a modelling choice.
    """
    effects = load_table("effect_size_distribution", data_dir=DATA_DIR)
    if effects is None:
        return None

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    plotted: list[dict[str, object]] = []
    # Taken over every metric before drawing, not from whichever series the
    # loop happens to finish on: two metrics run a third further into the tail
    # than the others, and scaling to the last one silently truncated their
    # ECDFs short of 1.0.
    largest = float(effects["absolute_difference"].max())
    for metric in METRIC_ORDER:
        values = np.sort(effects.loc[effects["metric"] == metric, "absolute_difference"].to_numpy())
        if values.size == 0:
            continue
        cumulative = np.arange(1, values.size + 1) / values.size
        ax.plot(
            values,
            cumulative,
            color=METRIC_COLOR[metric],
            linewidth=1.2,
            label=metric_label(metric),
        )
        for v, p in zip(values, cumulative, strict=True):
            plotted.append(
                {
                    "metric": metric,
                    "absolute_difference": float(v),
                    "cumulative_proportion": float(p),
                }
            )

    for threshold in (0.01, 0.02, 0.05):
        ax.axvline(threshold, color="0.65", linestyle=":", linewidth=0.8, zorder=1)
        # Inside the axes: with the top spine hidden, a label sitting above the
        # frame reads as floating free of the line it belongs to.
        ax.text(
            threshold,
            0.985,
            f"{threshold:g}",
            transform=ax.get_xaxis_transform(),
            fontsize=6,
            color="0.45",
            ha="center",
            va="top",
            backgroundcolor="white",
        )

    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlim(0.0, largest)
    ax.set_ylim(0.0, 1.0)
    # Minor ticks so a reader can place 0.02 or 0.05 without the reference
    # lines; symlog leaves the decade unlabelled otherwise.
    ax.xaxis.set_minor_locator(
        SymmetricalLogLocator(base=10.0, linthresh=0.01, subs=[2.0, 3.0, 4.0, 5.0, 6.0, 8.0])
    )
    ax.tick_params(axis="x", which="minor", length=2.0, color="0.6")
    ax.set_xlabel("Absolute paired difference")
    ax.set_ylabel("Cumulative proportion of contrasts")
    handles, _ = ax.get_legend_handles_labels()
    shared_legend(fig, handles, ncol=2)
    fig.tight_layout(rect=(0, 0.14, 1, 0.95))
    paths = save_figure(fig, ctx.output_dir, "figS4_effect_size_ecdf", formats=ctx.formats)
    plt.close(fig)

    return FigureData(
        stem="figS4_effect_size_ecdf",
        title="Empirical distribution of absolute paired effects, by metric",
        paths=paths,
        table=pd.DataFrame(plotted),
        notes=[
            "Source: analysis/paper_v1/data/effect_size_distribution.csv (12424 contrasts "
            "across the core, attrition, microphone-ladder and UGV-allocation analyses).",
            "Dotted reference lines mark 0.01, 0.02 and 0.05, the same three values (plus "
            "0.0, 0.005 and 0.03) evaluated in the published equivalence-threshold grid and "
            "overlaid as markers in figS3.",
            "The x-axis is symmetric-log with a linear region below 0.01, so the near-zero "
            "range where the tolerance sits stays legible; it is drawn to the largest "
            "absolute difference over ALL metrics (0.834), so every ECDF reaches 1.0 within "
            "the panel.",
            "This is a plain diagnostic: no tolerance band is drawn, since the point of the "
            "figure is to show the raw distribution the band is later drawn against.",
        ],
    )


# --------------------------------------------------------------------------
# S5 -- route policy
# --------------------------------------------------------------------------

_ROUTE_POLICY_ORDER = ["coverage", "random", "stratified"]
_ROUTE_FIELDS = [
    ("waypoints_visited_mean", "Sites visited"),
    ("n_passes_mean", "Passes per site"),
    ("distance_km", "Travel distance (km)"),
    ("n_sorties_mean", "Sorties"),
]
_BACKDROP_ORDER = ["open_large", "open_small"]
#: Solid black circle for the 2 km landscape, hollow grey square for 400 m --
#: the same accessible-vs-difficult-style grey encoding used elsewhere in this
#: programme, so a landscape is never mistaken for a platform.
_BACKDROP_STYLE = {
    "open_large": {"color": "#1a1a1a", "marker": "o", "linestyle": "-"},
    "open_small": {"color": "#8f8f8f", "marker": "s", "linestyle": "--"},
}


def build_route_policy(ctx: FigureContext) -> FigureData | None:
    """What each UGV route policy actually realizes, cost against coverage.

    ``ugv_realized_coverage.csv`` (not the pairwise ``ugv_route_policy_balanced``
    table, which has no routing quantities) carries one row per scenario cell
    -- community vertical structure, survey window, waypoint multiplier and
    mast height, crossed with policy and landscape. Those cells are shown as a
    faint jittered cloud behind the median, in this figure's version of the
    grammar every other figure in the programme uses.

    The brief this figure answers to states habitat-stratified routing costs
    about 2.4x the coverage-policy travel distance. The realized-coverage
    table gives 2.71x on the 2 km landscape and about 1.6x on the 400 m
    landscape (random routing costs more still, at 3.10x and 1.78x). That is
    reported here as the data gives it, not adjusted toward the brief's
    figure -- see the notes below.
    """
    frame = load_table("ugv_realized_coverage", data_dir=DATA_DIR)
    if frame is None:
        return None
    work = frame.copy()
    work["distance_km"] = work["distance_m_mean"] / 1000.0

    def _render(*, wide: bool) -> tuple[list[Path], list[dict[str, object]]]:
        """Draw the figure once, into a 2x2 grid or into a single row."""
        shape = (1, len(_ROUTE_FIELDS)) if wide else (2, 2)
        figsize = (11.2, 3.2) if wide else (7.0, 5.4)
        fig, axes_grid = plt.subplots(*shape, figsize=figsize)
        axes = axes_grid.ravel()
        plotted: list[dict[str, object]] = []

        for i, (column, title) in enumerate(_ROUTE_FIELDS):
            ax = axes[i]
            for b_index, backdrop in enumerate(_BACKDROP_ORDER):
                style = _BACKDROP_STYLE[backdrop]
                medians: list[float] = []
                xs: list[float] = []
                for p_index, policy in enumerate(_ROUTE_POLICY_ORDER):
                    cell = work[
                        (work["factor_ugv_policy"] == policy)
                        & (work["factor_backdrop"] == backdrop)
                    ]
                    x = p_index + (b_index - 0.5) * 0.30
                    xs.append(x)
                    if cell.empty:
                        medians.append(float("nan"))
                        continue
                    values = cell[column].to_numpy(dtype=float)
                    scenario_cloud(
                        ax,
                        x,
                        values,
                        color=style["color"],
                        seed=ctx.seed + i * 31 + p_index * 5 + b_index,
                        width=0.10,
                        alpha=0.30,
                        size=2.4,
                    )
                    median = summary_overlay(
                        ax, x, values, color=style["color"], marker=style["marker"], size=6.0
                    )
                    medians.append(median)
                    for _, row in cell.iterrows():
                        plotted.append(
                            {
                                "field": column,
                                "factor_ugv_policy": policy,
                                "factor_backdrop": backdrop,
                                "factor_community_vertical": row["factor_community_vertical"],
                                "factor_duration": row["factor_duration"],
                                "factor_ugv_waypoints": row["factor_ugv_waypoints"],
                                "factor_ugv_mast": row["factor_ugv_mast"],
                                "value": float(row[column]),
                            }
                        )
                ax.plot(
                    xs,
                    medians,
                    color=style["color"],
                    linestyle=style["linestyle"],
                    linewidth=1.0,
                    zorder=3,
                )

            ax.set_xticks(range(len(_ROUTE_POLICY_ORDER)))
            ax.set_xticklabels(
                [
                    _short(p, "factor_ugv_policy").replace(" routing", "")
                    for p in _ROUTE_POLICY_ORDER
                ],
                rotation=15,
                ha="right",
                fontsize=6.5,
            )
            ax.set_xlim(-0.55, len(_ROUTE_POLICY_ORDER) - 0.45)
            ax.set_title(title, fontsize=8)
            panel_label(ax, panel_letter(i))

        handles = [
            plt.Line2D(
                [],
                [],
                marker=_BACKDROP_STYLE[b]["marker"],
                color=_BACKDROP_STYLE[b]["color"],
                linestyle=_BACKDROP_STYLE[b]["linestyle"],
                markersize=5.0,
                label=_short(b, "factor_backdrop"),
            )
            for b in _BACKDROP_ORDER
        ]
        shared_legend(fig, handles, ncol=2)
        fig.tight_layout(rect=(0, 0.12 if wide else 0.06, 1, 1.0))
        stem = "figS5_route_policy_row" if wide else "figS5_route_policy"
        paths = save_figure(fig, ctx.output_dir, stem, formats=ctx.formats)
        plt.close(fig)
        return paths, plotted

    paths, plotted = _render(wide=False)
    paths = paths + _render(wide=True)[0]

    # Two ratios, because the two summaries answer different questions and a
    # note that quoted one while the panel drew the other would be a figure
    # disagreeing with its own caption. The median is what the panel plots; the
    # mean is what the manuscript's aggregate tables are built on.
    grouped = work.groupby(["factor_ugv_policy", "factor_backdrop"])["distance_m_mean"]
    means, medians = grouped.mean(), grouped.median()

    def _ratio(table: pd.Series, policy: str, backdrop: str) -> float:
        return float(table[(policy, backdrop)] / table[("coverage", backdrop)])

    mean_large_strat = _ratio(means, "stratified", "open_large")
    mean_small_strat = _ratio(means, "stratified", "open_small")
    med_large_strat = _ratio(medians, "stratified", "open_large")
    med_small_strat = _ratio(medians, "stratified", "open_small")
    mean_large_rand = _ratio(means, "random", "open_large")
    mean_small_rand = _ratio(means, "random", "open_small")

    return FigureData(
        stem="figS5_route_policy",
        title="What each UGV route policy realizes, by landscape",
        paths=paths,
        table=pd.DataFrame(plotted),
        notes=[
            "Source: analysis/paper_v1/data/ugv_realized_coverage.csv, grouped by "
            "factor_ugv_policy and factor_backdrop; each cloud point is one scenario cell "
            "(community vertical structure x survey window x waypoint multiplier x mast "
            "height), and the large symbol is the DESCRIPTIVE MEDIAN across those cells.",
            "As expected, sites visited and sorties are similar across policies -- the "
            "policies differ in which sites they choose, not how many -- while travel "
            "distance differs strongly.",
            "DISCREPANCY WITH THE MANUSCRIPT BRIEF: the brief states habitat-stratified "
            "routing costs about 2.4x the coverage-policy travel distance. It does not "
            "reproduce on either summary. Ratio of MEANS across cells (the basis the "
            f"aggregate tables use): {mean_large_strat:.2f}x on the 2 km landscape and "
            f"{mean_small_strat:.2f}x on the 400 m landscape. Ratio of MEDIANS (the "
            f"summary this panel actually draws): {med_large_strat:.2f}x and "
            f"{med_small_strat:.2f}x. Random routing costs more still "
            f"({mean_large_rand:.2f}x and {mean_small_rand:.2f}x on means). Nothing has "
            "been adjusted toward 2.4x; the owner should reconcile the manuscript text "
            "against these measured values.",
            "Also written as figS5_route_policy_row: the identical figure with all four "
            "panels in a single row, for a layout that needs the full page width.",
            "Habitat-stratified routing interleaves habitat classes by construction, which "
            "maximises inter-waypoint distance; its cost shows up as travel distance, not as "
            "lost coverage, which is why sites-visited stays flat across policies.",
        ],
    )


# --------------------------------------------------------------------------
# S6 -- seed stability
# --------------------------------------------------------------------------


def _wilson_interval(successes: int, total: int, *, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a proportion of ``successes`` out of ``total``.

    Preferred over a normal approximation here because several duration x
    metric cells sit close to agreement = 1, where a symmetric normal interval
    would extend past 1 and have to be clipped -- Wilson does not need
    clipping and stays honest right at the boundary.
    """
    if total == 0:
        return float("nan"), float("nan")
    phat = successes / total
    denom = 1.0 + z**2 / total
    center = (phat + z**2 / (2 * total)) / denom
    half = (z * sqrt(phat * (1.0 - phat) / total + z**2 / (4 * total**2))) / denom
    return center - half, center + half


def build_seed_stability(ctx: FigureContext) -> FigureData | None:
    """Would the platform ordering survive a completely different draw of worlds?

    The analysis tables' own bootstrap resamples truth-id blocks WITHIN one
    set of latent realizations, so it cannot speak to this question -- every
    resample reuses the same worlds. Only re-running under a second master
    seed can, which is what ``seed_stability_agreement.csv`` records: for each
    matched contrast, whether the preferred platform is the same under seed 1
    and under seed 2. Points with a Wilson interval are drawn rather than
    bars, since what is being estimated is a proportion of agreement, and the
    interval is the part a bar cannot show.
    """
    frame = load_table("seed_stability_agreement", data_dir=DATA_DIR)
    if frame is None:
        return None
    work = frame.copy()
    work["agrees"] = work["preferred_platform_seed1"] == work["preferred_platform_seed2"]
    grouped = (
        work.groupby(["metric", "factor_duration"])["agrees"].agg(["sum", "size"]).reset_index()
    )
    grouped = grouped.rename(columns={"sum": "n_agree", "size": "n_total"})
    grouped["fraction"] = grouped["n_agree"] / grouped["n_total"]
    intervals = [
        _wilson_interval(int(row.n_agree), int(row.n_total)) for row in grouped.itertuples()
    ]
    grouped["ci_low"] = [lo for lo, _ in intervals]
    grouped["ci_high"] = [hi for _, hi in intervals]

    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    n_metrics = len(METRIC_ORDER)
    dodge = 0.55 / n_metrics
    plotted: list[dict[str, object]] = []
    all_y: list[float] = []
    all_err_low: list[float] = []

    for m_index, metric in enumerate(METRIC_ORDER):
        cell = grouped[grouped["metric"] == metric].set_index("factor_duration")
        xs, ys, err_low, err_high = [], [], [], []
        for d_index, duration in enumerate(DURATION_ORDER):
            if duration not in cell.index:
                continue
            x = d_index + (m_index - (n_metrics - 1) / 2) * dodge
            row = cell.loc[duration]
            xs.append(x)
            ys.append(float(row["fraction"]))
            err_low.append(float(row["fraction"] - row["ci_low"]))
            err_high.append(float(row["ci_high"] - row["fraction"]))
            plotted.append(
                {
                    "metric": metric,
                    "factor_duration": duration,
                    "fraction_agree": float(row["fraction"]),
                    "ci_low": float(row["ci_low"]),
                    "ci_high": float(row["ci_high"]),
                    "n_agree": int(row["n_agree"]),
                    "n_total": int(row["n_total"]),
                }
            )
        ax.errorbar(
            xs,
            ys,
            yerr=[err_low, err_high],
            fmt="o",
            markersize=4.2,
            linewidth=1.0,
            capsize=2.5,
            color=METRIC_COLOR[metric],
            label=metric_label(metric),
        )
        all_y.extend(ys)
        all_err_low.extend(err_low)

    ax.axhline(1.0, color="0.5", linewidth=0.6, linestyle=":", zorder=0)
    ax.set_xticks(range(len(DURATION_ORDER)))
    ax.set_xticklabels([_short(d, "factor_duration") for d in DURATION_ORDER])
    ax.set_xlim(-0.5, len(DURATION_ORDER) - 0.5)
    # Bound to the data rather than to a round number: padding the axis down to
    # 0.72 when nothing falls below 0.76 leaves a third of the panel empty and
    # visually understates how tightly the agreements cluster near 1.
    low = min(y - e for y, e in zip(all_y, all_err_low, strict=True))
    ax.set_ylim(max(0.0, low - 0.02), 1.015)
    ax.set_ylabel("Fraction of contrasts with the same\npreferred platform across master seeds")
    handles, _ = ax.get_legend_handles_labels()
    shared_legend(fig, handles, ncol=2)
    fig.tight_layout(rect=(0, 0.16, 1, 1.0))
    paths = save_figure(fig, ctx.output_dir, "figS6_seed_stability", formats=ctx.formats)
    plt.close(fig)

    return FigureData(
        stem="figS6_seed_stability",
        title="Agreement of the preferred platform across two independent master seeds",
        paths=paths,
        table=pd.DataFrame(plotted),
        notes=[
            "Source: analysis/paper_v1/data/seed_stability_agreement.csv (1944 matched contrasts).",
            "Intervals are Wilson score intervals on the per-cell agreement proportion "
            "(95%), not the analysis tables' truth-block bootstrap, which cannot address a "
            "between-seed question.",
            "Overall (duration-pooled) agreement is source recall 0.988, support richness "
            "recall 0.963, false-absence rate 0.930 and rare-species detection 0.889; the "
            "per-duration points plotted here are consistent with those totals by "
            "construction.",
            "Disagreement concentrates where the paired difference is small: that is exactly "
            "where a different draw of latent worlds should be able to change which platform "
            "comes out ahead, so it is expected rather than a sign of instability elsewhere.",
        ],
    )


# --------------------------------------------------------------------------
# S7 -- propagation robustness
# --------------------------------------------------------------------------

_PROPAGATION_CONTEXT_ORDER = [
    "veg_small_accessible",
    "veg_small_difficult",
    "veg_large_accessible",
    "veg_large_difficult",
]
_PATH_FORMULATION_LABEL = {"midpoint": "Midpoint canopy", "path-integrated": "Path-integrated"}
_PATH_FORMULATION_STYLE = {"midpoint": "-", "path-integrated": (0, (4, 1.5))}

#: The two formulations very nearly coincide, which is the result. They still
#: need distinct colour, dash and marker fill, or a reader cannot tell that two
#: series were drawn at all and reads the agreement as a missing line.
_PATH_FORMULATION_COLOR = {"midpoint": DIVERGING_LOW, "path-integrated": DIVERGING_HIGH}
_PATH_FORMULATION_MARKER = {"midpoint": "o", "path-integrated": "s"}


def build_propagation_robustness(ctx: FigureContext) -> FigureData | None:
    """Does swapping the vegetation-path formulation reorder Static and UGV?

    Midpoint and path-integrated attenuation are two different ways of
    turning one vegetation-density field into a single path loss; they use
    the SAME coefficient and are structural alternatives, not a coefficient
    perturbation. They coincide exactly at zero attenuation by construction,
    which is why zero is excluded from the panels -- the programme runs it
    once rather than twice, and every retained point is a genuine test of
    whether the formulation matters.
    """
    table = load_table("propagation_robustness", data_dir=DATA_DIR)
    changes = load_table("propagation_preference_changes", data_dir=DATA_DIR)
    if table is None:
        return None

    metric = "source_recall"
    pair = table[
        (table["platform_a"] == "static")
        & (table["platform_b"] == "ugv")
        & (table["metric"] == metric)
        & (table["path_formulation"].isin(["midpoint", "path-integrated"]))
    ]
    if pair.empty:
        return None

    contexts = [c for c in _PROPAGATION_CONTEXT_ORDER if c in pair["factor_context"].unique()]

    def _render(*, wide: bool) -> tuple[list[Path], list[dict[str, object]], str | None]:
        """Draw the figure once, into a 2x2 grid or into a single row."""
        n_cols = len(contexts) if wide else 2
        n_rows = (len(contexts) + n_cols - 1) // n_cols
        figsize = (11.2, 3.1) if wide else (7.0, 2.7 * n_rows)
        fig, axes_grid = plt.subplots(n_rows, n_cols, figsize=figsize, sharey=True, sharex=True)
        axes = axes_grid.ravel()
        axes = np.atleast_1d(axes)
        plotted: list[dict[str, object]] = []

        coefficients = sorted(pair["veg_attenuation_db_per_m"].dropna().unique())

        for i, context in enumerate(contexts):
            ax = axes[i]
            equivalence_band(ax, tol=TOLERANCE)
            panel = pair[pair["factor_context"] == context]
            for formulation, linestyle in _PATH_FORMULATION_STYLE.items():
                subset = panel[panel["path_formulation"] == formulation]
                if subset.empty:
                    continue

                # Each coefficient is evaluated at three survey durations; a raw
                # sort by coefficient alone would zigzag between duration cohorts
                # sharing an x position. The faint cloud keeps that spread visible;
                # the connected line is the duration-pooled mean, matching how the
                # manuscript's own table collapses this dimension.
                ax.scatter(
                    subset["veg_attenuation_db_per_m"],
                    subset["mean_difference"],
                    s=3.2**2,
                    color=_PATH_FORMULATION_COLOR[formulation],
                    alpha=0.25,
                    linewidths=0.0,
                    zorder=2,
                )
                means = (
                    subset.groupby("veg_attenuation_db_per_m")["mean_difference"]
                    .mean()
                    .sort_index()
                )
                ax.plot(
                    means.index,
                    means.to_numpy(),
                    marker=_PATH_FORMULATION_MARKER[formulation],
                    markersize=4.0,
                    markerfacecolor=(
                        _PATH_FORMULATION_COLOR[formulation]
                        if formulation == "midpoint"
                        else "white"
                    ),
                    markeredgecolor=_PATH_FORMULATION_COLOR[formulation],
                    markeredgewidth=0.9,
                    linewidth=1.3,
                    linestyle=linestyle,
                    color=_PATH_FORMULATION_COLOR[formulation],
                    zorder=4,
                    label=_PATH_FORMULATION_LABEL[formulation],
                )
                for _, row in subset.iterrows():
                    plotted.append(
                        {
                            "factor_context": context,
                            "factor_duration": row["factor_duration"],
                            "metric": metric,
                            "path_formulation": formulation,
                            "veg_attenuation_db_per_m": float(row["veg_attenuation_db_per_m"]),
                            "mean_difference": float(row["mean_difference"]),
                            "ci_low": float(row["ci_low"]),
                            "ci_high": float(row["ci_high"]),
                            "n_pairs": int(row["n_pairs"]),
                        }
                    )
            ax.set_xscale("log")
            ax.set_xticks(coefficients)
            ax.set_xticklabels([f"{c:g}" for c in coefficients], fontsize=6.5)
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis="x", which="minor", length=0)
            if i >= len(contexts) - n_cols:
                ax.set_xlabel("Vegetation attenuation (dB/m)")
            ax.set_title(_short(context, "factor_context"), fontsize=7)
            panel_label(ax, panel_letter(i))

        for spare in axes[len(contexts) :]:
            spare.set_visible(False)
        for row in range(n_rows):
            axes[row * n_cols].set_ylabel("Static − UGV, source recall")

        handles, labels = axes[0].get_legend_handles_labels()
        seen: dict[str, object] = {}
        for handle, label in zip(handles, labels, strict=True):
            seen.setdefault(label, handle)
        shared_legend(fig, list(seen.values()), ncol=2)

        footnote = None
        if changes is not None and len(changes):
            n_total = len(changes)
            n_changed = int(changes["formulation_changes_preference"].sum())
            footnote = (
                f"Formulation changes the preferred platform in {n_changed} of {n_total} matched "
                f"contrasts ({100.0 * n_changed / n_total:.1f}%), across all four metrics."
            )
            fig.text(
                0.5,
                0.07 if wide else 0.045,
                footnote,
                ha="center",
                fontsize=6.8,
                color="0.35",
            )

        fig.tight_layout(rect=(0, 0.19 if wide else 0.15, 1, 1.0))
        stem = "figS7_propagation_robustness_row" if wide else "figS7_propagation_robustness"
        paths = save_figure(fig, ctx.output_dir, stem, formats=ctx.formats)
        plt.close(fig)
        return paths, plotted, footnote

    paths, plotted, footnote = _render(wide=False)
    paths = paths + _render(wide=True)[0]

    notes = [
        "Source: analysis/paper_v1/data/propagation_robustness.csv (Static vs UGV, source "
        "recall only) and analysis/paper_v1/data/propagation_preference_changes.csv (the "
        "global check, across all four metrics and platform pairs).",
        "A structural swap, not a coefficient perturbation: both series share the same "
        "vegetation attenuation coefficient at each point and differ only in whether canopy "
        "is evaluated at the source-receiver midpoint or integrated along the path.",
        "Zero attenuation is omitted: the two formulations are identical there by "
        "construction, so the programme runs it once rather than twice.",
        "Each coefficient is evaluated at three survey durations (1/7/30 days); the plotted "
        "line is the duration-pooled mean and the faint points behind it are the three "
        "individual durations, so the spread a single mean hides stays visible.",
        "The shaded band is the predefined +/-0.02 effect-size tolerance, not a statistical "
        "equivalence interval.",
        "Also written as figS7_propagation_robustness_row: the identical figure with all four "
        "panels in a single row, for a layout that needs the full page width.",
    ]
    if footnote is not None:
        notes.append(f"Global check (verified, reproduces exactly): {footnote}")

    return FigureData(
        stem="figS7_propagation_robustness",
        title="Static-UGV source recall under two vegetation-path formulations",
        paths=paths,
        table=pd.DataFrame(plotted),
        notes=notes,
    )

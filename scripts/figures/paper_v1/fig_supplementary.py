"""Supporting-information figures S1-S10.

Each answers a question the main text states but cannot afford the space to
show: the other two metrics' preference maps, how censored each response is,
where the attrition crossovers sit, what feasibility does to a ranking, and how
much any of it depends on the tolerance and the master seed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))

from paper.labels import LEVEL_LABELS, METRIC_LABELS  # noqa: E402
from sensitivity.core import PLATFORM_COL  # noqa: E402

from figures.data import FigureContext, FigureData  # noqa: E402
from figures.paper_v1 import DATA_DIR  # noqa: E402
from figures.paper_v1.fig_main import build_preference_map  # noqa: E402
from figures.sensitivity.common import load_table, panel_letter  # noqa: E402
from figures.style import panel_label, platform_style, save_figure, shared_legend  # noqa: E402


def _label(level: str, factor: str) -> str:
    return LEVEL_LABELS.get(factor, {}).get(level, level)


def build_preference_false_absence(ctx: FigureContext):
    return build_preference_map(
        ctx, metric="false_absence_rate", stem="figS01_preference_false_absence"
    )


def build_preference_rare_species(ctx: FigureContext):
    return build_preference_map(
        ctx, metric="rare_species_detection_probability", stem="figS02_preference_rare_species"
    )


def build_metric_saturation(ctx: FigureContext):
    """How much of each response is pressed against its bound?"""
    frame = load_table("metric_saturation", data_dir=DATA_DIR)
    if frame is None:
        return None
    weighted = frame.assign(w=frame["share_at_one"] * frame["n"])
    grouped = weighted.groupby(["metric", "factor_platform", "factor_duration"])
    share = (grouped["w"].sum() / grouped["n"].sum()).rename("share_at_one").reset_index()

    metrics = sorted(share["metric"].unique())
    fig, axes = plt.subplots(1, len(metrics), figsize=(2.9 * len(metrics), 3.1), sharey=True)
    axes = np.atleast_1d(axes)
    durations = ["d1", "d7", "d30"]
    for i, metric in enumerate(metrics):
        ax = axes[i]
        cell = share[share["metric"] == metric]
        for platform in ["static", "uav", "ugv", "ugv_array"]:
            series = cell[cell["factor_platform"] == platform].set_index("factor_duration")
            if series.empty:
                continue
            style = platform_style(platform)
            values = [float(series["share_at_one"].get(d, np.nan)) for d in durations]
            ax.plot(
                range(len(durations)),
                values,
                marker=style.marker,
                color=style.color,
                linestyle=style.linestyle,
                label=style.label,
            )
        ax.set_xticks(range(len(durations)))
        ax.set_xticklabels([_label(d, "factor_duration") for d in durations])
        ax.set_ylim(0, 1)
        ax.set_title(METRIC_LABELS.get(metric, metric), fontsize=7)
        panel_label(ax, panel_letter(i))
    axes[0].set_ylabel("Share of replications at the metric's bound")
    handles, _ = axes[0].get_legend_handles_labels()
    shared_legend(fig, handles, ncol=4)
    fig.suptitle("How censored is each response?", fontsize=10, y=0.99)
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    paths = save_figure(fig, ctx.output_dir, "figS03_metric_saturation", formats=ctx.formats)
    plt.close(fig)
    return FigureData(
        stem="figS03_metric_saturation",
        title="Metric saturation by platform and survey window",
        paths=paths,
        table=share,
        notes=[
            "Source: analysis/paper_v1/data/metric_saturation.csv.",
            "A response at its bound cannot register a difference, so tolerance-based ties in a "
            "saturated cell say more about the metric than about the platforms.",
            "This is why source recall is reported as co-primary rather than as a supplement.",
        ],
    )


def build_attrition_thresholds(ctx: FigureContext):
    """Where does station attrition reverse the Static-UGV ordering?"""
    table = load_table("attrition_threshold", data_dir=DATA_DIR)
    if table is None:
        return None
    sub = table[(table["platform_a"] == "static") & (table["platform_b"] == "ugv")]
    if sub.empty:
        return None

    durations = ["d1", "d7", "d30"]
    metrics = ["support_richness_recall", "source_recall"]
    fig, axes = plt.subplots(
        len(metrics),
        len(durations),
        figsize=(3.1 * len(durations), 2.7 * len(metrics)),
        sharey="row",
    )
    axes = np.atleast_2d(axes)
    plotted, index = [], 0
    contexts = sorted(sub["factor_context"].unique())
    greys = np.linspace(0.15, 0.7, len(contexts))

    for r, metric in enumerate(metrics):
        for c, duration in enumerate(durations):
            ax = axes[r, c]
            ax.axhspan(-0.02, 0.02, color="0.9", zorder=0)
            ax.axhline(0.0, color="0.35", linewidth=0.8, zorder=1)
            cell = sub[(sub["metric"] == metric) & (sub["factor_duration"] == duration)]
            for k, context in enumerate(contexts):
                series = cell[cell["factor_context"] == context].sort_values(
                    "attrition_rate_per_day"
                )
                if series.empty:
                    continue
                ax.plot(
                    series["attrition_rate_per_day"],
                    series["mean_difference"],
                    marker="o",
                    markersize=2.5,
                    linewidth=1.0,
                    color=str(greys[k]),
                    label=_label(context, "factor_context"),
                )
                for _, row in series.iterrows():
                    plotted.append(
                        {
                            "metric": metric,
                            "factor_duration": duration,
                            "factor_context": context,
                            "attrition_rate_per_day": float(row["attrition_rate_per_day"]),
                            "mean_difference": float(row["mean_difference"]),
                            "n_pairs": int(row["n_pairs"]),
                        }
                    )
            if r == len(metrics) - 1:
                ax.set_xlabel("Daily station-loss probability")
            if c == 0:
                ax.set_ylabel(f"Static − UGV\n{METRIC_LABELS.get(metric, metric)}", fontsize=7)
            if r == 0:
                ax.set_title(_label(duration, "factor_duration"), fontsize=8)
            panel_label(ax, panel_letter(index))
            index += 1

    handles, _ = axes[0, 0].get_legend_handles_labels()
    shared_legend(fig, handles, ncol=2)
    fig.suptitle("Static-station attrition and the Static-UGV ordering", fontsize=10, y=0.99)
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    paths = save_figure(fig, ctx.output_dir, "figS04_attrition_thresholds", formats=ctx.formats)
    plt.close(fig)
    return FigureData(
        stem="figS04_attrition_thresholds",
        title="Static-UGV difference against daily station attrition",
        paths=paths,
        table=pd.DataFrame(plotted),
        notes=[
            "Source: analysis/paper_v1/data/attrition_threshold.csv.",
            "Positive means the static network is ahead; a crossing of zero is a reversal.",
            "The grid was refined adaptively until every located crossover was bracketed to "
            "0.025 or finer; crossings are reported as intervals in Table S7, never as points.",
            "The grey band is the 0.02 tolerance.",
        ],
    )


def build_feasibility_two_part(ctx: FigureContext):
    """Deployability and performance, kept apart."""
    frame = load_table("feasibility_two_part", data_dir=DATA_DIR)
    if frame is None:
        return None
    metric = "source_recall__conditional_mean"
    if metric not in frame.columns:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    plotted = []
    for i, source in enumerate(sorted(frame["source"].unique())):
        ax = axes[i]
        cell = frame[frame["source"] == source]
        for platform in ["static", "uav", "ugv", "ugv_array"]:
            points = cell[cell["factor_platform"] == platform]
            if points.empty:
                continue
            style = platform_style(platform)
            ax.scatter(
                points["p_feasible"],
                points[metric],
                s=26,
                color=style.color,
                marker=style.marker,
                edgecolor="white",
                linewidth=0.5,
                label=style.label,
            )
            for _, row in points.iterrows():
                plotted.append(
                    {
                        "source": source,
                        "factor_platform": platform,
                        "factor_context": row["factor_context"],
                        "factor_duration": row["factor_duration"],
                        "p_feasible": float(row["p_feasible"]),
                        "conditional_mean": float(row[metric]),
                        "n_completed": int(row["n_completed"]),
                    }
                )
        ax.set_xlim(-0.05, 1.05)
        ax.set_xlabel("P(deployable)")
        ax.set_title(
            "Core comparison" if source == "core" else "Terrain and resource stress", fontsize=8
        )
        panel_label(ax, panel_letter(i))
    axes[0].set_ylabel("Source recall given deployment")
    handles, _ = axes[0].get_legend_handles_labels()
    shared_legend(fig, handles, ncol=4)
    fig.suptitle("Deployability against performance, reported separately", fontsize=10, y=0.99)
    fig.tight_layout(rect=(0, 0.09, 1, 0.93))
    paths = save_figure(fig, ctx.output_dir, "figS05_feasibility_two_part", formats=ctx.formats)
    plt.close(fig)
    return FigureData(
        stem="figS05_feasibility_two_part",
        title="P(deployable) against performance conditional on deployment",
        paths=paths,
        table=pd.DataFrame(plotted),
        notes=[
            "Source: analysis/paper_v1/data/feasibility_two_part.csv.",
            "Kept as two quantities rather than combined into one score: a platform that "
            "rarely deploys but performs well when it does is a different proposition from one "
            "that always deploys and performs moderately, and one number cannot say which.",
            "Denominators exclude failed cells: a software defect leaves the denominator, a "
            "platform limitation stays in it.",
        ],
    )


def build_feasibility_pareto(ctx: FigureContext):
    """Which architectures are not dominated on both axes at once?"""
    frame = load_table("pareto_feasibility_performance", data_dir=DATA_DIR)
    if frame is None:
        return None
    cell = frame[frame["metric"] == "source_recall"]
    if cell.empty:
        return None
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    for platform in ["static", "uav", "ugv", "ugv_array"]:
        points = cell[cell["factor_platform"] == platform]
        if points.empty:
            continue
        style = platform_style(platform)
        front = points[points["on_pareto_frontier"]]
        rest = points[~points["on_pareto_frontier"]]
        ax.scatter(
            rest["p_feasible"],
            rest["conditional_mean"],
            s=16,
            color=style.color,
            marker=style.marker,
            alpha=0.28,
            linewidth=0,
        )
        ax.scatter(
            front["p_feasible"],
            front["conditional_mean"],
            s=40,
            color=style.color,
            marker=style.marker,
            edgecolor="0.2",
            linewidth=0.6,
            label=style.label,
        )
    ax.set_xlabel("P(deployable)")
    ax.set_ylabel("Source recall given deployment")
    ax.set_xlim(-0.05, 1.05)
    handles, _ = ax.get_legend_handles_labels()
    shared_legend(fig, handles, ncol=4)
    fig.suptitle("Non-dominated architectures", fontsize=10, y=0.99)
    fig.tight_layout(rect=(0, 0.10, 1, 0.93))
    paths = save_figure(fig, ctx.output_dir, "figS06_feasibility_pareto", formats=ctx.formats)
    plt.close(fig)
    return FigureData(
        stem="figS06_feasibility_pareto",
        title="Pareto front over deployability and performance",
        paths=paths,
        table=cell,
        notes=[
            "Source: analysis/paper_v1/data/pareto_feasibility_performance.csv.",
            "Solid markers are on the frontier for their scenario cell; faded ones are dominated.",
            "Dominance is computed per cell, so a platform can be on the frontier in one "
            "scenario and dominated in another — which is the point.",
        ],
    )


def build_equivalence_sensitivity(ctx: FigureContext):
    """How much does the verdict depend on the tolerance?"""
    frame = load_table("equivalence_threshold", data_dir=DATA_DIR)
    if frame is None:
        return None
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for metric in sorted(frame["metric"].unique()):
        cell = frame[frame["metric"] == metric]
        grouped = cell.groupby("equivalence_threshold").apply(
            lambda d: d["n_equivalent"].sum() / d["n_contrasts"].sum(), include_groups=False
        )
        ax.plot(
            grouped.index, grouped.to_numpy(), marker="o", label=METRIC_LABELS.get(metric, metric)
        )
    ax.axvline(0.02, color="0.4", linestyle=":", linewidth=1.0)
    ax.annotate(
        "Reported tolerance",
        xy=(0.02, ax.get_ylim()[1] * 0.92),
        fontsize=6,
        ha="left",
        xytext=(0.022, ax.get_ylim()[1] * 0.92),
    )
    ax.set_xlabel("Practical-equivalence tolerance")
    ax.set_ylabel("Proportion of contrasts called equivalent")
    handles, _ = ax.get_legend_handles_labels()
    shared_legend(fig, handles, ncol=2)
    fig.suptitle("Sensitivity to the equivalence tolerance", fontsize=10, y=0.99)
    fig.tight_layout(rect=(0, 0.12, 1, 0.93))
    paths = save_figure(fig, ctx.output_dir, "figS07_equivalence_sensitivity", formats=ctx.formats)
    plt.close(fig)
    return FigureData(
        stem="figS07_equivalence_sensitivity",
        title="Proportion of contrasts called equivalent, against the tolerance",
        paths=paths,
        table=frame,
        notes=[
            "Source: analysis/paper_v1/data/equivalence_threshold.csv.",
            "The tolerance is an effect-size band, not a test of statistical equivalence.",
            "A gradual curve means the reported verdicts do not hinge on the exact value; a "
            "step near 0.02 would mean they do.",
        ],
    )


def build_effect_sizes(ctx: FigureContext):
    """The distribution the tolerance is drawn against."""
    frame = load_table("effect_size_distribution", data_dir=DATA_DIR)
    if frame is None:
        return None
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for metric in sorted(frame["metric"].unique()):
        values = np.sort(frame.loc[frame["metric"] == metric, "absolute_difference"].dropna())
        if not len(values):
            continue
        ax.plot(
            values,
            np.arange(1, len(values) + 1) / len(values),
            label=METRIC_LABELS.get(metric, metric),
        )
    for threshold in (0.01, 0.02, 0.05):
        ax.axvline(threshold, color="0.6", linestyle=":", linewidth=0.8)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlabel("Absolute paired difference")
    ax.set_ylabel("Cumulative proportion of contrasts")
    handles, _ = ax.get_legend_handles_labels()
    shared_legend(fig, handles, ncol=2)
    fig.suptitle("Distribution of absolute paired effects", fontsize=10, y=0.99)
    fig.tight_layout(rect=(0, 0.12, 1, 0.93))
    paths = save_figure(fig, ctx.output_dir, "figS08_effect_size_distribution", formats=ctx.formats)
    plt.close(fig)
    return FigureData(
        stem="figS08_effect_size_distribution",
        title="Empirical distribution of paired effects",
        paths=paths,
        table=frame.groupby("metric")["absolute_difference"]
        .quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        .unstack()
        .reset_index(),
        notes=[
            "Source: analysis/paper_v1/data/effect_size_distribution.csv.",
            "Dotted lines mark 0.01, 0.02 and 0.05. Where the curve is steep, small changes in "
            "the tolerance move many contrasts.",
            "Plotted values are the 5/25/50/75/95 quantiles per metric.",
        ],
    )


def build_route_policy(ctx: FigureContext):
    """What habitat-stratified routing costs, on balanced cells only."""
    coverage = load_table("ugv_realized_coverage", data_dir=DATA_DIR)
    if coverage is None:
        return None
    grouped = (
        coverage.groupby(["factor_ugv_policy", "factor_backdrop"])[
            ["waypoints_visited_mean", "n_passes_mean", "distance_m_mean", "n_sorties_mean"]
        ]
        .mean()
        .reset_index()
    )

    fields = [
        ("waypoints_visited_mean", "Sites visited"),
        ("n_passes_mean", "Passes per site"),
        ("distance_m_mean", "Travel distance (m)"),
        ("n_sorties_mean", "Sorties"),
    ]
    fig, axes = plt.subplots(1, len(fields), figsize=(2.6 * len(fields), 3.2))
    policies = ["coverage", "random", "stratified"]
    width = 0.35
    for i, (column, title) in enumerate(fields):
        ax = axes[i]
        for j, backdrop in enumerate(["open_large", "open_small"]):
            values = [
                float(
                    grouped[
                        (grouped["factor_ugv_policy"] == p)
                        & (grouped["factor_backdrop"] == backdrop)
                    ][column].mean()
                )
                for p in policies
            ]
            ax.bar(
                np.arange(len(policies)) + (j - 0.5) * width,
                values,
                width,
                color="0.3" if j == 0 else "0.65",
                label=_label(backdrop, "factor_backdrop"),
            )
        ax.set_xticks(range(len(policies)))
        ax.set_xticklabels(
            [_label(p, "factor_ugv_policy").replace(" routing", "") for p in policies],
            rotation=20,
            ha="right",
            fontsize=6,
        )
        ax.set_title(title, fontsize=7)
        panel_label(ax, panel_letter(i))
    handles, _ = axes[0].get_legend_handles_labels()
    shared_legend(fig, handles, ncol=2)
    fig.suptitle("What each route policy realizes", fontsize=10, y=0.99)
    fig.tight_layout(rect=(0, 0.10, 1, 0.93))
    paths = save_figure(fig, ctx.output_dir, "figS09_ugv_route_policy", formats=ctx.formats)
    plt.close(fig)
    return FigureData(
        stem="figS09_ugv_route_policy",
        title="Realized routing by policy and landscape",
        paths=paths,
        table=grouped,
        notes=[
            "Source: analysis/paper_v1/data/ugv_realized_coverage.csv.",
            "All 324 cells completed, so every group holds all three policies; the comparison "
            "is balanced by construction rather than by filtering.",
            "Habitat-stratified routing interleaves habitat classes, which maximises "
            "inter-waypoint distance by construction. Its cost shows as travel distance, not "
            "as lost coverage.",
        ],
    )


def build_seed_stability(ctx: FigureContext):
    """Would the ordering survive a different draw of worlds?"""
    frame = load_table("seed_stability_agreement", data_dir=DATA_DIR)
    if frame is None:
        return None
    frame = frame.copy()
    frame["agrees"] = frame["preferred_platform_seed1"] == frame["preferred_platform_seed2"]
    grouped = frame.groupby(["metric", "factor_duration"])["agrees"].agg(["mean", "size"])
    grouped = grouped.reset_index()

    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    durations = ["d1", "d7", "d30"]
    metrics = sorted(grouped["metric"].unique())
    width = 0.8 / len(metrics)
    for i, metric in enumerate(metrics):
        cell = grouped[grouped["metric"] == metric].set_index("factor_duration")
        values = [float(cell["mean"].get(d, np.nan)) for d in durations]
        ax.bar(
            np.arange(len(durations)) + (i - len(metrics) / 2 + 0.5) * width,
            values,
            width,
            label=METRIC_LABELS.get(metric, metric),
        )
    ax.axhline(1.0, color="0.4", linewidth=0.8, linestyle=":")
    ax.set_ylim(0, 1.08)
    ax.set_xticks(range(len(durations)))
    ax.set_xticklabels([_label(d, "factor_duration") for d in durations])
    ax.set_ylabel("Contrasts with the same preferred platform")
    handles, _ = ax.get_legend_handles_labels()
    shared_legend(fig, handles, ncol=2)
    fig.suptitle("Agreement of the platform ordering across master seeds", fontsize=10, y=0.99)
    fig.tight_layout(rect=(0, 0.12, 1, 0.93))
    paths = save_figure(fig, ctx.output_dir, "figS10_seed_stability", formats=ctx.formats)
    plt.close(fig)
    return FigureData(
        stem="figS10_seed_stability",
        title="Platform ordering under a second master seed",
        paths=paths,
        table=grouped,
        notes=[
            "Source: analysis/paper_v1/data/seed_stability_agreement.csv.",
            "The bootstrap resamples within one set of latent truths and cannot address this "
            "question: every resample reuses the same worlds. Only a second seed can.",
            "Disagreement concentrates where the paired difference is small, which is where a "
            "different draw of worlds should be able to change the verdict.",
        ],
    )


def build_disturbance_mechanisms(ctx: FigureContext):
    """Acoustic masking against behavioural disturbance, per platform.

    The two mechanisms act on different processes -- masking on the
    observation, behavioural suppression on the latent calling -- and only the
    second is an effect on the ecology. Conflating them attributes a sensing
    cost to the wildlife.
    """
    split = load_table("disturbance_mechanism_split", data_dir=DATA_DIR)
    if split is None:
        return None
    order = ["masking_only", "behaviour_only", "both_mechanisms"]
    platforms = ["static", "uav", "ugv", "ugv_array"]

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6))
    for i, (column, title, logy) in enumerate(
        [
            ("n_detections_mean", "Detections", True),
            ("n_detections_mean_rel_masking_only", "Detections, relative to masking only", False),
            ("source_recall_mean", "Source recall", False),
        ]
    ):
        ax = axes[i]
        for platform in platforms:
            series = split[split[PLATFORM_COL] == platform].set_index("factor_disturbance")
            if series.empty:
                continue
            style = platform_style(platform)
            values = [float(series[column].get(level, np.nan)) for level in order]
            ax.plot(
                range(len(order)),
                values,
                marker=style.marker,
                color=style.color,
                linestyle=style.linestyle,
                label=style.label,
            )
        if logy:
            ax.set_yscale("log")
        if i == 1:
            ax.axhline(1.0, color="0.4", linewidth=0.8, linestyle=":")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(
            [_label(level, "factor_disturbance").replace(" ", "\n") for level in order],
            fontsize=6,
        )
        ax.set_title(title, fontsize=8)
        panel_label(ax, panel_letter(i))

    handles, _ = axes[0].get_legend_handles_labels()
    shared_legend(fig, handles, ncol=4)
    fig.suptitle("Acoustic masking against behavioural disturbance", fontsize=10, y=0.99)
    fig.tight_layout(rect=(0, 0.10, 1, 0.93))
    paths = save_figure(fig, ctx.output_dir, "figS11_disturbance_mechanisms", formats=ctx.formats)
    plt.close(fig)
    return FigureData(
        stem="figS11_disturbance_mechanisms",
        title="Acoustic masking against behavioural disturbance, by platform",
        paths=paths,
        table=split,
        notes=[
            "Source: analysis/paper_v1/data/disturbance_mechanism_split.csv.",
            "The leftmost condition is NOT 'no disturbance'. It is the programme's baseline "
            "with platform self-noise live and behavioural suppression inert at zero "
            "amplitude. Switching disturbance off entirely would also silence the platform's "
            "own noise, which is a different sensing model rather than an undisturbed control.",
            "Panel (b) normalises within platform against that baseline, so the self-noise "
            "cost and the behavioural cost are separately readable.",
            "Static is a negative control: an immobile platform has neither self-noise nor an "
            "approach, and is flat by construction. Movement here would be a defect.",
            "The suppression amplitude (0.7) is an exploratory value, not calibrated against "
            "field data. The ORDERING of the two mechanisms is more robust than their sizes.",
        ],
    )


def build_propagation_robustness(ctx: FigureContext):
    """Does swapping the vegetation-path formulation reorder the platforms?"""
    table = load_table("propagation_robustness", data_dir=DATA_DIR)
    changes = load_table("propagation_preference_changes", data_dir=DATA_DIR)
    if table is None:
        return None
    metric = "source_recall"
    cell = table[(table["metric"] == metric) & (table["factor_propagation"] != "veg0_shared")]
    if cell.empty:
        return None

    contexts = sorted(cell["factor_context"].unique())
    style_by_formulation = {"midpoint": "-", "path-integrated": (0, (4, 1.5))}

    fig, axes = plt.subplots(1, len(contexts), figsize=(2.9 * len(contexts), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    plotted = []
    for i, context in enumerate(contexts):
        ax = axes[i]
        panel = cell[cell["factor_context"] == context]
        for (pa, pb), pair in panel.groupby(["platform_a", "platform_b"]):
            if (pa, pb) != ("static", "ugv"):
                continue
            for formulation, linestyle in style_by_formulation.items():
                series = (
                    pair[pair["path_formulation"] == formulation]
                    .groupby("veg_attenuation_db_per_m")["mean_difference"]
                    .mean()
                )
                if series.empty:
                    continue
                ax.plot(
                    series.index,
                    series.to_numpy(),
                    marker="o",
                    markersize=3,
                    linestyle=linestyle,
                    color=platform_style("static").color,
                    label=f"{formulation}",
                )
                for coefficient, value in series.items():
                    plotted.append(
                        {
                            "factor_context": context,
                            "metric": metric,
                            "path_formulation": formulation,
                            "veg_attenuation_db_per_m": float(coefficient),
                            "static_minus_ugv": float(value),
                        }
                    )
        ax.axhline(0.0, color="0.35", linewidth=0.8)
        ax.axhspan(-0.02, 0.02, color="0.9", zorder=0)
        ax.set_xscale("log")
        ax.set_xlabel("Attenuation (dB/m)")
        ax.set_title(_label(context, "factor_context"), fontsize=7)
        panel_label(ax, panel_letter(i))
    axes[0].set_ylabel("Static − UGV, source recall")

    if changes is not None and len(changes):
        n_changed = int(changes["formulation_changes_preference"].sum())
        fig.text(
            0.5,
            0.045,
            f"Formulation changes the preferred platform in {n_changed} of {len(changes)} "
            f"matched contrasts ({n_changed / len(changes):.1%}), across all metrics.",
            ha="center",
            fontsize=7,
        )

    handles, labels = axes[0].get_legend_handles_labels()
    seen: dict[str, object] = {}
    for handle, label in zip(handles, labels, strict=True):
        seen.setdefault(label, handle)
    shared_legend(fig, list(seen.values()), ncol=2)
    fig.suptitle("Robustness to the vegetation-path formulation", fontsize=10, y=0.99)
    fig.tight_layout(rect=(0, 0.14, 1, 0.93))
    paths = save_figure(fig, ctx.output_dir, "figS12_propagation_robustness", formats=ctx.formats)
    plt.close(fig)
    return FigureData(
        stem="figS12_propagation_robustness",
        title="Platform ordering under the midpoint and path-integrated formulations",
        paths=paths,
        table=pd.DataFrame(plotted),
        notes=[
            "Source: analysis/paper_v1/data/propagation_robustness.csv.",
            "A structural swap, not a coefficient perturbation: both branches carry the SAME "
            "attenuation coefficient and differ only in whether the canopy is evaluated at the "
            "source-receiver midpoint or integrated along the path.",
            "The two are identical by construction on homogeneous canopy and diverge as cover "
            "becomes spatially structured, so agreement here would mean the swap was inert; "
            "quality control asserts they differ at every matched non-zero coefficient.",
            "Zero attenuation is omitted from the panels because the formulations coincide "
            "there and the programme runs it once rather than twice.",
            "The grey band is the 0.02 effect-size tolerance.",
        ],
    )

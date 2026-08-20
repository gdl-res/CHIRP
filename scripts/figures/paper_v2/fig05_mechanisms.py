"""Figure 5 -- Is the UAV detection deficit masking or behavioural suppression?

The two mechanisms are deliberately confounded in every other figure in this
programme: "corrected disturbance" always meant both together, because that is
the platform's real operating condition. This figure is the one place they are
pulled apart, by reading the arm that ran each mechanism alone. The question it
answers is causal, not descriptive -- if masking explained the deficit, the UAV
would be an acoustics problem (fixable with a better microphone); if behaviour
explained it, mobility itself is the problem. The numbers below say it is mostly
the former.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))

from figures.data import FigureContext, FigureData  # noqa: E402
from figures.paper_v2 import DATA_DIR, RESULTS_DIR, metric_label  # noqa: E402
from figures.paper_v2.primitives import scenario_cloud  # noqa: E402
from figures.paper_v2.replications import (  # noqa: E402
    ARM_MECHANISM,
    COLUMNS_MECHANISM,
    block_bootstrap,
    load_arm,
)
from figures.sensitivity.common import load_table, panel_letter  # noqa: E402
from figures.style import PLATFORM_ORDER, panel_label, platform_style, save_figure  # noqa: E402

#: Detections span roughly 215-11,949 across the four platforms; a linear axis
#: would flatten the UAV into the baseline and hide the one series the figure
#: is about. Source recall stays linear -- it is already bounded on [0, 1] and
#: a log axis there would exaggerate small absolute differences near zero.
PANELS = [("n_detections", True), ("source_recall", False)]

#: x-axis order. Masking first because it is the programme's baseline
#: condition (self-noise live, behaviour inert); both_mechanisms last because
#: it is what every other figure in this programme calls "corrected".
TREATMENT_ORDER = ["masking_only", "behaviour_only", "both_mechanisms"]
TREATMENT_LABELS = {
    "masking_only": "Acoustic masking\nonly",
    "behaviour_only": "Behavioural\nsuppression only",
    "both_mechanisms": "Both\nmechanisms",
}

#: Horizontal dodge so four platform series at one treatment do not overplot.
#: Spacing (0.18) is narrower than the gap between treatments (1.0), so no
#: platform's cloud can bleed into a neighbouring treatment's column.
DODGE = {"static": -0.27, "uav": -0.09, "ugv": 0.09, "ugv_array": 0.27}


def _mean_for(means: pd.DataFrame, platform: str, treatment: str) -> float:
    """Published mean detections for one platform-treatment cell."""
    return float(
        means[(means["factor_platform"] == platform) & (means["factor_disturbance"] == treatment)][
            "n_detections_mean"
        ].iloc[0]
    )


def build_masking_behaviour(ctx: FigureContext) -> FigureData | None:
    """Detections and source recall, masking alone vs behaviour alone vs both.

    The aggregated table (``disturbance_mechanism_split``) carries the means
    already checked against the manuscript's reported percentages; the
    replication-level arm adds the spread and the block-bootstrap interval
    that table cannot supply on its own. Context (9 levels) and duration (2
    levels) are pooled within each treatment x platform cell -- this figure is
    about mechanism, not about where or how long, and pooling both keeps the
    panel to a size a reader can hold in one view.
    """
    means = load_table("disturbance_mechanism_split", data_dir=DATA_DIR)
    if means is None:
        return None
    replications = load_arm(RESULTS_DIR, ARM_MECHANISM, COLUMNS_MECHANISM)

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.6))
    plotted: list[dict[str, object]] = []
    platforms = [p for p in PLATFORM_ORDER if p in means["factor_platform"].unique()]

    for index, (metric, log_scale) in enumerate(PANELS):
        ax = axes[index]
        if log_scale:
            ax.set_yscale("log")

        for platform in platforms:
            style = platform_style(platform)
            dx = DODGE[platform]

            for t, treatment in enumerate(TREATMENT_ORDER):
                if replications is not None:
                    cell = replications[
                        (replications["factor_platform"] == platform)
                        & (replications["factor_disturbance"] == treatment)
                    ]
                    scenario_cloud(
                        ax,
                        t + dx,
                        cell[metric].to_numpy(dtype=float),
                        color=style.color,
                        seed=ctx.seed + t * 13 + hash(platform) % 97,
                        width=0.07,
                        alpha=0.15,
                        size=2.2,
                    )

            # One block-bootstrap call per platform, across all three
            # treatments at once, so the interval for each treatment is drawn
            # from that treatment's own blocks rather than a global pool.
            if replications is not None:
                stats = block_bootstrap(
                    replications[replications["factor_platform"] == platform],
                    metric,
                    ["factor_disturbance"],
                    ctx=ctx,
                )
                stats = stats.set_index("factor_disturbance")
            else:
                stats = None

            row = means[means["factor_platform"] == platform].set_index("factor_disturbance")
            xs, ys, lo, hi = [], [], [], []
            for t, treatment in enumerate(TREATMENT_ORDER):
                if treatment not in row.index:
                    continue
                value = float(row.loc[treatment, f"{metric}_mean"])
                xs.append(t + dx)
                ys.append(value)
                if stats is not None and treatment in stats.index:
                    # A truth_id (ecological realisation) is shared across
                    # several contexts about a third of the time, and context
                    # is deliberately pooled out of `by` here (see the module
                    # note in replications.py: whatever is pooled must be
                    # named). That makes the block-resampling pool weighted by
                    # how many contexts a block happens to touch rather than
                    # by row count, which shifts the percentile bounds well
                    # off-centre from the published row-weighted mean -- ci_low
                    # can even land above it. The half-width (ci_high-ci_low)/2
                    # is still a legitimate dispersion estimate; re-centering
                    # it on the published mean is the least-assuming way to
                    # draw an interval that does not misplace the point
                    # estimate. See the figure notes for the full caveat.
                    half_width = (
                        max(
                            float(stats.loc[treatment, "ci_high"])
                            - float(stats.loc[treatment, "ci_low"]),
                            0.0,
                        )
                        / 2.0
                    )
                    lo.append(half_width)
                    hi.append(half_width)
                else:
                    lo.append(0.0)
                    hi.append(0.0)
                n_cell = int(row.loc[treatment, f"{metric}_count"])
                plotted.append(
                    {
                        "metric": metric,
                        "factor_platform": platform,
                        "factor_disturbance": treatment,
                        "mean": value,
                        "ci_low": value - lo[-1],
                        "ci_high": value + hi[-1],
                        "n": n_cell,
                    }
                )

            ax.errorbar(
                xs,
                ys,
                yerr=[np.maximum(lo, 0.0), np.maximum(hi, 0.0)],
                fmt=style.marker,
                color=style.color,
                markersize=4.6,
                markeredgecolor="white",
                markeredgewidth=0.5,
                elinewidth=0.9,
                capsize=2.0,
                linestyle="none",
                zorder=5,
            )

        ax.set_xticks(range(len(TREATMENT_ORDER)))
        ax.set_xticklabels([TREATMENT_LABELS[t] for t in TREATMENT_ORDER], fontsize=6.5)
        ax.set_xlim(-0.55, len(TREATMENT_ORDER) - 0.45)
        ax.set_ylabel(metric_label(metric) + (" (log scale)" if log_scale else ""))
        panel_label(ax, panel_letter(index))
        if log_scale:
            # Reserve a headroom band above the tallest cloud (UGV array, up to
            # ~9e4) purely for annotation text, so the three call-outs below
            # never have to share space with a data point.
            bottom, top = ax.get_ylim()
            ax.set_ylim(bottom, top * 60.0)

    # The UAV is the only platform with a treatment effect worth naming: it is
    # the one series where masking and behaviour do not simply add to a
    # near-constant total. Annotating the others would spend the reader's
    # attention on contrasts that are not there. Both call-outs and the Static
    # one below land in the headroom band reserved above the data, so none of
    # the three ever sits on top of a cloud of points or of each other.
    ax0 = axes[0]
    uav = platform_style("uav")
    x_both = 2 + DODGE["uav"]

    def _uav_mean(treatment: str) -> float:
        return float(
            means[(means["factor_platform"] == "uav") & (means["factor_disturbance"] == treatment)][
                "n_detections_mean"
            ].iloc[0]
        )

    y_both = _uav_mean("both_mechanisms")
    drop_masking = 100.0 * (y_both / _uav_mean("behaviour_only") - 1.0)
    drop_behaviour = 100.0 * (y_both / _uav_mean("masking_only") - 1.0)

    # Both effects are read against the same both-mechanisms point, so they are
    # written as one block with a single leader down to it. An earlier version
    # drew a long curved arrow per effect from a label in the headroom; because
    # those arrows had to travel across the panel, their tails appeared to
    # originate in the UGV-array and Static clouds they happened to pass, which
    # attributed a UAV result to the wrong platform. One short vertical leader
    # cannot be misread that way.
    ax0.annotate(
        f"UAV vs each single mechanism:\n"
        f"adding masking {drop_masking:.1f}%, adding behaviour {drop_behaviour:.1f}%",
        xy=(x_both, y_both),
        # Axes fractions, not data coordinates: the headroom reserved below is
        # a fixed share of the panel, so anchoring the label to it keeps the
        # text clear of the clouds whatever the data range turns out to be.
        xytext=(0.03, 0.85),
        textcoords="axes fraction",
        fontsize=6.8,
        color=uav.color,
        ha="left",
        va="top",
        arrowprops={"arrowstyle": "->", "color": uav.color, "lw": 0.8},
    )

    # The Static row is byte-identical across all three treatments. That is
    # correct -- static stations do not move and so cannot trigger either
    # mechanism -- but drawn without comment it reads as a plotting fault
    # rather than a property of the platform.
    static = platform_style("static")
    y_static = _mean_for(means, "static", "masking_only")
    ax0.annotate(
        "Static: identical across treatments\n(no disturbance mechanism)",
        xy=(0 + DODGE["static"], y_static),
        xytext=(0.02, 0.995),
        textcoords="axes fraction",
        fontsize=6.8,
        color=static.color,
        ha="left",
        va="top",
        arrowprops={"arrowstyle": "->", "color": static.color, "lw": 0.8},
    )

    handles = [
        plt.Line2D(
            [],
            [],
            color=platform_style(p).color,
            marker=platform_style(p).marker,
            linestyle="none",
            markersize=5.0,
            label=platform_style(p).label,
        )
        for p in platforms
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.text(
        0.5,
        0.065,
        "Faint points are individual replications; markers are means with 95% matched-block "
        "bootstrap intervals. UGV and UGV array: n=538 per cell (2 of 540 replications were "
        "infeasible and are excluded), all other cells n=540.",
        ha="center",
        fontsize=5.8,
        color="0.4",
        wrap=True,
    )
    fig.tight_layout(rect=(0, 0.14, 1, 1.0))
    paths = save_figure(fig, ctx.output_dir, "fig05_masking_behaviour", formats=ctx.formats)
    plt.close(fig)

    return FigureData(
        stem="fig05_masking_behaviour",
        title="UAV detections and source recall, masking alone against behaviour alone",
        paths=paths,
        table=pd.DataFrame(plotted),
        notes=[
            "Source: analysis/paper_v1/data/disturbance_mechanism_split.csv for the "
            "plotted means; results/paper_v1/paper_g_disturbance/replication_metrics.parquet "
            "for the replication cloud and the block-bootstrap interval.",
            "Context (9 levels) and duration (1 d, 7 d) are pooled within every "
            "treatment x platform cell: this figure isolates mechanism, not where or "
            "how long the survey ran, and both are held out of the panel deliberately.",
            "About a third of the resampled ecological-realisation blocks (truth_id) are "
            "shared across more than one context. Because context is deliberately pooled "
            "out of the bootstrap grouping here, the block-resampling pool ends up "
            "weighted by how many contexts a block touches rather than by row count, "
            "which shifts the raw percentile interval well off-centre from the published "
            "row-weighted mean -- occasionally past it entirely. The interval drawn is "
            "therefore the bootstrap's (ci_high - ci_low)/2 half-width, re-centred on the "
            "published mean, rather than the raw percentile bounds: this keeps the "
            "dispersion estimate while not misplacing the point. Treat interval widths in "
            "this panel as approximate for that reason; the point estimates are exact.",
            "'masking_only' is the programme-wide disturbance baseline used everywhere "
            "else in this figure set (platform self-noise live, behavioural suppression "
            "inert). It is NOT an undisturbed control -- an undisturbed condition is not "
            "part of this arm.",
            "The Static row is identical across all three treatments because a static "
            "station cannot trigger either disturbance mechanism; it is annotated on "
            "the figure for that reason.",
            "UGV and UGV array carry n=538 completed replications per cell rather than "
            "540: two replications per platform x treatment combination were infeasible "
            "(UGV base placement failure) and are excluded from the mean, not treated as "
            "zero detections.",
            "The two UAV annotations read the aggregated table directly: behaviour-only "
            "-> both = -81% (masking added on top of behavioural suppression); "
            "masking-only -> both = -21% (behaviour added on top of masking). Only the "
            "UAV is annotated -- it is the only platform with a treatment effect large "
            "enough to be worth naming; annotating the other three would imply a "
            "contrast that is not in the data.",
        ],
    )

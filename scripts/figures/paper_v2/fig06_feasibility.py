"""Figure 6 -- Terrain stress and platform deployability, kept apart from
performance conditional on actually being deployed.

A platform that cannot reach its base is not a platform that scored zero: it
never ran a survey at all, and folding that into a performance mean would
silently reward being unable to try. Panel (a) is therefore the probability a
scheduled deployment completes; panel (b) is performance given that it did.
Static and UAV do not have a base-placement step and are feasible throughout,
so this figure is really about when UGV traversability routing fails outright.

The stress arm has six terrain/resource conditions, not four. An earlier draft
of this figure collapsed the "calibrated" and "tight" resource conditions that
share a traversability level into one shared x-position, with the resource
axis pushed into the faint cloud as pooled scatter. That collapse is dropped
here: with only two resource levels per traversability step, pooling them
saved little width and cost the reader the ability to see that UGV
infeasibility tracks traversability almost independently of the resource
condition. Terrain is the axis; the resource condition is pooled within a
position and appears as the spread of the scenario cloud.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))

from paper.labels import LEVEL_LABELS  # noqa: E402

from figures.data import FigureContext, FigureData  # noqa: E402
from figures.paper_v2 import DATA_DIR, RESULTS_DIR, metric_label  # noqa: E402
from figures.paper_v2.primitives import scenario_cloud  # noqa: E402
from figures.paper_v2.replications import (  # noqa: E402
    ARM_STRESS,
    COLUMNS_FEASIBILITY,
    block_bootstrap,
    feasibility_indicator,
    load_arm,
)
from figures.sensitivity.common import load_table, panel_letter  # noqa: E402
from figures.style import PLATFORM_ORDER, panel_label, platform_style, save_figure  # noqa: E402

#: The four terrain positions, ordered by measured UGV feasibility (highest
#: first). The stress arm crosses terrain with a resource condition
#: (calibrated vs tight), but resources move UGV feasibility hardly at all
#: while terrain moves it from 1.00 to 0.02 -- so terrain is the axis and the
#: resource condition is pooled within a position, where it shows up as the
#: spread of the scenario cloud. Collapsing this way also keeps the tick
#: labels short enough to read; drawn as six separate conditions they consumed
#: more of the figure than the panels did.
TERRAIN_GROUPS: list[tuple[str, list[str]]] = [
    ("Accessible", ["stress_large_high_tight"]),
    ("Low access", ["stress_low_calibrated", "stress_low_tight"]),
    ("Extreme", ["stress_extreme_calibrated", "stress_extreme_tight"]),
    ("Extreme +\nshort distances", ["stress_small_extreme"]),
]

#: Raw stress context -> terrain position, derived so the two never drift apart.
TERRAIN_OF: dict[str, str] = {
    context: label for label, members in TERRAIN_GROUPS for context in members
}

DODGE = {"static": -0.27, "uav": -0.09, "ugv": 0.09, "ugv_array": 0.27}


def _context_label(context: str) -> str:
    return LEVEL_LABELS.get("factor_context", {}).get(context, context)


def _platform_offset(platform: str) -> int:
    """A stable per-platform jitter offset.

    Deliberately NOT ``hash(platform)``: CPython salts string hashing per
    interpreter run, so a seed derived from it changes on every rebuild and
    the figure stops being byte-reproducible. Position in the canonical
    platform order is fixed by the style module and does not move.
    """
    order = list(PLATFORM_ORDER)
    return (order.index(platform) if platform in order else len(order)) * 17


def build_deployability(ctx: FigureContext) -> FigureData | None:
    """P(deployable) and conditional source recall across terrain stress.

    Panel (a) reads the full attempted denominator -- infeasible attempts
    count as zero, because inability to deploy is the outcome this panel
    reports, not missing data (``load_arm(..., completed_only=False)`` and
    ``feasibility_indicator`` exist for exactly this). Panel (b) then narrows
    to completed missions only, since source recall is undefined for a survey
    that never ran. Duration (1 d, 7 d) is pooled within every context x
    platform cell: the stress arm was not designed to resolve a duration
    effect on feasibility, and pooling keeps that explicit rather than
    silently averaging over it.
    """
    two_part = load_table("feasibility_two_part", data_dir=DATA_DIR)
    if two_part is None:
        return None
    stress = two_part[two_part["source"] == "stress"]
    if stress.empty:
        return None

    replications = load_arm(RESULTS_DIR, ARM_STRESS, COLUMNS_FEASIBILITY, completed_only=False)
    deployable = feasibility_indicator(replications) if replications is not None else None
    completed = deployable[deployable["status"] == "completed"] if deployable is not None else None

    platforms = [p for p in PLATFORM_ORDER if p in stress["factor_platform"].unique()]
    present = set(stress["factor_context"].unique())
    groups = [(label, [c for c in members if c in present]) for label, members in TERRAIN_GROUPS]
    groups = [(label, members) for label, members in groups if members]

    fig, axes = plt.subplots(1, 2, figsize=(7.3, 4.0))
    plotted: list[dict[str, object]] = []

    panels = [
        ("a", axes[0], "p_feasible", deployable, "deployable", "P(deployable)"),
        (
            "b",
            axes[1],
            "source_recall__conditional_mean",
            completed,
            "source_recall",
            metric_label("source_recall") + " (completed missions only)",
        ),
    ]

    for letter, ax, cell_column, rep_frame, rep_metric, ylabel in panels:
        for platform in platforms:
            style = platform_style(platform)
            dx = DODGE[platform]
            xs, ys, lo, hi = [], [], [], []

            for position, (_, members) in enumerate(groups):
                cell = stress[
                    (stress["factor_platform"] == platform)
                    & (stress["factor_context"].isin(members))
                ]
                # Faint scenario points: one per surveyed duration (1 d, 7 d),
                # each already a mean over that cell's ~50 replications. These
                # are the "scenario cloud" -- individual replication draws
                # would be a strip of 0s and 1s in panel (a) and would not add
                # information a reader could use.
                scenario_cloud(
                    ax,
                    position + dx,
                    cell[cell_column].to_numpy(dtype=float),
                    color=style.color,
                    seed=ctx.seed + position * 11 + _platform_offset(platform),
                    width=0.045,
                    alpha=0.35,
                    size=3.0,
                )
                for _, row in cell.iterrows():
                    plotted.append(
                        {
                            "panel": letter,
                            "level": "cell",
                            "factor_platform": platform,
                            "factor_context": row["factor_context"],
                            "factor_duration": row["factor_duration"],
                            "value": float(row[cell_column]),
                            "n": int(row["n_replications"]),
                        }
                    )

            if rep_frame is not None:
                # Group on the terrain position rather than the raw context,
                # so a position spanning two resource conditions is bootstrapped
                # as the single quantity the panel actually draws.
                grouped_reps = rep_frame[rep_frame["factor_platform"] == platform].assign(
                    terrain=rep_frame["factor_context"].map(TERRAIN_OF)
                )
                stats = block_bootstrap(
                    grouped_reps[grouped_reps["terrain"].notna()],
                    rep_metric,
                    ["terrain"],
                    ctx=ctx,
                ).set_index("terrain")
            else:
                stats = None

            for position, (label, _members) in enumerate(groups):
                if stats is None or label not in stats.index:
                    continue
                row = stats.loc[label]
                value = float(row["mean"])
                xs.append(position + dx)
                ys.append(value)
                lo.append(value - float(row["ci_low"]))
                hi.append(float(row["ci_high"]) - value)
                plotted.append(
                    {
                        "panel": letter,
                        "level": "summary",
                        "factor_platform": platform,
                        "factor_context": label,
                        "factor_duration": "ALL (pooled)",
                        "value": value,
                        "ci_low": float(row["ci_low"]),
                        "ci_high": float(row["ci_high"]),
                        "n": int(row["n"]),
                        "n_blocks": int(row["n_blocks"]),
                    }
                )

            ax.errorbar(
                xs,
                ys,
                yerr=[lo, hi],
                fmt=style.marker,
                color=style.color,
                markersize=4.8,
                markeredgecolor="white",
                markeredgewidth=0.5,
                elinewidth=0.9,
                capsize=2.0,
                linestyle="none",
                zorder=5,
            )

        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([label for label, _ in groups], fontsize=6.8)
        ax.set_xlim(-0.55, len(groups) - 0.45)
        ax.set_ylim(-0.03, 1.05)
        ax.set_ylabel(ylabel)
        panel_label(ax, panel_letter(0 if letter == "a" else 1))

    # UGV feasibility collapses with traversability almost independently of
    # the resource condition (calibrated vs tight): the two "extreme" contexts
    # and the two "low" contexts each land at nearly the same height. That is
    # the reading this ordering exists to make legible.
    axes[0].annotate(
        "UGV / UGV array feasibility falls\nwith traversability, not resources",
        xy=(2.0, 0.22),
        xytext=(0.95, 0.58),
        fontsize=6.5,
        color="0.25",
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "0.35", "lw": 0.8},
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
        0.045,
        "Faint points are per-duration scenario means (1 d, 7 d) pooled in the summary; "
        "markers are means with 95% matched-block bootstrap intervals over the full "
        "attempted denominator (panel a) or over completed missions only (panel b). "
        "Static and UAV have no base-placement step and are feasible throughout.",
        ha="center",
        fontsize=5.8,
        color="0.4",
        wrap=True,
    )
    fig.tight_layout(rect=(0, 0.16, 1, 1.0))
    paths = save_figure(fig, ctx.output_dir, "fig06_deployability", formats=ctx.formats)
    plt.close(fig)

    return FigureData(
        stem="fig06_deployability",
        title="Deployability and conditional performance across terrain stress",
        paths=paths,
        table=pd.DataFrame(plotted),
        notes=[
            "Source: analysis/paper_v1/data/feasibility_two_part.csv (source=stress) for "
            "the per-duration scenario cells; "
            "results/paper_v1/paper_e_feasibility_stress/replication_metrics.parquet for "
            "the block-bootstrap summary.",
            "Panel (a) uses the full attempted denominator, infeasible attempts included "
            "as zero (feasibility_indicator over load_arm(..., completed_only=False)): "
            "inability to deploy is the outcome this panel reports, not missing data. "
            "Panel (b) then restricts to completed missions only, since source recall is "
            "undefined for a survey that never ran.",
            "Duration (1 d, 7 d) is pooled within every context x platform cell; the "
            "stress arm was not designed to resolve a duration effect on feasibility.",
            "The x-axis is the terrain condition, ordered by measured UGV feasibility. "
            "The stress arm crosses terrain with a resource condition (calibrated, tight); "
            "resources move UGV feasibility hardly at all while terrain moves it from 1.00 "
            "to 0.02, so the resource condition is pooled within each position and appears "
            "as the spread of the scenario cloud rather than as its own axis.",
            "Static and UAV have no base-placement step and are feasible in all six "
            "conditions (2430/2430 feasible in the separate, non-stress core arm as "
            "well). UGV and UGV array are feasible in 2358/2430 core-arm replications "
            "(72 infeasible) and fall to 0.20 under extreme traversability and 0.02 under "
            "extreme traversability with short inter-site distances -- the stress arm is "
            "what makes UGV infeasibility a first-order effect rather than a rare event.",
            "The stress arm covers 1- and 7-day survey windows only (not the 30-day "
            "window used elsewhere in this programme).",
            "SURVIVORSHIP: panel (b) conditions on deployment, so it must not be read as "
            "expected performance. Conditional source recall RISES at the most severe "
            "condition precisely because only the 2% of realisations a UGV could complete "
            "are left in the sample, and those are the easy ones. The two panels have to "
            "be read together: a platform that is excellent once deployed and almost never "
            "deployable is not a usable survey design.",
            "At the two most severe conditions, UGV and UGV array complete as few as 1-2 "
            "of 100 scheduled replications; panel (b)'s intervals there are narrow because "
            "the completed sample is small and homogeneous, not because performance is "
            "well determined.",
            "Pareto or non-dominated analysis is deliberately not shown: it is not "
            "introduced in the manuscript's Methods.",
        ],
    )

"""Figure 3 -- survey duration, static attrition, and the platform crossover.

The corrected T2 subset holds the landscape large and low-traversability and
enables static attrition, then varies survey duration. A fixed recorder network
loses stations as the survey lengthens; a redeployable platform does not. This
plots what that does to two headline metrics.

Both budget conditions are kept as facets. Pooling them would average a
constraint that changes each platform's realized effort, which is precisely the
thing the budget factor exists to vary.

Means and intervals are computed from the replication-level data, resampling
`truth_id` blocks so the platforms stay paired within a bootstrap draw. Where a
platform could not be deployed at all, those replications are excluded from the
mean -- they carry no metric value -- and the share excluded is annotated on the
panel, so a curve is never quietly computed over a different denominator.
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
    factor_levels,
    infeasibility_share,
    load_replications,
    manifest_level_value,
    metric_label,
    paired_block_bootstrap,
    platforms_in,
    pretty_level,
)
from figures.style import panel_label, platform_handles, platform_style, save_figure

TIER = "c_t2"
METRICS = ("support_richness_recall", "rare_species_detection_probability")
X_FACTOR = "duration"
FACET_FACTOR = "budget"


def _attrition_note(ctx: FigureContext, frame: pd.DataFrame) -> str:
    """Describe the tested attrition level, sourced from the manifest."""
    levels = factor_levels(frame, "attrition")
    if not levels:
        return "static attrition: not varied in this tier"
    manifest = ctx.repo_root / "configs" / "experiments" / f"corrected_{TIER}.yaml"
    described = []
    for level in levels:
        rate = manifest_level_value(
            manifest, "attrition", level, ("experiment", "static_attrition_rate_per_day")
        )
        described.append(f"{level}" + (f" = {rate:g} d⁻¹" if rate is not None else ""))
    return "static attrition: " + ", ".join(described)


def build(ctx: FigureContext) -> FigureData | None:
    import matplotlib.pyplot as plt

    frame = load_replications(ctx.results_dir, TIER)
    if frame is None:
        return None

    metrics = [m for m in METRICS if m in frame.columns]
    for metric in metrics:
        assert_headline(metric)
    if not metrics:
        return None

    durations = factor_levels(frame, X_FACTOR)
    facets = factor_levels(frame, FACET_FACTOR) or [""]
    platforms = platforms_in(frame)
    x_pos = {d: i for i, d in enumerate(durations)}

    ok = completed(frame)
    infeasible = infeasibility_share(
        frame, [f"factor_{FACET_FACTOR}", f"factor_{X_FACTOR}", PLATFORM_COL]
    )

    n_rows, n_cols = len(metrics), len(facets)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(2.5 * n_cols + 0.9, 2.3 * n_rows + 0.9),
        squeeze=False,
        sharex=True,
    )

    records: list[dict] = []
    letters = "abcdefgh"
    for ri, metric in enumerate(metrics):
        stats = paired_block_bootstrap(
            ok,
            metric,
            [f"factor_{FACET_FACTOR}", f"factor_{X_FACTOR}", PLATFORM_COL],
            n_boot=ctx.n_boot,
            seed=ctx.seed + ri,
        )
        for ci, facet in enumerate(facets):
            ax = axes[ri][ci]
            subset = stats
            if facet:
                subset = stats[stats[f"factor_{FACET_FACTOR}"] == facet]

            for platform in platforms:
                series = subset[subset[PLATFORM_COL] == platform]
                series = series[series[f"factor_{X_FACTOR}"].isin(durations)]
                if series.empty:
                    continue
                series = series.assign(_x=series[f"factor_{X_FACTOR}"].map(x_pos)).sort_values("_x")
                style = platform_style(platform)
                ax.errorbar(
                    series["_x"],
                    series["mean"],
                    yerr=[
                        series["mean"] - series["ci_low"],
                        series["ci_high"] - series["mean"],
                    ],
                    color=style.color,
                    marker=style.marker,
                    linestyle=style.linestyle,
                    markerfacecolor="white" if platform != "static" else style.color,
                    markeredgewidth=1.0,
                    elinewidth=0.8,
                )
                for _, row in series.iterrows():
                    records.append(
                        {
                            "metric": metric,
                            FACET_FACTOR: facet,
                            X_FACTOR: row[f"factor_{X_FACTOR}"],
                            "platform": platform,
                            "mean": row["mean"],
                            "ci_low": row["ci_low"],
                            "ci_high": row["ci_high"],
                            "n": row["n"],
                            "n_blocks": row["n_blocks"],
                        }
                    )

            # Annotate any duration where a platform could not deploy at all.
            if not infeasible.empty:
                bad = infeasible[(infeasible["infeasible_share"] > 0)]
                if facet:
                    bad = bad[bad[f"factor_{FACET_FACTOR}"] == facet]
                notes = []
                for platform, rows in bad.groupby(PLATFORM_COL):
                    shares = rows["infeasible_share"]
                    where = (
                        "all durations"
                        if len(rows) == len(durations)
                        else ", ".join(
                            pretty_level(v) for v in rows[f"factor_{X_FACTOR}"]
                        )
                    )
                    span = (
                        f"{shares.min():.0%}"
                        if np.isclose(shares.min(), shares.max())
                        else f"{shares.min():.0%}–{shares.max():.0%}"
                    )
                    notes.append(
                        f"{platform_style(platform).label} infeasible {span} ({where})"
                    )
                if notes:
                    ax.text(
                        0.98,
                        0.03,
                        "\n".join(notes),
                        transform=ax.transAxes,
                        fontsize=5.5,
                        color="#444444",
                        va="bottom",
                        ha="right",
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75,
                              "pad": 1.5},
                    )

            panel_label(ax, letters[ri * n_cols + ci])
            if ri == 0:
                ax.set_title(pretty_level(facet), fontsize=8)
            if ci == 0:
                ax.set_ylabel(metric_label(metric), fontsize=7.5)
            ax.set_xticks(list(x_pos.values()))
            ax.set_xticklabels([pretty_level(d) for d in durations])
            if ri == n_rows - 1:
                ax.set_xlabel("Survey duration")

    subtitle = _attrition_note(ctx, frame)
    fixed = [
        f"{f}={pretty_level(factor_levels(frame, f)[0])}"
        for f in ("area", "traversability", "community", "sensor")
        if len(factor_levels(frame, f)) == 1
    ]
    fig.text(
        0.5,
        0.045,
        f"{subtitle};  {', '.join(fixed)}",
        ha="center",
        fontsize=6.5,
        color="#444444",
    )
    fig.legend(
        handles=platform_handles(platforms),
        loc="lower center",
        ncol=len(platforms),
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.tight_layout(rect=(0.0, 0.10, 1.0, 1.0))

    paths = save_figure(fig, ctx.output_dir, "fig03_duration_attrition", formats=ctx.formats)
    plt.close(fig)

    table = pd.DataFrame(records)
    crossovers = _describe_crossovers(table)
    notes = [
        f"source: `corrected_{TIER}/replication_metrics.parquet` (replication level, "
        "not the summary values quoted in the report)",
        f"metrics: {', '.join(metrics)}",
        f"budget conditions retained as facets ({', '.join(facets)}); never pooled",
        _attrition_note(ctx, frame),
        f"factors held fixed by the tier: {', '.join(fixed) if fixed else 'none'}",
        "means over completed replications; 95% bootstrap intervals resample "
        "`truth_id` blocks",
        "infeasible replications are excluded from the means and their share is "
        "annotated on the affected panels",
    ]
    notes += crossovers
    return FigureData(
        stem="fig03_duration_attrition",
        title="Survey duration, static attrition, and the platform crossover",
        paths=paths,
        table=table,
        notes=notes,
    )


def _describe_crossovers(table: pd.DataFrame) -> list[str]:
    """State, per metric and facet, where the platform ordering changes.

    Reported from the plotted numbers rather than asserted, and with the
    intervals alongside, so the crossover is not overstated.
    """
    if table.empty:
        return []
    out: list[str] = []
    for (metric, facet), group in table.groupby(["metric", table.columns[1]], dropna=False):
        leaders = (
            group.sort_values("mean", ascending=False)
            .groupby("duration", sort=False)
            .first()["platform"]
            .to_dict()
        )
        if len(set(leaders.values())) > 1:
            path = " → ".join(f"{d}: {p}" for d, p in leaders.items())
            out.append(f"leading platform by duration ({metric}, {facet}): {path}")
    return out

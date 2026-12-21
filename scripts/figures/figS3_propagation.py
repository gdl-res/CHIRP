"""Figure S3 -- robustness of the platform ordering to the vegetation path model.

Two structurally different formulations of vegetation attenuation are available:
cover sampled at the path midpoint, and cover integrated along the path. They
agree exactly on a homogeneous landscape and diverge as canopy becomes spatially
structured, so swapping them tests the *structure* of the propagation model
rather than perturbing a coefficient.

Changes are computed as paired differences on matched `truth_id` blocks, so each
platform is compared against itself observing the same animals. The panel also
states, from the data, whether the preferred platform changes -- a shift in
absolute performance that leaves the ordering intact is a different (and weaker)
claim than a shift that reorders platforms.

The vegetation attenuation coefficient is read from the manifest and printed on
the figure: at zero attenuation the two formulations are identical by
construction, so the coefficient is part of what the figure means.
"""

from __future__ import annotations

import pandas as pd

from figures.data import (
    PLATFORM_COL,
    FigureContext,
    FigureData,
    assert_headline,
    completed,
    factor_levels,
    load_replications,
    manifest_level_value,
    metric_label,
    paired_block_bootstrap,
    platforms_in,
    pretty_level,
)
from figures.style import panel_label, platform_handles, platform_style, save_figure

TIER = "c_propagation"
METRICS = ("support_richness_recall", "rare_species_detection_probability", "n_detections")
X_FACTOR = "propagation"


def _veg_coefficient(ctx: FigureContext, frame: pd.DataFrame) -> str:
    manifest = ctx.repo_root / "configs" / "experiments" / f"corrected_{TIER}.yaml"
    parts = []
    for level in factor_levels(frame, "vegetation") or []:
        value = manifest_level_value(
            manifest, "vegetation", level, ("acoustics", "veg_attenuation_db_per_m")
        )
        if value is not None:
            parts.append(f"{value:g} dB m⁻¹")
    return ", ".join(dict.fromkeys(parts)) if parts else "not recorded in the manifest"


def build(ctx: FigureContext) -> FigureData | None:
    import matplotlib.pyplot as plt

    frame = load_replications(ctx.results_dir, TIER)
    if frame is None:
        return None

    models = factor_levels(frame, X_FACTOR)
    if len(models) < 2:
        return None
    metrics = [m for m in METRICS if m in frame.columns]
    for metric in metrics:
        if metric != "n_detections":
            assert_headline(metric)

    platforms = platforms_in(frame)
    ok = completed(frame)
    reference, alternative = models[0], models[1]

    fig, axes = plt.subplots(
        1, len(metrics), figsize=(2.4 * len(metrics) + 0.8, 2.9), squeeze=False
    )
    records: list[dict] = []
    ordering_notes: list[str] = []

    for idx, metric in enumerate(metrics):
        ax = axes[0][idx]
        stats = paired_block_bootstrap(
            ok,
            metric,
            [f"factor_{X_FACTOR}", PLATFORM_COL],
            n_boot=ctx.n_boot,
            seed=ctx.seed + idx,
        )
        x_pos = {m: i for i, m in enumerate(models)}
        for platform in platforms:
            series = stats[stats[PLATFORM_COL] == platform]
            if series.empty:
                continue
            series = series.assign(_x=series[f"factor_{X_FACTOR}"].map(x_pos)).sort_values("_x")
            style = platform_style(platform)
            ax.errorbar(
                series["_x"],
                series["mean"],
                yerr=[series["mean"] - series["ci_low"], series["ci_high"] - series["mean"]],
                color=style.color,
                marker=style.marker,
                linestyle=style.linestyle,
                markerfacecolor="white" if platform != "static" else style.color,
                elinewidth=0.8,
            )
            for _, row in series.iterrows():
                records.append(
                    {
                        "metric": metric,
                        X_FACTOR: row[f"factor_{X_FACTOR}"],
                        "platform": platform,
                        "mean": row["mean"],
                        "ci_low": row["ci_low"],
                        "ci_high": row["ci_high"],
                        "n": row["n"],
                    }
                )

        # Does the ordering change? Reported from the data, not assumed.
        higher_is_better = metric != "false_absence_rate"
        best = {}
        for model in models:
            sel = stats[stats[f"factor_{X_FACTOR}"] == model]
            if sel.empty:
                continue
            row = sel.loc[sel["mean"].idxmax() if higher_is_better else sel["mean"].idxmin()]
            best[model] = str(row[PLATFORM_COL])
        if len(set(best.values())) == 1 and best:
            verdict = f"preferred platform unchanged ({pretty_level(next(iter(best.values())))})"
        elif best:
            verdict = "preferred platform CHANGES: " + ", ".join(
                f"{pretty_level(m)} → {pretty_level(p)}" for m, p in best.items()
            )
        else:
            verdict = "preferred platform undetermined"
        ordering_notes.append(f"{metric}: {verdict}")
        ax.text(
            0.5,
            1.02,
            verdict,
            transform=ax.transAxes,
            ha="center",
            fontsize=6,
            color="#444444",
        )

        ax.set_xticks(list(x_pos.values()))
        ax.set_xticklabels([pretty_level(m) for m in models], rotation=15, ha="right")
        ax.set_ylabel(metric_label(metric), fontsize=7.5)
        if metric == "n_detections":
            ax.set_yscale("log")
        panel_label(ax, "abcdef"[idx])

    coefficient = _veg_coefficient(ctx, frame)
    fig.text(
        0.5,
        0.055,
        f"vegetation attenuation: {coefficient} "
        "(the two formulations are identical at 0 dB m⁻¹)",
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
    fig.tight_layout(rect=(0.0, 0.11, 1.0, 0.97))
    paths = save_figure(fig, ctx.output_dir, "figS3_propagation", formats=ctx.formats)
    plt.close(fig)

    table = pd.DataFrame(records)
    # Paired per-platform change, computed on matched truths.
    shifts = []
    for platform in platforms:
        sub = ok[ok[PLATFORM_COL] == platform]
        wide = sub.pivot_table(index="truth_id", columns=f"factor_{X_FACTOR}", values=metrics[0])
        if reference in wide.columns and alternative in wide.columns:
            delta = (wide[alternative] - wide[reference]).dropna()
            if not delta.empty:
                shifts.append(
                    f"{platform_style(platform).label}: mean paired change "
                    f"{delta.mean():+.3g} ({metrics[0]}, n={delta.size})"
                )

    notes = [
        f"source: `corrected_{TIER}/replication_metrics.parquet`",
        f"formulations compared: {reference} vs {alternative}",
        f"vegetation attenuation coefficient: {coefficient}",
        "means with 95% `truth_id`-block bootstrap intervals; the paired changes below "
        "compare each platform against itself on the same latent truths",
        *shifts,
        *ordering_notes,
        "n_detections is included as an absolute-scale diagnostic, not as "
        "platform-selection evidence",
    ]
    return FigureData(
        stem="figS3_propagation",
        title="Structural robustness to the vegetation path model",
        paths=paths,
        table=table,
        notes=notes,
    )

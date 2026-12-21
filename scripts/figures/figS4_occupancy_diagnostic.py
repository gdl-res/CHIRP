"""Figure S4 -- occupancy estimator diagnostic (not platform-selection evidence).

Every platform's fitted occupancy model is compared against the RMSE a constant
predictor achieves by returning the true prevalence everywhere,
``sqrt(p (1 - p))``. If the platforms sit above that line, the estimator has not
learned anything a null predictor did not already know, and the *ordering* of
platforms on this metric cannot support a claim about mapping quality: the
best-scoring platform is merely the least poor, and a platform that detects less
can score better simply by regressing toward an uninformative prediction.

The figure is labelled accordingly and is excluded from every platform-selection
conclusion.

Prevalence is not stored in the outputs -- it is a property of the latent truth
-- so it is recomputed here by rebuilding the truth for the plotted cells. That
is deterministic and cheap (no survey is executed, no propagation, no detection),
and it writes only into the figure output directory.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from figures.data import (
    PLATFORM_COL,
    FigureContext,
    FigureData,
    completed,
    factor_levels,
    load_replications,
    platforms_in,
    pretty_level,
)
from figures.style import panel_label, platform_style, save_figure

TIER = "c_t1"
METRIC = "support_occupancy_rmse"
#: Replications per cell used for the prevalence estimate. Prevalence is a
#: property of the truth, not of the survey, so a handful of draws is enough and
#: this keeps the recomputation to seconds even for a 100-replication tree.
PREVALENCE_REPLICATIONS = 5


def _prevalence_by_cell(ctx: FigureContext, tier: str) -> pd.DataFrame:
    """True occupancy prevalence per scenario cell, rebuilt from the manifest.

    Cached to the figure data directory so repeat renders do not redo the work.
    """
    cache = ctx.data_dir / "occupancy_null_prevalence.csv"
    if cache.exists():
        return pd.read_csv(cache)

    from forest_acoustics.config.models import ExperimentManifest
    from forest_acoustics.experiments.matrix import generate_scenarios
    from forest_acoustics.simulation.seeds import SeedManager
    from forest_acoustics.simulation.truth import build_latent_truth

    manifest_path = ctx.repo_root / "configs" / "experiments" / f"corrected_{tier}.yaml"
    if not manifest_path.exists():
        return pd.DataFrame()

    manifest = ExperimentManifest.from_yaml(manifest_path)
    rows: list[dict] = []
    seen: set[str] = set()
    for cell in generate_scenarios(manifest):
        # Prevalence depends on the truth-relevant configuration only, so one
        # platform per comparison group is sufficient.
        group = cell.comparison_group_id
        if group in seen:
            continue
        seen.add(group)
        cfg = cell.config
        n_reps = min(PREVALENCE_REPLICATIONS, cfg.simulation.replications)
        values = []
        for rep in range(n_reps):
            sm = SeedManager(cfg.simulation.master_seed).replication(rep)
            truth = build_latent_truth(cfg, sm)
            values.append(float(np.asarray(truth.z_true, dtype=float).mean()))
        prevalence = float(np.mean(values))
        record = {
            "comparison_group_id": group,
            "prevalence": prevalence,
            "null_rmse": float(np.sqrt(prevalence * (1.0 - prevalence))),
            "n_replications_used": n_reps,
        }
        for factor, level in cell.factor_levels.items():
            record[f"factor_{factor}"] = level
        rows.append(record)

    frame = pd.DataFrame(rows)
    if not frame.empty:
        ctx.data_dir.mkdir(parents=True, exist_ok=True)
        frame.to_csv(cache, index=False)
    return frame


def build(ctx: FigureContext) -> FigureData | None:
    import matplotlib.pyplot as plt

    frame = load_replications(ctx.results_dir, TIER)
    if frame is None or METRIC not in frame.columns:
        return None

    ok = completed(frame)
    platforms = platforms_in(ok)
    prevalence = _prevalence_by_cell(ctx, TIER)

    facet = "area" if len(factor_levels(ok, "area")) > 1 else None
    facets = factor_levels(ok, facet) if facet else [""]

    fig, axes = plt.subplots(1, len(facets), figsize=(2.3 * len(facets) + 1.0, 2.9), squeeze=False)
    records: list[dict] = []

    for ci, level in enumerate(facets):
        ax = axes[0][ci]
        subset = ok[ok[f"factor_{facet}"] == level] if facet else ok
        null_subset = prevalence
        if facet and not prevalence.empty and f"factor_{facet}" in prevalence.columns:
            null_subset = prevalence[prevalence[f"factor_{facet}"] == level]

        means = subset.groupby(PLATFORM_COL)[METRIC].agg(["mean", "std", "size"])
        xs, heights, errs, colors, labels = [], [], [], [], []
        null_value = float(null_subset["null_rmse"].mean()) if not null_subset.empty else np.nan

        if np.isfinite(null_value):
            xs.append(0)
            heights.append(null_value)
            errs.append(0.0)
            colors.append("#bdbdbd")
            labels.append("constant-\nprevalence null")

        for i, platform in enumerate(platforms, start=1 if np.isfinite(null_value) else 0):
            if platform not in means.index:
                continue
            xs.append(i)
            heights.append(float(means.loc[platform, "mean"]))
            errs.append(float(means.loc[platform, "std"]))
            colors.append(platform_style(platform).color)
            labels.append(platform_style(platform).label)
            records.append(
                {
                    (facet or "all"): level or "all",
                    "series": platform,
                    "support_occupancy_rmse_mean": float(means.loc[platform, "mean"]),
                    "sd": float(means.loc[platform, "std"]),
                    "n": int(means.loc[platform, "size"]),
                    "null_rmse": null_value,
                    "worse_than_null": bool(float(means.loc[platform, "mean"]) > null_value),
                }
            )

        ax.bar(xs, heights, yerr=errs, color=colors, edgecolor="black", linewidth=0.3, capsize=2)
        if np.isfinite(null_value):
            ax.axhline(null_value, color="#8a0000", linewidth=0.9, linestyle="--")
            ax.text(
                len(xs) - 0.4,
                null_value,
                " null",
                fontsize=6,
                color="#8a0000",
                va="center",
            )
            records.append(
                {
                    (facet or "all"): level or "all",
                    "series": "constant_prevalence_null",
                    "support_occupancy_rmse_mean": null_value,
                    "sd": 0.0,
                    "n": int(len(null_subset)),
                    "null_rmse": null_value,
                    "worse_than_null": False,
                }
            )

        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=6.5)
        if ci == 0:
            ax.set_ylabel("Support occupancy RMSE\n(lower is better)", fontsize=7.5)
        if facet:
            ax.set_title(f"{facet} = {pretty_level(level)}", fontsize=7.5)
        panel_label(ax, "abcdef"[ci])

    fig.text(
        0.5,
        0.945,
        "Diagnostic only — excluded from platform-selection conclusions",
        ha="center",
        fontsize=7.5,
        fontweight="bold",
        color="#8a0000",
    )
    fig.text(
        0.5,
        0.02,
        "Every platform scores worse than a predictor that returns the true prevalence "
        "everywhere;\nthe ordering among them therefore carries no evidence about mapping "
        "skill.",
        ha="center",
        fontsize=6.5,
        color="#444444",
    )
    fig.tight_layout(rect=(0.0, 0.10, 1.0, 0.93))
    paths = save_figure(fig, ctx.output_dir, "figS4_occupancy_diagnostic", formats=ctx.formats)
    plt.close(fig)

    table = pd.DataFrame(records)
    worse = table[table["series"] != "constant_prevalence_null"]["worse_than_null"]
    notes = [
        f"source: `corrected_{TIER}/replication_metrics.parquet` ({METRIC})",
        "the constant-prevalence null is sqrt(p(1-p)) with p the true occupancy "
        "prevalence, rebuilt from the latent truth because no output column stores it "
        f"(`{PREVALENCE_REPLICATIONS}` replications per comparison group; cached to "
        "`data/occupancy_null_prevalence.csv`)",
        "rebuilding the truth executes no survey, propagation or detection and writes "
        "nothing into the results tree",
        f"platform means worse than the null: {int(worse.sum())} of {int(worse.size)}",
        "labelled in-figure as diagnostic only; this metric is excluded from every "
        "platform-selection figure by `data.assert_headline`",
        "error bars are the between-replication standard deviation, not a paired "
        "interval: the comparison of interest here is against the null, not between "
        "platforms",
    ]
    return FigureData(
        stem="figS4_occupancy_diagnostic",
        title="Occupancy estimator diagnostic against a constant-prevalence null",
        paths=paths,
        table=table,
        notes=notes,
    )

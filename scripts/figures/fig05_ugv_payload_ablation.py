"""Figure 5 -- separating the UGV's dwell advantage from its payload advantage.

The equal-sensor regime substitutes a common reference microphone for every
platform and removes the UGV's payload sensing gain. If the standard UGV and the
array-equipped UGV coincide there, any difference between them under realistic
payloads is attributable to the array and not to mobility; and any advantage the
plain UGV still holds over the static network under equal sensors cannot be
attributed to the array at all.

The coincidence is measured from the matched replications and annotated with the
value found, rather than asserted.

Community and temporal regime are faceted, not averaged: whether a payload
advantage matters depends on whether the guilds are cryptic and whether they call
often, which is the interaction this figure exists to show.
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
    load_replications,
    metric_label,
    paired_block_bootstrap,
    paired_difference,
    platforms_in,
    pretty_level,
)
from figures.style import panel_label, platform_handles, platform_style, save_figure

TIER = "c_t6"
METRICS = ("support_richness_recall", "rare_species_detection_probability")
X_FACTOR = "sensor"
FACET_FACTORS = ("community", "temporal")
#: Drawn prominently; `static` is included as a secondary visual comparator.
FOCUS = ("ugv", "ugv_array")


def _coincidence(frame: pd.DataFrame, metric: str, level: str) -> tuple[float, int]:
    """Largest |UGV - UGV array| difference on matched truths at ``level``."""
    subset = frame[frame[f"factor_{X_FACTOR}"] == level]
    diff = paired_difference(subset, metric, "ugv", "ugv_array")
    if diff.empty:
        return float("nan"), 0
    return float(np.abs(diff).max()), int(diff.size)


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

    sensors = factor_levels(frame, X_FACTOR)
    platforms = [p for p in platforms_in(frame) if p in {*FOCUS, "static"}]
    facet_factors = [f for f in FACET_FACTORS if len(factor_levels(frame, f)) > 1]
    facet_combos = _combos(frame, facet_factors)

    ok = completed(frame)
    x_pos = {s: i for i, s in enumerate(sensors)}

    n_rows, n_cols = len(metrics), max(len(facet_combos), 1)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(1.9 * n_cols + 1.0, 2.3 * n_rows + 1.0),
        squeeze=False,
        sharey="row",
    )

    records: list[dict] = []
    letters = "abcdefghijkl"
    for ri, metric in enumerate(metrics):
        group_cols = [f"factor_{f}" for f in facet_factors] + [f"factor_{X_FACTOR}", PLATFORM_COL]
        stats = paired_block_bootstrap(
            ok, metric, group_cols, n_boot=ctx.n_boot, seed=ctx.seed + ri
        )
        for ci, combo in enumerate(facet_combos):
            ax = axes[ri][ci]
            subset = stats
            for factor, level in combo:
                subset = subset[subset[f"factor_{factor}"] == level]

            for platform in platforms:
                series = subset[subset[PLATFORM_COL] == platform]
                if series.empty:
                    continue
                series = series.assign(_x=series[f"factor_{X_FACTOR}"].map(x_pos)).sort_values("_x")
                style = platform_style(platform)
                secondary = platform == "static"
                ax.errorbar(
                    series["_x"] + (0.04 if platform == "ugv_array" else 0.0),
                    series["mean"],
                    yerr=[
                        series["mean"] - series["ci_low"],
                        series["ci_high"] - series["mean"],
                    ],
                    color=style.color,
                    marker=style.marker,
                    linestyle=style.linestyle,
                    linewidth=0.9 if secondary else 1.4,
                    alpha=0.55 if secondary else 1.0,
                    markerfacecolor="white" if platform == "ugv_array" else style.color,
                    markeredgewidth=1.0,
                    elinewidth=0.8,
                )
                for _, row in series.iterrows():
                    records.append(
                        {
                            "metric": metric,
                            **{f: level for f, level in combo},
                            X_FACTOR: row[f"factor_{X_FACTOR}"],
                            "platform": platform,
                            "mean": row["mean"],
                            "ci_low": row["ci_low"],
                            "ci_high": row["ci_high"],
                            "n": row["n"],
                        }
                    )

            panel_label(ax, letters[ri * n_cols + ci])
            if ri == 0:
                ax.set_title(", ".join(pretty_level(level) for _, level in combo), fontsize=7.5)
            if ci == 0:
                ax.set_ylabel(metric_label(metric), fontsize=7.5)
            ax.set_xticks(list(x_pos.values()))
            ax.set_xticklabels([f"{pretty_level(s)}\nsensors" for s in sensors])
            ax.set_xlim(-0.35, len(sensors) - 0.65)
            if ri == n_rows - 1:
                ax.set_xlabel("Sensor regime", fontsize=7.5)

    # Runtime check of the equal-sensor coincidence, quoted with what was found.
    coincidence_notes: list[str] = []
    equal_level = "equal" if "equal" in sensors else (sensors[0] if sensors else None)
    for metric in metrics:
        if equal_level is None:
            continue
        max_abs, n_blocks = _coincidence(ok, metric, equal_level)
        if n_blocks:
            verdict = "identical" if max_abs == 0.0 else f"max |Δ| = {max_abs:.3g}"
            coincidence_notes.append(
                f"{metric_label(metric)} under {equal_level} sensors: UGV vs UGV array "
                f"{verdict} across {n_blocks} matched replications"
            )

    if coincidence_notes and all("identical" in n for n in coincidence_notes):
        fig.text(
            0.5,
            0.055,
            "Under equal sensors the UGV and UGV array are identical on every matched "
            "replication: their divergence under payload sensing is the array, not mobility.",
            ha="center",
            fontsize=6.5,
            color="#444444",
        )

    fig.legend(
        handles=platform_handles(platforms),
        loc="lower center",
        ncol=len(platforms),
        bbox_to_anchor=(0.5, -0.005),
    )
    fig.tight_layout(rect=(0.0, 0.10, 1.0, 1.0))
    paths = save_figure(fig, ctx.output_dir, "fig05_ugv_payload_ablation", formats=ctx.formats)
    plt.close(fig)

    table = pd.DataFrame(records)
    notes = [
        f"source: `corrected_{TIER}/replication_metrics.parquet`",
        f"metrics: {', '.join(metrics)}; x-axis: sensor regime ({', '.join(sensors)})",
        f"faceted by {', '.join(facet_factors) or 'nothing (single level)'} — not averaged, "
        "because the value of a payload advantage depends on both",
        "series: UGV and UGV array drawn prominently; static shown as a lighter "
        "secondary comparator",
        "means over completed replications; 95% `truth_id`-block bootstrap intervals",
        *coincidence_notes,
    ]
    return FigureData(
        stem="fig05_ugv_payload_ablation",
        title="UGV dwell versus payload: sensor-regime ablation",
        paths=paths,
        table=table,
        notes=notes,
    )


def _combos(frame: pd.DataFrame, factors: list[str]) -> list[tuple[tuple[str, str], ...]]:
    from itertools import product

    if not factors:
        return [()]
    levels = [factor_levels(frame, f) for f in factors]
    return [tuple(zip(factors, combo, strict=True)) for combo in product(*levels)]

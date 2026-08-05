"""Analysis-1 figures: UAV noise/dwell, UGV dwell/payload, static effort.

All three answer the same question in the same visual grammar — how far must a
mechanism move before the preferred platform changes — so they share a layout:
the swept parameters on the axes, the paired difference against the nominal
comparator in a diverging fill, and the preference boundary drawn as a contour
rather than left to the reader's eye.

Contexts are faceted, never averaged. `support_richness_recall` saturates at 1.0
in easy configurations, so pooling an easy context with a hard one would let a
ceiling effect read as robustness — the specific failure this programme exists
to detect.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))

from sensitivity import design  # noqa: E402

from figures.data import FigureContext, FigureData, assert_headline  # noqa: E402
from figures.sensitivity.common import (  # noqa: E402
    diverging_cmap,
    load_table,
    metric_label,
    panel_letter,
    pivot_grid,
    platform_style,
    require_denominator,
    signed_for_display,
)
from figures.style import panel_label, save_figure, shared_legend  # noqa: E402

#: The metric the boundary figures lead with. The others are emitted as
#: extended panels rather than averaged into this one.
PRIMARY_METRIC = "support_richness_recall"

DENOMINATORS = ["n_pairs", "n_a", "n_b"]


def _uav_axis_values() -> tuple[dict[str, float], dict[str, float]]:
    noise = {
        design.level_name("noise", offset): offset
        for offset in design.UAV_NOISE_OFFSETS_DB
    }
    dwell = {
        design.level_name("dwell", m): design.UAV_NOMINAL_DWELL_S * m
        for m in design.DWELL_MULTIPLIERS
    }
    return noise, dwell


def _ugv_axis_values() -> tuple[dict[str, float], dict[str, float]]:
    dwell = {
        design.level_name("dwell", m): design.UGV_NOMINAL_DWELL_S * m
        for m in design.DWELL_MULTIPLIERS
    }
    payload = {
        design.level_name("payload", w): w for w in design.PAYLOAD_WEIGHTS
    }
    return dwell, payload


def _heatmap_figure(
    ctx: FigureContext,
    table: pd.DataFrame,
    *,
    stem: str,
    title: str,
    row_factor: str,
    column_factor: str,
    row_values: dict[str, float],
    column_values: dict[str, float],
    row_label: str,
    column_label: str,
    swept_platform: str,
    comparator: str,
    metric: str,
    notes: list[str],
) -> FigureData | None:
    """Paired difference across two swept parameters, one panel per context."""
    import matplotlib.pyplot as plt

    assert_headline(metric)

    subset = table[
        (table["metric"] == metric)
        & (
            ((table["platform_a"] == swept_platform) & (table["platform_b"] == comparator))
            | ((table["platform_a"] == comparator) & (table["platform_b"] == swept_platform))
        )
    ].copy()
    if subset.empty:
        return None
    subset = require_denominator(subset, DENOMINATORS)
    if subset.empty:
        return None

    # Orient every row as (swept platform) minus (comparator), so one colourbar
    # direction means one thing everywhere.
    flip = subset["platform_a"] == comparator
    subset["display_difference"] = signed_for_display(subset) * np.where(flip, -1.0, 1.0)

    contexts = [c for c in design.CTX_A9 if c in set(subset["factor_context"])]
    attenuations = sorted(subset["factor_attenuation"].unique())
    if not contexts or not attenuations:
        return None

    n_rows, n_cols = len(attenuations), len(contexts)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(1.45 * n_cols + 1.9, 2.35 * n_rows + 1.0),
        squeeze=False, layout="constrained",
    )

    limit = float(np.nanmax(np.abs(subset["display_difference"]))) or 1.0
    cmap = diverging_cmap()
    rows_out: list[dict[str, Any]] = []
    mesh = None

    for r, attenuation in enumerate(attenuations):
        for c, context in enumerate(contexts):
            ax = axes[r][c]
            cell = subset[
                (subset["factor_attenuation"] == attenuation)
                & (subset["factor_context"] == context)
            ]
            grid = pivot_grid(
                cell, index=row_factor, columns=column_factor, values="display_difference"
            )
            grid = grid.reindex(
                index=sorted(grid.index, key=lambda k: row_values.get(k, np.inf)),
                columns=sorted(grid.columns, key=lambda k: column_values.get(k, np.inf)),
            )
            mesh = ax.imshow(
                grid.to_numpy(dtype=float),
                cmap=cmap, vmin=-limit, vmax=limit, aspect="auto", origin="lower",
            )

            # The preference boundary: where the paired difference crosses zero.
            values = grid.to_numpy(dtype=float)
            if np.isfinite(values).sum() > 3 and np.nanmin(values) < 0 < np.nanmax(values):
                ax.contour(
                    np.ma.masked_invalid(values), levels=[0.0],
                    colors="#1a1a1a", linewidths=1.2,
                )

            ax.set_xticks(range(len(grid.columns)))
            ax.set_xticklabels(
                [f"{column_values.get(k, float('nan')):g}" for k in grid.columns], fontsize=6
            )
            ax.set_yticks(range(len(grid.index)))
            ax.set_yticklabels(
                [f"{row_values.get(k, float('nan')):g}" for k in grid.index], fontsize=6
            )
            if r == 0:
                ax.set_title(str(context).replace("_", " "), fontsize=6)
            if c == 0:
                ax.set_ylabel(f"{row_label}\n(attenuation: {attenuation})", fontsize=6)
            if r == n_rows - 1:
                ax.set_xlabel(column_label, fontsize=6)
            panel_label(ax, panel_letter(r * n_cols + c), x=-0.18, y=1.02)

            for _, row in cell.iterrows():
                rows_out.append(
                    {
                        "factor_context": context,
                        "factor_attenuation": attenuation,
                        row_factor: row[row_factor],
                        column_factor: row[column_factor],
                        "metric": metric,
                        "difference_swept_minus_comparator": row["display_difference"],
                        "ci_low": row["ci_low"],
                        "ci_high": row["ci_high"],
                        "n_pairs": row["n_pairs"],
                        "preferred_platform": row["preferred_platform"],
                        "equivalence_threshold": row["equivalence_threshold"],
                    }
                )

    crossed = bool(
        (subset["display_difference"] > 0).any() and (subset["display_difference"] < 0).any()
    )
    if mesh is not None:
        bar = fig.colorbar(mesh, ax=axes, shrink=0.75, pad=0.015)
        bar.set_label(
            f"{metric_label(metric)}:\n"
            f"{platform_style(swept_platform).label} minus "
            f"{platform_style(comparator).label}",
            fontsize=6,
        )
        bar.ax.tick_params(labelsize=6)

    fig.suptitle(title, fontsize=8)
    paths = save_figure(fig, ctx.output_dir, stem, formats=ctx.formats)
    plt.close(fig)

    return FigureData(
        stem=stem,
        title=title,
        paths=paths,
        table=pd.DataFrame(rows_out),
        notes=[
            *notes,
            f"Metric: {metric_label(metric)}. Where the paired difference changes "
            "sign a contour marks the preference boundary; "
            + (
                "such a boundary exists in this grid."
                if crossed
                else "NO boundary exists anywhere in this grid -- the sign never "
                "changes, so the preferred platform is the same at every tested "
                "setting. The colour scale is kept symmetric about zero so that "
                "this is visible rather than inferred."
            ),
            "Panel titles are context names; their definitions are in "
            "analysis/platform_sensitivity_v1/analysis_plan.md section 3.1.",
            "Cells are not individually labelled: at 24 cells per panel across "
            "18 panels the labels collide and add nothing the colour and the "
            "boundary contour do not already carry. Every plotted value, with "
            "its bootstrap interval and denominator, is in the emitted CSV.",
            "Contexts and attenuation levels are faceted, never pooled: "
            "support richness recall saturates in easy contexts, so averaging "
            "them with hard ones would let a ceiling effect read as robustness.",
            "Colour encodes polarity (a signed difference) with a neutral "
            "midpoint, deliberately not the categorical platform hues.",
        ],
    )


def build_uav_noise_dwell(ctx: FigureContext) -> FigureData | None:
    table = load_table("sensitivity_uav_noise_dwell")
    if table is None:
        return None
    noise_values, dwell_values = _uav_axis_values()
    return _heatmap_figure(
        ctx, table,
        stem="fig_sensitivity_uav_noise_dwell",
        title="UAV platform noise and recording dwell against the static network",
        row_factor="factor_uav_noise",
        column_factor="factor_uav_dwell",
        row_values=noise_values,
        column_values=dwell_values,
        row_label="UAV self-noise offset (dB)",
        column_label="UAV dwell (s)",
        swept_platform="uav",
        comparator="static",
        metric=PRIMARY_METRIC,
        notes=[
            "Source: analysis/platform_sensitivity_v1/data/sensitivity_uav_noise_dwell.csv.",
            "The noise offset moves all three mode-dependent self-noise values "
            "together; recording is in hover mode, so the hover value sets the "
            "recording noise floor.",
        ],
    )


def build_ugv_dwell_payload(ctx: FigureContext) -> FigureData | None:
    table = load_table("sensitivity_ugv_dwell_payload")
    if table is None:
        return None
    dwell_values, payload_values = _ugv_axis_values()
    return _heatmap_figure(
        ctx, table,
        stem="fig_sensitivity_ugv_dwell_payload",
        title="UGV recording dwell and payload sensor advantage against the static network",
        row_factor="factor_ugv_dwell",
        column_factor="factor_ugv_payload",
        row_values=dwell_values,
        column_values=payload_values,
        row_label="UGV dwell (s)",
        column_label="Payload interpolation weight",
        swept_platform="ugv",
        comparator="static",
        metric=PRIMARY_METRIC,
        notes=[
            "Source: analysis/platform_sensitivity_v1/data/sensitivity_ugv_dwell_payload.csv.",
            "Payload weight 0 is an equal-quality single microphone on the UGV's "
            "own mast; 1 reproduces the nominal payload-realistic array exactly; "
            "1.5 extrapolates the same advantage. Payload mass is held fixed so "
            "the sensing mechanism is not confounded with mobility cost.",
            "Microphone count is a gate on the array gain in this model, not "
            "modelled array physics.",
        ],
    )


def build_static_effort(ctx: FigureContext) -> FigureData | None:
    """Platform outcomes against realized static station count, both placements.

    Plotted against the *realized* count, because under a capped budget the
    effort scan can pull a raised request back down; the requested multiplier
    would misreport what was actually deployed.

    Placement is a facet row, not a line style, because it is not a nuisance
    detail: with a grid, station count and array geometry are one factor (16
    stations is a 4x4 lattice, 20 is 4x5), and the two arms only mean something
    read side by side.
    """
    import matplotlib.pyplot as plt

    arms = [
        ("grid", load_table("sensitivity_static_effort"), "factor_static_effort"),
        ("random", load_table("sensitivity_static_effort_random"),
         "factor_static_effort_random"),
    ]
    arms = [(name, table, column) for name, table, column in arms if table is not None]
    if not arms:
        return None
    assert_headline(PRIMARY_METRIC)

    effort = {
        design.level_name("effort", m): round(design.STATIC_NOMINAL_STATIONS * m)
        for m in design.STATIC_EFFORT_MULTIPLIERS
    }

    prepared = []
    for name, table, column in arms:
        subset = table[
            (table["metric"] == PRIMARY_METRIC) & (table["platform_a"] == "static")
        ].copy()
        subset = require_denominator(subset, DENOMINATORS)
        if subset.empty:
            continue
        subset["stations"] = subset[column].map(effort)
        subset["placement"] = name
        prepared.append(subset)
    if not prepared:
        return None
    combined = pd.concat(prepared, ignore_index=True)

    contexts = [c for c in design.CTX_A9 if c in set(combined["factor_context"])]
    rows = [
        (attenuation, placement)
        for attenuation in sorted(combined["factor_attenuation"].unique())
        for placement in sorted(combined["placement"].unique())
    ]
    n_rows, n_cols = len(rows), len(contexts)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(1.6 * n_cols + 1.0, 1.9 * n_rows + 1.2),
        squeeze=False, sharey=True, sharex=True,
    )

    comparators: set[str] = set()
    for r, (attenuation, placement) in enumerate(rows):
        for c, context in enumerate(contexts):
            ax = axes[r][c]
            cell = combined[
                (combined["factor_attenuation"] == attenuation)
                & (combined["placement"] == placement)
                & (combined["factor_context"] == context)
            ]
            for comparator, series in cell.groupby("platform_b"):
                comparators.add(str(comparator))
                ordered = series.sort_values("stations")
                style = platform_style(str(comparator))
                ax.plot(
                    ordered["stations"], ordered["mean_difference"],
                    color=style.color, marker=style.marker, linestyle=style.linestyle,
                    markersize=3, linewidth=1.3, label=style.label,
                )
                ax.fill_between(
                    ordered["stations"], ordered["ci_low"], ordered["ci_high"],
                    color=style.color, alpha=0.15, linewidth=0,
                )
            ax.axhline(0.0, color="#1a1a1a", linewidth=0.8)
            ax.tick_params(labelsize=6)
            if r == 0:
                ax.set_title(str(context).replace("_", " "), fontsize=6)
            if c == 0:
                ax.set_ylabel(
                    f"Static minus mobile\n{placement} placement\n"
                    f"(attenuation: {attenuation})",
                    fontsize=5.5,
                )
            if r == n_rows - 1:
                ax.set_xlabel("Realized stations", fontsize=6)
            panel_label(ax, panel_letter(r * n_cols + c), x=-0.14, y=1.04)

    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [0], [0], color=platform_style(p).color, marker=platform_style(p).marker,
            linestyle=platform_style(p).linestyle, markersize=4,
            label=f"vs {platform_style(p).label}",
        )
        for p in ("uav", "ugv", "ugv_array")
        if p in comparators
    ]
    shared_legend(fig, handles, ncol=len(handles) or 1)
    fig.suptitle(
        "Static station effort against the mobile alternatives", fontsize=8, y=0.995
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.95))
    paths = save_figure(fig, ctx.output_dir, "fig_sensitivity_static_effort", formats=ctx.formats)
    plt.close(fig)

    keep = [
        "placement", "factor_context", "factor_attenuation", "stations",
        "metric", "platform_a", "platform_b", "mean_difference", "ci_low", "ci_high",
        "n_pairs", "mean_a", "n_a", "mean_b", "n_b",
        "preferred_platform", "equivalence_threshold",
    ]
    return FigureData(
        stem="fig_sensitivity_static_effort",
        title="Static station effort against the mobile alternatives",
        paths=paths,
        table=combined[[c for c in keep if c in combined.columns]],
        notes=[
            "Sources: sensitivity_static_effort.csv and "
            "sensitivity_static_effort_random.csv.",
            "The x axis is the REALIZED station count, not the requested "
            "multiplier: under a capped budget the effort scan can reduce a "
            "raised request, so levels can collapse onto one count.",
            "Placement is faceted because under grid placement station count "
            "and array geometry are a single factor -- 16 stations is a 4x4 "
            "lattice, 20 is 4x5, 24 is 5x5 less one -- and those lattices "
            "sample a spatially correlated landscape differently. The response "
            "to grid effort is not even monotone: in the cryptic hard context "
            "a 16-station grid reaches 11 of 12 guilds in some replications "
            "while a 20-station grid never exceeds 9. The random arm removes "
            "that confound at the cost of placement variance; neither arm "
            "alone supports a claim about effort.",
            "Positive values favour the static network. Bands are 95% "
            "percentile bootstrap intervals over matched truth blocks.",
            f"Metric: {metric_label(PRIMARY_METRIC)}.",
            "Panel titles are context names; definitions are in "
            "analysis/platform_sensitivity_v1/analysis_plan.md section 3.1.",
        ],
    )

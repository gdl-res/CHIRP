"""Figure S2 -- how the corrected model moves the preferred platform.

A transition heatmap per metric: rows are the platform the legacy model
preferred, columns the corrected outcome, including an explicit
practical-equivalence column. Cells carry counts and the row percentage, so a
transition can be read as "of the cells legacy gave to static, this share moved".

Metrics are kept separate rather than pooled: they are different responses with
different orientations, and a transition that is common for one need not be for
another.

Two constraints are visible in the figure itself. Only a subset of the permitted
headline metrics exists in the legacy outputs at all, so metrics without a legacy
counterpart are named in a footnote instead of being silently dropped. And
occupancy-map transitions are shown in a separately labelled diagnostic panel:
every platform's occupancy estimator scores worse than a constant-prevalence
null (Figure S4), so a change of occupancy winner is not evidence about mapping
skill.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from figures.data import (
    HEADLINE_METRICS,
    FigureContext,
    FigureData,
    discover_tiers,
    load_comparison,
    metric_label,
    pretty_level,
)
from figures.style import TIE_COLOR, panel_label, platform_style, save_figure

#: Shown in its own panel, labelled, never with the headline metrics.
DIAGNOSTIC_METRIC = "occupancy_map_rmse"
TIE_LABEL = "tie"


def _transitions(frame: pd.DataFrame, metric: str) -> tuple[pd.DataFrame, list[str], list[str]]:
    subset = frame[(frame["metric"] == metric) & frame["legacy_winner"].notna()].copy()
    if subset.empty:
        return pd.DataFrame(), [], []
    subset["corrected_outcome"] = np.where(
        subset["practically_equivalent"].to_numpy(dtype=bool),
        TIE_LABEL,
        subset["corrected_winner"].astype(str),
    )
    rows = sorted(subset["legacy_winner"].astype(str).unique())
    outcomes = set(subset["corrected_outcome"])
    cols = [c for c in ("static", "uav", "ugv", "ugv_array") if c in outcomes]
    cols += sorted(
        c for c in subset["corrected_outcome"].unique() if c not in cols and c != TIE_LABEL
    )
    if TIE_LABEL in set(subset["corrected_outcome"]):
        cols.append(TIE_LABEL)
    matrix = (
        subset.groupby(["legacy_winner", "corrected_outcome"]).size().unstack(fill_value=0)
    )
    matrix = matrix.reindex(index=rows, columns=cols, fill_value=0)
    return matrix, rows, cols


def _draw(ax, matrix: pd.DataFrame, rows: list[str], cols: list[str], title: str) -> None:
    counts = matrix.to_numpy(dtype=float)
    row_totals = counts.sum(axis=1, keepdims=True)
    shares = np.divide(counts, np.maximum(row_totals, 1.0))

    ax.imshow(shares, cmap="Greys", vmin=0.0, vmax=1.0, aspect="auto")
    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            if counts[i, j] == 0:
                continue
            ax.text(
                j,
                i,
                f"{int(counts[i, j])}\n{shares[i, j]:.0%}",
                ha="center",
                va="center",
                fontsize=6,
                color="white" if shares[i, j] > 0.55 else "#222222",
            )
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(
        [pretty_level(c) if c != TIE_LABEL else "tie" for c in cols], fontsize=6.5, rotation=30,
        ha="right",
    )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([pretty_level(r) for r in rows], fontsize=6.5)
    ax.set_title(title, fontsize=7.5)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Colour-key the axis labels to the platform palette so the matrix ties into
    # the rest of the figure set without needing another legend.
    for label, name in zip(ax.get_xticklabels(), cols, strict=True):
        label.set_color(TIE_COLOR if name == TIE_LABEL else platform_style(name).color)
    for label, name in zip(ax.get_yticklabels(), rows, strict=True):
        label.set_color(platform_style(name).color)


def build(ctx: FigureContext) -> FigureData | None:
    import matplotlib.pyplot as plt

    tiers = [t for t in discover_tiers(ctx.results_dir) if t.startswith("c_")]
    frames = []
    for tier in tiers:
        comparison = load_comparison(ctx.results_dir, tier)
        if comparison is not None:
            frames.append(comparison.assign(tier=tier))
    if not frames:
        return None
    pooled = pd.concat(frames, ignore_index=True)

    with_legacy = set(pooled[pooled["legacy_winner"].notna()]["metric"])
    headline = [m for m in sorted(HEADLINE_METRICS & with_legacy)]
    missing = sorted(
        m
        for m in HEADLINE_METRICS & set(pooled["metric"])
        if m not in with_legacy and not m.startswith(("ground_", "understory_", "mid_", "high_"))
    )
    panels = [(m, False) for m in headline]
    if DIAGNOSTIC_METRIC in with_legacy:
        panels.append((DIAGNOSTIC_METRIC, True))
    if not panels:
        return None

    fig, axes = plt.subplots(
        1, len(panels), figsize=(2.3 * len(panels) + 0.8, 3.1), squeeze=False
    )
    records: list[dict] = []
    for idx, (metric, diagnostic) in enumerate(panels):
        ax = axes[0][idx]
        matrix, rows, cols = _transitions(pooled, metric)
        if matrix.empty:
            ax.axis("off")
            continue
        _draw(ax, matrix, rows, cols, metric_label(metric))
        panel_label(ax, "abcdefgh"[idx], x=-0.18)
        if idx == 0:
            ax.set_ylabel("Legacy preferred platform", fontsize=7.5)
        ax.set_xlabel("Corrected outcome", fontsize=7.5)
        if diagnostic:
            ax.text(
                0.5,
                1.16,
                "diagnostic only — not platform-selection evidence",
                transform=ax.transAxes,
                ha="center",
                fontsize=6,
                color="#8a0000",
            )
        for legacy in matrix.index:
            for corrected in matrix.columns:
                records.append(
                    {
                        "metric": metric,
                        "diagnostic_only": diagnostic,
                        "legacy_winner": legacy,
                        "corrected_outcome": corrected,
                        "n_cells": int(matrix.loc[legacy, corrected]),
                        "row_share": float(
                            matrix.loc[legacy, corrected] / max(matrix.loc[legacy].sum(), 1)
                        ),
                    }
                )

    footnote = "cell text: number of scenario cells, and share of that legacy row"
    if missing:
        footnote += (
            f"   |   no legacy counterpart (not shown): {', '.join(missing)}"
        )
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.93))
    fig.text(0.5, 0.005, footnote, ha="center", fontsize=6, color="#444444")
    paths = save_figure(fig, ctx.output_dir, "figS2_winner_transitions", formats=ctx.formats)
    plt.close(fig)

    table = pd.DataFrame(records)
    changed = table[
        (~table["diagnostic_only"])
        & (table["legacy_winner"] != table["corrected_outcome"])
        & (table["corrected_outcome"] != TIE_LABEL)
    ]["n_cells"].sum()
    total = table[~table["diagnostic_only"]]["n_cells"].sum()
    notes = [
        f"source: `analysis/{{{','.join(tiers)}}}_comparison.parquet`, pooled across "
        "Stage-C subsets (tier composition listed here; the transition itself is a "
        "model effect measured at matched factor settings within each tier)",
        f"headline metrics with a legacy counterpart: {', '.join(headline) or 'none'}",
        f"headline metrics with no legacy counterpart, therefore not shown: "
        f"{', '.join(missing) or 'none'}",
        "the corrected axis includes an explicit practical-equivalence (tie) column",
        f"{DIAGNOSTIC_METRIC} is drawn in its own panel and labelled diagnostic only",
        f"headline cells whose preferred platform changed: {int(changed)} of {int(total)}",
    ]
    return FigureData(
        stem="figS2_winner_transitions",
        title="Corrected versus legacy preferred-platform transitions",
        paths=paths,
        table=table,
        notes=notes,
    )

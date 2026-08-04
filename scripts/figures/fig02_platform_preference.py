"""Figure 2 -- platform-preference regimes across the corrected core comparison.

One tile per (metric, budget, traversability x area, community x temporal) cell
of the corrected T1 grid. Every factor of that grid is exposed: nothing is fixed
to a single level and nothing is averaged away, because which platform is
preferred is exactly what those factors change.

Outcomes come from the corrected **paired** comparison
(`analysis/c_t1_comparison.parquet`), where each cell's winner was decided on
matched `truth_id` blocks -- not from unpaired tier means. A cell whose margin
falls inside the documented practical-equivalence threshold is drawn as a tie
rather than awarded to whichever platform led by a hair.

Tile opacity encodes probability-best: the share of matched blocks in which the
winning platform actually won. A pale tile is a cell where the mean ordering is
not reproduced replication by replication, which is information a categorical
map otherwise hides.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from figures.data import (
    HEADLINE_METRICS,
    PLATFORM_COL,
    FigureContext,
    FigureData,
    assert_headline,
    factor_levels,
    load_comparison,
    load_replications,
    metric_label,
    pretty_level,
)
from figures.style import (
    NO_DATA_COLOR,
    NO_DATA_HATCH,
    TIE_COLOR,
    panel_label,
    platform_style,
    save_figure,
)

#: Preferred metric order for the rows; any other headline metric present is
#: appended, so a future tier that reports more of them still renders.
PREFERRED_METRICS = (
    "support_richness_recall",
    "rare_species_detection_probability",
    "false_absence_rate",
    "source_recall",
)

TIER = "c_t1"
X_FACTORS = ("traversability", "area")
Y_FACTORS = ("community", "temporal")
COL_FACTOR = "budget"

#: Largest overlay-dot radius, in tile units (a tile is 1 x 1).
MAX_DOT_RADIUS = 0.30


def _short(metric: str) -> str:
    return {
        "support_richness_recall": "Support richness\nrecall",
        "rare_species_detection_probability": "Rare-species\ndetection prob.",
        "false_absence_rate": "False-absence\nrate",
        "source_recall": "Source recall",
    }.get(metric, metric_label(metric))


def _combo_levels(frame: pd.DataFrame, factors: tuple[str, ...]) -> list[tuple[str, ...]]:
    per_factor = [factor_levels(frame, f) or [""] for f in factors]
    return [tuple(c) for c in product(*per_factor)]


def _combo_label(factors: tuple[str, ...], combo: tuple[str, ...]) -> str:
    return " / ".join(pretty_level(v) for v in combo if v)


def _select(frame: pd.DataFrame, factors: tuple[str, ...], combo: tuple[str, ...]) -> pd.DataFrame:
    mask = np.ones(len(frame), dtype=bool)
    for factor, level in zip(factors, combo, strict=True):
        column = f"factor_{factor}"
        if column in frame.columns and level:
            mask &= frame[column].to_numpy() == level
    return frame[mask]


def _confidence_radius(p_best: float, n_platforms: int) -> float:
    """Overlay-dot radius encoding probability-best, in tile units.

    A *separate* visual channel rather than the fill's opacity. Modulating the
    fill would produce several shades of one platform's colour, which reads as
    several categories -- exactly the wrong signal on a map whose whole point is
    which categorical outcome occurred.

    Zero at chance level (the winner is best no more often than a coin toss
    among the platforms compared), largest when the winner wins every matched
    replication. Area is made proportional to the rescaled value so the visual
    weight matches the quantity.
    """
    if not np.isfinite(p_best):
        return 0.0
    chance = 1.0 / max(n_platforms, 2)
    scaled = float(np.clip((p_best - chance) / max(1.0 - chance, 1e-9), 0.0, 1.0))
    return float(MAX_DOT_RADIUS * np.sqrt(scaled))


def _draw_tile_grid(
    ax,
    cell: pd.DataFrame,
    x_combos: list[tuple[str, ...]],
    y_combos: list[tuple[str, ...]],
    n_platforms: int,
    *,
    annotate: bool = False,
) -> list[dict]:
    """Fill one panel's tile grid; returns the plotted records."""
    from matplotlib.patches import Circle, Rectangle

    records: list[dict] = []
    for xi, x_combo in enumerate(x_combos):
        for yi, y_combo in enumerate(y_combos):
            row = _select(_select(cell, X_FACTORS, x_combo), Y_FACTORS, y_combo)
            if row.empty:
                ax.add_patch(
                    Rectangle(
                        (xi, yi),
                        1,
                        1,
                        facecolor=NO_DATA_COLOR,
                        hatch=NO_DATA_HATCH,
                        edgecolor="#b0b0b0",
                        linewidth=0.4,
                    )
                )
                continue

            entry = row.iloc[0]
            tie = bool(entry.get("practically_equivalent", False))
            winner = str(entry.get("corrected_winner", "") or "")
            p_best = float(entry.get("probability_winner_best", float("nan")))

            color = TIE_COLOR if tie else platform_style(winner).color
            ax.add_patch(
                Rectangle(
                    (xi, yi),
                    1,
                    1,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.6,
                )
            )
            if not tie:
                radius = _confidence_radius(p_best, n_platforms)
                if radius > 0.0:
                    ax.add_patch(
                        Circle(
                            (xi + 0.5, yi + 0.5),
                            radius,
                            facecolor="white",
                            edgecolor="none",
                            alpha=0.85,
                        )
                    )
            if annotate:
                ax.text(
                    xi + 0.5,
                    yi + 0.5,
                    "tie" if tie else f"{p_best:.2f}",
                    ha="center",
                    va="center",
                    fontsize=5.5,
                    color="#222222",
                )
            records.append(
                {
                    "metric": entry.get("metric"),
                    **{f: level for f, level in zip(X_FACTORS, x_combo, strict=True)},
                    **{f: level for f, level in zip(Y_FACTORS, y_combo, strict=True)},
                    "outcome": "tie" if tie else winner,
                    "corrected_winner": winner,
                    "practically_equivalent": tie,
                    "probability_winner_best": p_best,
                    "paired_effect": entry.get("paired_effect"),
                    "ci_low": entry.get("ci_low"),
                    "ci_high": entry.get("ci_high"),
                    "n_pairs": entry.get("n_pairs"),
                }
            )

    ax.set_xlim(0, len(x_combos))
    ax.set_ylim(0, len(y_combos))
    ax.set_xticks(np.arange(len(x_combos)) + 0.5)
    ax.set_yticks(np.arange(len(y_combos)) + 0.5)
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    return records


def _legend_handles(platforms: list[str], never_win: list[str] | None = None) -> list:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    never = set(never_win or ())
    handles: list = []
    for platform in platforms:
        style = platform_style(platform)
        label = style.label + (" (never preferred)" if platform in never else "")
        handles.append(Patch(facecolor=style.color, edgecolor="none", label=label))
    handles.append(Patch(facecolor=TIE_COLOR, edgecolor="none", label="Practically equivalent"))
    handles.append(
        Patch(facecolor="white", hatch=NO_DATA_HATCH, edgecolor="#b0b0b0", label="No data")
    )
    # Size key for the probability-best overlay: same channel, three anchors.
    for share, label in ((0.0, "P(best) = chance"), (0.5, "midway"), (1.0, "P(best) = 1")):
        handles.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                markerfacecolor="white",
                markeredgecolor="#666666",
                markeredgewidth=0.5,
                markersize=2 + 7 * (share**0.5),
                label=label,
            )
        )
    return handles


def build(ctx: FigureContext) -> FigureData | None:
    import matplotlib.pyplot as plt

    comparison = load_comparison(ctx.results_dir, TIER)
    if comparison is None:
        return None

    metrics = [m for m in PREFERRED_METRICS if m in set(comparison["metric"])]
    metrics += sorted(
        m
        for m in set(comparison["metric"]) & HEADLINE_METRICS
        if m not in metrics and not m.startswith(("ground_", "understory_", "mid_", "high_"))
    )
    for metric in metrics:
        assert_headline(metric)
    if not metrics:
        return None

    frame = comparison[comparison["metric"].isin(metrics)].copy()
    budgets = factor_levels(frame, COL_FACTOR) or [""]
    x_combos = _combo_levels(frame, X_FACTORS)
    # Drawn bottom-up by matplotlib, so reverse to read top-down in level order.
    y_combos = list(reversed(_combo_levels(frame, Y_FACTORS)))

    # Platforms *compared*, not platforms that won: a platform that never wins
    # still belongs in the legend (its absence is a result), and the chance
    # level for probability-best is 1/(platforms compared).
    compared = set(frame["corrected_winner"].dropna()) | set(frame["corrected_runner_up"].dropna())
    replications = load_replications(ctx.results_dir, TIER)
    if replications is not None:
        compared |= set(replications[PLATFORM_COL].dropna())
    compared = {str(p) for p in compared if p}
    platforms = [p for p in ("static", "uav", "ugv", "ugv_array") if p in compared]
    platforms += sorted(p for p in compared if p not in platforms)
    n_platforms = max(len(platforms), 2)
    # Filled in after drawing: a platform that wins only in cells that are also
    # practical ties never appears as its own colour, so the legend must say so.
    never_win: list[str] = []

    n_rows, n_cols = len(metrics), len(budgets)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(1.75 * n_cols + 1.6, 1.75 * n_rows + 1.0),
        squeeze=False,
    )

    records: list[dict] = []
    letters = "abcdefghijklmnopqrstuvwxyz"
    for ri, metric in enumerate(metrics):
        for ci, budget in enumerate(budgets):
            ax = axes[ri][ci]
            cell = frame[frame["metric"] == metric]
            if budget:
                cell = cell[cell[f"factor_{COL_FACTOR}"] == budget]
            records += _draw_tile_grid(ax, cell, x_combos, y_combos, n_platforms)
            panel_label(ax, letters[ri * n_cols + ci], x=-0.02, y=1.02)

            if ri == 0:
                ax.set_title(pretty_level(budget), pad=14, fontsize=8)
            if ci == 0:
                ax.set_yticklabels([_combo_label(Y_FACTORS, c) for c in y_combos], fontsize=6)
                ax.set_ylabel(_short(metric), fontsize=7.5, labelpad=6)
            else:
                ax.set_yticklabels([])
            if ri == n_rows - 1:
                ax.set_xticklabels(
                    [_combo_label(X_FACTORS, c) for c in x_combos],
                    fontsize=6,
                    rotation=45,
                    ha="right",
                )
            else:
                ax.set_xticklabels([])

    fig.text(
        0.5,
        0.055,
        f"{' × '.join(X_FACTORS)} (tile columns)   |   white dot area = probability best, "
        f"rescaled from chance ({1 / n_platforms:.2f}) to 1.00",
        ha="center",
        fontsize=6.5,
        color="#444444",
    )
    fig.text(
        0.005,
        0.5,
        f"{' × '.join(Y_FACTORS)} (tile rows)",
        va="center",
        rotation=90,
        fontsize=6.5,
        color="#444444",
    )
    drawn = {r["outcome"] for r in records}
    never_win = [p for p in platforms if p not in drawn]
    fig.legend(
        handles=_legend_handles(platforms, never_win),
        loc="lower center",
        ncol=len(platforms) + 5,
        bbox_to_anchor=(0.5, -0.005),
    )
    fig.tight_layout(rect=(0.02, 0.09, 1.0, 0.99))

    paths = save_figure(fig, ctx.output_dir, "fig02_platform_preference", formats=ctx.formats)
    plt.close(fig)

    paths += _extended(ctx, frame, metrics, budgets, x_combos, y_combos, platforms, n_platforms)

    table = pd.DataFrame(records)
    ties = int(table["practically_equivalent"].sum()) if not table.empty else 0
    counts = table["outcome"].value_counts().to_dict() if not table.empty else {}
    notes = [
        f"source: `analysis/{TIER}_comparison.parquet` (corrected paired outcomes, "
        "not unpaired tier means)",
        f"metrics shown: {', '.join(metrics)} — all headline-permitted",
        f"factors exposed: {', '.join((*X_FACTORS, *Y_FACTORS, COL_FACTOR))}; "
        "nothing is fixed to a single level and nothing is averaged",
        "tile colour = corrected winner; a cell inside its practical-equivalence "
        "threshold is drawn as a tie",
        f"tile fill is fully opaque and purely categorical; probability best is a "
        f"separate channel (white overlay dot, area proportional to the value rescaled "
        f"from chance = 1/{n_platforms} to 1.00), so shading can never be mistaken for "
        "an extra category",
        f"platforms compared: {', '.join(platforms)}"
        + (f"; never preferred in any cell: {', '.join(never_win)}" if never_win else ""),
        f"outcome counts across all tiles: {counts} (of which {ties} ties)",
        "extended per-metric versions with numeric probability-best are written as "
        "`fig02_extended_<metric>` for Supporting Information",
    ]
    return FigureData(
        stem="fig02_platform_preference",
        title="Platform-preference regimes (corrected core comparison)",
        paths=paths,
        table=table,
        notes=notes,
    )


def _extended(
    ctx: FigureContext,
    frame: pd.DataFrame,
    metrics: list[str],
    budgets: list[str],
    x_combos: list[tuple[str, ...]],
    y_combos: list[tuple[str, ...]],
    platforms: list[str],
    n_platforms: int,
) -> list[Path]:
    """One enlarged, annotated panel row per metric, for Supporting Information."""
    import matplotlib.pyplot as plt

    written: list[Path] = []
    for metric in metrics:
        fig, axes = plt.subplots(
            1, len(budgets), figsize=(2.5 * len(budgets) + 1.2, 3.4), squeeze=False
        )
        for ci, budget in enumerate(budgets):
            ax = axes[0][ci]
            cell = frame[frame["metric"] == metric]
            if budget:
                cell = cell[cell[f"factor_{COL_FACTOR}"] == budget]
            _draw_tile_grid(ax, cell, x_combos, y_combos, n_platforms, annotate=True)
            ax.set_title(pretty_level(budget), fontsize=8)
            panel_label(ax, "abcdefgh"[ci], x=-0.02, y=1.04)
            ax.set_xticklabels(
                [_combo_label(X_FACTORS, c) for c in x_combos],
                fontsize=6,
                rotation=45,
                ha="right",
            )
            ax.set_yticklabels(
                [_combo_label(Y_FACTORS, c) for c in y_combos] if ci == 0 else [], fontsize=6
            )
        fig.text(0.5, 0.955, metric_label(metric), ha="center", fontsize=8.5)
        fig.text(
            0.5,
            0.045,
            "value in tile = probability best across matched replications",
            ha="center",
            fontsize=6.5,
            color="#444444",
        )
        fig.legend(
            handles=_legend_handles(platforms),
            loc="lower center",
            ncol=len(platforms) + 2,
            bbox_to_anchor=(0.5, -0.02),
        )
        fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.94))
        written += save_figure(
            fig, ctx.output_dir, f"fig02_extended_{metric}", formats=ctx.formats
        )
        plt.close(fig)
    return written

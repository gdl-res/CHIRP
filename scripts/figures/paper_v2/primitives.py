"""Drawing primitives shared by the revised figure set.

The visual grammar is one idea applied everywhere: *keep the simulation-level
observations visible, and put one strong descriptive summary in front of them*.
A reader who cannot see the spread cannot judge whether a summary means
anything, and a tolerance band drawn over an invisible cloud invites the reader
to mistake "the cells straddle zero" for "the platforms are the same".

Every helper here draws; none of them computes an inferential quantity. That
split is deliberate. Uncertainty in this programme comes from the analysis
tables (which carry the manuscript's own matched-block bootstrap) or from
``figures.data.paired_block_bootstrap`` over replication-level data -- never
from a plotting helper inventing an interval over heterogeneous cells.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from figures.style import TIE_COLOR

__all__ = [
    "ceiling_note",
    "count_note",
    "equivalence_band",
    "jitter",
    "scenario_cloud",
    "summary_overlay",
    "zero_width_safe",
]


def jitter(n: int, *, width: float = 0.16, seed: int = 0) -> np.ndarray:
    """Deterministic horizontal offsets for ``n`` overlapping points.

    Seeded from the figure context rather than global RNG state, so a rebuild
    places every point exactly where the last one did and a figure diff is
    meaningful.
    """
    gen = np.random.default_rng(seed)
    return gen.uniform(-width, width, size=n)


def scenario_cloud(
    ax: Any,
    x: float,
    values: np.ndarray,
    *,
    color: str,
    seed: int = 0,
    width: float = 0.16,
    alpha: float = 0.22,
    size: float = 2.6,
    edgecolors: Any = "none",
    zorder: int = 2,
) -> None:
    """The faint per-scenario points behind a summary.

    Alpha is low enough that overlap reads as density and high enough that a
    lone outlying cell is still visible -- an outlier here is a real scenario,
    not noise, and hiding it would misrepresent the design.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return
    ax.scatter(
        x + jitter(values.size, width=width, seed=seed),
        values,
        s=size**2,
        color=color,
        alpha=alpha,
        linewidths=0.0,
        edgecolors=edgecolors,
        zorder=zorder,
    )


def summary_overlay(
    ax: Any,
    x: float,
    values: np.ndarray,
    *,
    color: str,
    marker: str = "o",
    size: float = 6.0,
    zorder: int = 4,
) -> float:
    """The large descriptive **median** across cells; returns the value drawn.

    Median, not mean, because the cells are heterogeneous and a handful of
    extreme contexts would otherwise drag the summary somewhere no cell
    actually sits. It carries no interval: these cells are not replicates of
    one quantity, so an interval across them would be an inferential claim the
    design does not support. The caption says so explicitly.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    stat = float(np.median(values))
    ax.plot(
        [x],
        [stat],
        marker=marker,
        markersize=size,
        color=color,
        markeredgecolor="white",
        markeredgewidth=0.7,
        linestyle="none",
        zorder=zorder,
    )
    return stat


def equivalence_band(ax: Any, *, tol: float = 0.02, zorder: int = 0) -> None:
    """The no-difference line and the predefined tolerance band.

    One helper so the band is identical in every panel of every figure. The
    band is an **effect-size tolerance**, not a statistical equivalence
    interval, and nothing here labels it -- the caption does, once.
    """
    ax.axhspan(-tol, tol, color=TIE_COLOR, zorder=zorder, linewidth=0.0)
    ax.axhline(0.0, color="0.35", linewidth=0.7, zorder=zorder + 1)


def zero_width_safe(low: np.ndarray, high: np.ndarray, *, floor: float = 1e-4) -> np.ndarray:
    """Error-bar half-widths that stay visible when the interval is exactly zero.

    A saturated metric produces genuine zero-width bootstrap intervals. Drawn
    literally they vanish, which reads as missing data; widened silently they
    would overstate uncertainty. The compromise is a hairline of fixed *visual*
    width, so the reader sees "an interval was computed and it is degenerate".
    """
    half = (np.asarray(high, dtype=float) - np.asarray(low, dtype=float)) / 2.0
    return np.maximum(half, floor)


def ceiling_note(ax: Any, share: float, *, x: float = 0.98, y: float = 0.97) -> None:
    """The corner annotation naming how often the metric sat at its bound.

    This is the figure's defence against its own tolerance rule: where a
    response is censored, paired differences compress toward zero and cells are
    called equivalent for a reason that has nothing to do with the platforms.
    """
    ax.text(
        x,
        y,
        f"Ceiling frequency: {100.0 * share:.1f}%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.5,
        color="0.3",
    )


def count_note(ax: Any, positions: list[float], counts: list[str], *, y: float = -0.13) -> None:
    """Static / equivalent / UGV preference counts under each x position."""
    for x, text in zip(positions, counts, strict=True):
        ax.text(
            x,
            y,
            text,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=6.0,
            color="0.35",
        )

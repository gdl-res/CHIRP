"""Shared visual system for the manuscript figures.

Design constraints this encodes:

* vector-first, white background, no gradients/shadows/3-D;
* colorblind-safe platform colors that also survive grayscale conversion --
  every platform differs in *luminance* as well as hue, and additionally in
  marker and line style, so a reader with any colour vision (or a black-and-white
  printer) can still separate the four series;
* 7-9 pt final-size typography, concise labels, one shared legend per figure,
  no titles inside the axes.

The blue and orange are the values already used by
``forest_acoustics.visualization.phase_diagrams``, so a corrected figure placed
next to a legacy one reads as the same system.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "FORMATS",
    "PLATFORM_ORDER",
    "PLATFORM_STYLE",
    "TIE_COLOR",
    "apply_style",
    "panel_label",
    "platform_handles",
    "platform_style",
    "save_figure",
    "shared_legend",
]

#: Default output formats. PDF and SVG are the vector deliverables; PNG is for
#: quick viewing and for tools that cannot place vector art.
FORMATS: tuple[str, ...] = ("pdf", "svg", "png")


@dataclass(frozen=True)
class PlatformStyle:
    """How one platform is drawn, everywhere."""

    label: str
    color: str
    marker: str
    linestyle: str
    #: Approximate relative luminance, recorded so the grayscale separation is
    #: an explicit design property rather than an accident of the hex values.
    luminance: float


#: Keyed by *manifest* platform identity (`factor_platform`), never the engine
#: `platform` column -- the latter reports `ugv_array` as `ugv`.
PLATFORM_STYLE: dict[str, PlatformStyle] = {
    "static": PlatformStyle("Static", "#4d4d4d", "o", "-", 0.30),
    "uav": PlatformStyle("UAV", "#2a78d6", "s", "--", 0.45),
    "ugv": PlatformStyle("UGV", "#eb6834", "^", "-", 0.60),
    "ugv_array": PlatformStyle("UGV array", "#a3400f", "D", "-.", 0.38),
}

#: Practical equivalence: a deliberately weak, neutral fill so a tie never reads
#: as a win for whichever platform happens to be nearest in colour.
TIE_COLOR = "#d9d9d9"

#: Explicit operational infeasibility, distinct from poor performance.
INFEASIBLE_COLOR = "#000000"
INFEASIBLE_HATCH = "///"

#: Absent factor combination (no data), distinct again from both of the above.
NO_DATA_COLOR = "#ffffff"
NO_DATA_HATCH = "xxx"

PLATFORM_ORDER: tuple[str, ...] = ("static", "uav", "ugv", "ugv_array")


def platform_style(platform: str) -> PlatformStyle:
    """Style for ``platform``, falling back to a neutral entry when unknown.

    An unrecognized platform is drawn rather than dropped, so a future manifest
    that adds one produces a visible (if unstyled) series instead of a silently
    missing line.
    """
    if platform in PLATFORM_STYLE:
        return PLATFORM_STYLE[platform]
    return PlatformStyle(platform.replace("_", " "), "#7a7a7a", "v", ":", 0.5)


def apply_style() -> None:
    """Install the figure-wide matplotlib settings."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            # Keep text as text in the vector outputs so a typesetter can
            # restyle or search it; type 42 is the editable PDF font type.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "lines.linewidth": 1.2,
            "lines.markersize": 4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "legend.frameon": False,
            "errorbar.capsize": 2,
        }
    )


def panel_label(ax: Any, letter: str, *, x: float = -0.12, y: float = 1.06) -> None:
    """Put a bold ``(a)``-style panel label at a consistent axes offset."""
    ax.text(
        x,
        y,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def platform_handles(platforms: list[str], *, line: bool = True) -> list[Any]:
    """Legend handles for ``platforms``, in the canonical order."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles: list[Any] = []
    ordered = [p for p in PLATFORM_ORDER if p in platforms]
    ordered += [p for p in platforms if p not in PLATFORM_ORDER]
    for platform in ordered:
        style = platform_style(platform)
        if line:
            handles.append(
                Line2D(
                    [],
                    [],
                    color=style.color,
                    marker=style.marker,
                    linestyle=style.linestyle,
                    label=style.label,
                )
            )
        else:
            handles.append(Patch(facecolor=style.color, edgecolor="none", label=style.label))
    return handles


def shared_legend(fig: Any, handles: list[Any], *, ncol: int = 4, y: float = 0.0) -> None:
    """One figure-level legend below the panels."""
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=ncol,
        bbox_to_anchor=(0.5, y),
        borderaxespad=0.0,
    )


def save_figure(
    fig: Any,
    output_dir: str | Path,
    stem: str,
    *,
    formats: tuple[str, ...] = FORMATS,
    dpi: int = 600,
) -> list[Path]:
    """Write ``fig`` once per requested format; returns the paths written."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fmt in formats:
        path = directory / f"{stem}.{fmt}"
        fig.savefig(path, format=fmt, dpi=dpi)
        written.append(path)
    return written

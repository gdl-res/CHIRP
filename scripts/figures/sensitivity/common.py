"""Shared loading and drawing helpers for the sensitivity figures.

Colour follows the job the encoding does, which here is three different jobs:

* **identity** -- which platform is preferred. Drawn with the categorical
  platform palette already used by the manuscript figures
  (``scripts/figures/style.py``), so a platform is the same colour in every
  figure of both programmes, plus the existing neutral tie / infeasible /
  no-data fills.
* **polarity** -- a paired difference around zero. Drawn with a diverging ramp
  built from two hues and a neutral midpoint. Deliberately *not* the platform
  hues: reusing blue and orange for "which side of zero" would collide with
  their categorical meaning as UAV and UGV.
* **magnitude** -- a proportion or a count. One hue, light to dark.

Every table a figure emits carries the denominator of each plotted mean, which
the specification requires and which :func:`require_denominator` enforces rather
than trusting.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))

from sensitivity.core import HIGHER_IS_BETTER  # noqa: E402
from sensitivity.design import CONTEXT_ATTRIBUTES  # noqa: E402

from figures.style import (  # noqa: E402
    INFEASIBLE_COLOR,
    NO_DATA_COLOR,
    PLATFORM_ORDER,
    TIE_COLOR,
    platform_style,
)

DATA_DIR = REPO / "analysis" / "platform_sensitivity_v1" / "data"

#: Diverging poles for signed paired differences: navy to tan through a
#: near-neutral midpoint.
#:
#: Chosen by measurement, not by eye. Separation was computed in OKLab (x100)
#: for normal vision and for simulated deuteranopia, protanopia and
#: tritanopia. This pair separates by 44.3 under normal vision and by at least
#: 26.9 under every simulated deficiency, against a >= 8 target. An earlier
#: teal/purple pair looked fine and was not: it separated by only 5.5 under
#: protanopia, below the floor, so a protanope could not have told which
#: platform a cell favoured from colour alone.
#:
#: The poles are also >= 12.3 from every categorical platform hue, so a
#: diverging fill is never mistaken for a platform identity, and they differ
#: in lightness as well as hue, so the sign survives greyscale printing.
DIVERGING_LOW = "#123b73"
DIVERGING_MID = "#f2f2f2"
DIVERGING_HIGH = "#c9a227"

#: Single hue for magnitude (proportions, counts).
SEQUENTIAL_CMAP = "Greys"

#: Metric labels, manuscript-facing.
METRIC_LABELS = {
    "support_richness_recall": "Support richness recall",
    "rare_species_detection_probability": "Rare-species detection",
    "false_absence_rate": "False-absence rate",
    "source_recall": "Source recall",
}


def diverging_cmap() -> Any:
    """Two hues with a neutral midpoint — never a rainbow, never a hue at zero."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "paired_difference", [DIVERGING_LOW, DIVERGING_MID, DIVERGING_HIGH]
    )


def analysis_dir(ctx: object, default: Path = DATA_DIR) -> Path:
    """The analysis-table directory a context points at.

    Prefer this over the ``DATA_DIR`` constant: a figure module should be bound
    to a programme by the context it is handed, not by an import. Falls back to
    the sensitivity programme's tables so the existing builders, which predate
    ``FigureContext.analysis_dir``, keep working untouched.
    """
    return getattr(ctx, "analysis_dir", None) or default


def load_table(name: str, data_dir: Path = DATA_DIR) -> pd.DataFrame | None:
    """Read one analysis CSV, or None when that analysis has not been run.

    `data_dir` is a parameter so the same helpers serve more than one
    programme; it defaults to the sensitivity programme's tables.
    """
    path = data_dir / f"{name}.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    return frame if len(frame) else None


def require_denominator(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Drop rows whose plotted mean has no known denominator, loudly.

    The specification asks that every plotted mean have a known denominator.
    Enforcing it here means a figure silently loses a cell rather than drawing
    a mean over an unknown number of replications.
    """
    present = [column for column in columns if column in frame.columns]
    if not present:
        return frame
    keep = frame[present].notna().all(axis=1) & (frame[present] > 0).all(axis=1)
    dropped = int((~keep).sum())
    if dropped:
        print(f"    dropped {dropped} row(s) lacking a denominator in {present}")
    return frame[keep]


def preference_colors(preferred: pd.Series) -> list[str]:
    """Categorical fill per cell: platform identity, tie, or no data."""
    colors = []
    for value in preferred:
        if not isinstance(value, str) or value == "":
            colors.append(NO_DATA_COLOR)
        elif value == "equivalent":
            colors.append(TIE_COLOR)
        elif value == "infeasible":
            colors.append(INFEASIBLE_COLOR)
        else:
            colors.append(platform_style(value).color)
    return colors


def preference_handles(values: list[str]) -> list[Any]:
    """Legend handles for a preference map, in the canonical platform order."""
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor=platform_style(p).color, edgecolor="none", label=platform_style(p).label)
        for p in PLATFORM_ORDER
        if p in values
    ]
    if "equivalent" in values:
        handles.append(Patch(facecolor=TIE_COLOR, edgecolor="none", label="Practically equivalent"))
    return handles


def context_label(context: str) -> str:
    """Short human-readable description of a scenario context."""
    attributes = CONTEXT_ATTRIBUTES.get(context)
    if not attributes:
        return context
    budget = attributes["budget"].replace("equal_", "").replace("_", " ")
    return (
        f"{attributes['community']}/{attributes['temporal']}, "
        f"{attributes['area']} area, {attributes['traversability']} access\n{budget}"
    )


def signed_for_display(frame: pd.DataFrame) -> pd.Series:
    """Paired differences oriented so positive always means "A is better".

    ``mean_difference`` is A minus B on the metric's own scale, so for a
    lower-is-better metric a negative difference is A winning. Flipping the
    sign here means one colourbar direction means one thing in every panel,
    which is the only way a reader can compare panels at a glance.
    """
    sign = np.where(frame["higher_is_better"], 1.0, -1.0)
    return frame["mean_difference"] * sign


def pivot_grid(frame: pd.DataFrame, *, index: str, columns: str, values: str) -> pd.DataFrame:
    """One cell per (row level, column level); missing combinations stay NaN."""
    return frame.pivot_table(index=index, columns=columns, values=values, aggfunc="mean")


def annotate_grid(ax: Any, grid: pd.DataFrame, *, fmt: str = "{:+.2f}") -> None:
    """Write each cell's value in ink, not in the series colour.

    Values are text and wear text colour; the fill behind them carries the
    encoding. The ink flips to white only where the fill is too dark to read
    against.
    """
    values = grid.to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    scale = np.abs(finite).max() if finite.size else 1.0
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            if not np.isfinite(value):
                continue
            dark = scale > 0 and abs(value) / scale > 0.6
            ax.text(
                j,
                i,
                fmt.format(value),
                ha="center",
                va="center",
                fontsize=5.5,
                color="#ffffff" if dark else "#1a1a1a",
            )


def panel_letter(index: int) -> str:
    """Panel labels that keep working past 26 panels: a..z, then aa, ab, ...

    `chr(ord("a") + index)` runs off the end of the alphabet into `{`, `|`, `~`
    and then unprintable glyphs, which is silent and looks like corruption. A
    36-panel figure is entirely reachable here (nine contexts x two attenuation
    levels x two placement policies).
    """
    letters = ""
    index += 1
    while index > 0:
        index, remainder = divmod(index - 1, 26)
        letters = chr(ord("a") + remainder) + letters
    return letters


def metric_label(metric: str) -> str:
    return METRIC_LABELS.get(metric, metric.replace("_", " "))


def better_direction(metric: str) -> str:
    return "higher is better" if HIGHER_IS_BETTER.get(metric, True) else "lower is better"

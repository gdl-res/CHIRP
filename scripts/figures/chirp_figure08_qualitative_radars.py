"""CHIRP Figure 8 -- qualitative operating profiles of three PAM architectures.

Three panels, one composition, one hierarchy repeated three times:

    panel letter -> schematic + platform name -> radar -> RULE-OF-THUMB USE CASE -> use case

with the tier legend, the qualification and the dagger footnote shared beneath
all three. A reader should be able to take the three profiles in at a glance
and then, if they want the detail, read the axes.

**The tier data is not defined here.** ``PLATFORM_TIERS``, ``TIER_VALUES``,
``KPIS`` and the wrapped axis labels are imported from
``figures.fig_platform_operating_profiles``, and the polygon radii are computed
from them through ``tier_radii`` at draw time. This module adds composition
only: colours (themselves read from ``figures.style``), use-case statements,
typography and layout. Nothing about the values can drift between the two
figures because there is only one copy of them.

Full terminology behind the shortened axis labels, for the caption:

* Acoustic quietness -- absence of platform self-noise at the receiver.
* Temporal persistence -- ability to record continuously over long windows.
* Multimodal monitoring -- capacity to carry non-acoustic sensing alongside
  the microphone.
* Relocation flexibility -- ability to change sampling location within a
  survey.
* Ground-obstacle independence -- insensitivity to terrain traversability.
* Sensor payload -- mass, power and aperture available to the acoustic
  payload.

    python scripts/figures/chirp_figure08_qualitative_radars.py

writes ``figures/chirp_figure08_qualitative_radars.{pdf,svg,png}`` at a fixed
180 mm width. The export deliberately does **not** use ``bbox_inches="tight"``:
the printed width is a specification here, and a tight crop would make it
depend on how far the longest label happens to reach. A geometric verifier
runs before saving instead, and refuses to write a figure whose text is
clipped, overlapping, or crossing a panel boundary.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

from figures.fig_platform_operating_profiles import (  # noqa: E402
    KPI_WRAPPED,
    KPIS,
    PANELS,
    PLATFORM_TIERS,
    R_FLOOR,
    R_MAX,
    TIER_VALUES,
    TIER_WORDS,
    tier_radii,
)
from figures.style import apply_style, platform_style, save_figure  # noqa: E402

__all__ = [
    "PLATFORM_COLORS",
    "USE_CASES",
    "build_figure",
    "draw_platform_panel",
    "main",
]

STEM = "chirp_figure08_qualitative_radars"

# ---------------------------------------------------------------------------
# The five dictionaries that control the composition. Everything drawn is a
# function of these plus the imported tier table.
# ---------------------------------------------------------------------------

#: Platform colours, read from the paper's shared style module rather than
#: restated, so this figure cannot drift from the rest of the manuscript.
PLATFORM_COLORS: dict[str, str] = {name: platform_style(key).color for name, key in PANELS}

#: Axis labels, in ``KPIS`` order, already wrapped onto two lines.
AXIS_LABELS: list[str] = [KPI_WRAPPED[kpi] for kpi in KPIS]

#: The bottom statement, one to two lines. Rendered under a small
#: "RULE-OF-THUMB USE CASE" kicker so the two levels read as label and value.
USE_CASES: dict[str, tuple[str, ...]] = {
    # Static wraps onto two balanced lines for the same reason UGV does: set on
    # one line it measures 2.33 in against a 2.36 in panel, which would leave
    # it butting against the neighbouring panel's statement.
    "Static": ("Short surveys requiring", "persistent recording"),
    "UAV": ("Ground-inaccessible sites",),
    "UGV": ("Long, traversable missions", "with high-payload multisensing"),
}

USE_CASE_KICKER = "RULE-OF-THUMB USE CASE"

TIER_LEGEND = " · ".join(f"{letter} {word}" for letter, word in TIER_WORDS)

QUALIFICATION = (
    "Qualitative synthesis, not normalized empirical scores. Preferred architecture "
    "depends on survey duration, terrain and mission feasibility."
)

FOOTNOTE = (
    "† Multimodal monitoring is prospective and was not evaluated in the simulation experiments."
)

OPTIONAL_TITLE = "Qualitative operating profiles of PAM survey architectures"


@dataclass(frozen=True)
class Typography:
    """One shared type scale. Sizes are points at the final printed width.

    The hierarchy is deliberate and top-down: platform name, then the radar,
    then the use case, then the tier legend, then the notes.
    """

    panel_letter: float = 9.0
    platform_name: float = 9.5
    axis_label: float = 6.5
    tier_letter: float = 5.8
    kicker: float = 5.8
    use_case: float = 7.5
    legend: float = 7.0
    note: float = 6.2
    title: float = 10.0


TYPE = Typography()

#: Ink colours for text that is not platform-coloured.
INK = "#1a1a1a"
MUTED = "#595959"
FAINT = "#767676"
GRID_COLOR = "#c8c8c8"
#: Polygon outline weight, shared with the tier-letter clearance solver.
POLYGON_LINEWIDTH = 2.0
RING_COLOR = "#9a9a9a"

# ---------------------------------------------------------------------------
# Page geometry, in inches. 7.087 in = 180 mm, the specified printed width.
# ---------------------------------------------------------------------------

FIG_W = 7.087
MARGIN_X = 0.0
MARGIN_TOP = 0.10
MARGIN_BOTTOM = 0.11
#: Whitespace between panels. Panels are separated by space alone -- no rules,
#: no borders, no tint -- which is what the brief prefers where it stays clear.
GUTTER = 0.08

GAP_HEAD_RADAR = 0.14
GAP_RADAR_KICKER = 0.20
GAP_KICKER_USE = 0.135
USE_LEADING = 0.118
GAP_PANEL_LEGEND = 0.20
GAP_LEGEND_NOTE = 0.185
NOTE_LEADING = 0.112
TITLE_BLOCK = 0.26

ICON_W, ICON_H = 0.44, 0.26
ICON_NAME_GAP = 0.055

#: Radial position of the axis labels, in tier units. Just outside the S ring,
#: which is at 5.0 -- close enough that the label reads as belonging to its
#: axis, far enough that it never touches the grid.
R_LABEL = 5.30
#: Breathing room kept between the outermost label and the panel edge.
LABEL_CLEARANCE = 0.015
#: Where that radius falls as a fraction of the drawn axes radius.
LABEL_FRAC = (R_LABEL - R_FLOOR) / (R_MAX - R_FLOOR)


@lru_cache(maxsize=256)
def _text_size_in(text: str, size: float) -> tuple[float, float]:
    """Rendered width and height of ``text`` at ``size`` points, in inches.

    Measured by drawing it on a throwaway canvas rather than from raw glyph
    outlines. Outline extents omit side bearings and matplotlib's own padding
    and come out about 6% narrow, which is exactly the margin by which a label
    would then cross its panel edge -- the layout is solved from this number,
    so it has to be the number the renderer will actually use. A multi-line
    string returns the width of its widest line.
    """
    import matplotlib.pyplot as plt

    # Measured at high dpi: glyph advances are rounded to whole device pixels,
    # so at screen resolution two nearby type sizes can measure identically and
    # the solver would size the radar off a quantised width.
    probe_dpi = 600.0
    fig = plt.figure(figsize=(1.0, 1.0), dpi=probe_dpi)
    artist = fig.text(0.0, 0.0, text, fontsize=size)
    fig.canvas.draw()
    box = artist.get_window_extent()
    plt.close(fig)
    return float(box.width) / probe_dpi, float(box.height) / probe_dpi


#: Candidate sizes for the ring letters, largest first. The drawn size is the
#: largest that clears the polygon, floored at the smallest size still readable
#: in print. At a 21 mm radar the floor binds: a 5.8 pt letter would need
#: 1.1 mm of room beside the outline and the roomiest bisector offers 0.5 mm,
#: so a geometrically clear column would need a 56 mm radar -- which three
#: panels cannot have inside 180 mm. The white halo carries the rest: it breaks
#: the outline behind each letter instead of letting the two overprint.
TIER_LETTER_SIZES = (5.8, 5.6, 5.4)


def _segment_distance(px: float, py: float, ax_: float, ay: float, bx: float, by: float) -> float:
    """Distance from a point to a line segment, in the same units as its inputs."""
    dx, dy = bx - ax_, by - ay
    denom = dx * dx + dy * dy
    t = 0.0 if denom == 0.0 else ((px - ax_) * dx + (py - ay) * dy) / denom
    t = min(1.0, max(0.0, t))
    return float(np.hypot(px - (ax_ + t * dx), py - (ay + t * dy)))


@lru_cache(maxsize=8)
def tier_letter_plan(radius: float) -> tuple[float, float, float]:
    """Where to put the D-S column, how big, and how much room it actually has.

    The letters have to sit at their own radii, so the only freedom is *which*
    spoke bisector they occupy -- and the polygons differ per panel, so the
    column is placed where the worst case across all three panels is best. The
    bisectors are the only candidates: every axis direction already ends in an
    axis label. Returns (angle in degrees clockwise from the top, point size,
    clearance in inches, negative if the best available position still touches).
    """
    n = len(KPIS)
    tiers = [float(v) for v in sorted(TIER_VALUES.values())]
    in_per_unit = radius / (R_MAX - R_FLOOR)
    stroke_half_in = (POLYGON_LINEWIDTH / 72.0) / 2.0

    def point(theta: float, r: float) -> tuple[float, float]:
        return r * np.sin(theta), r * np.cos(theta)

    def ink_half_height(size: float) -> float:
        """Half the *ink* height of a capital, not of its padded text box."""
        from matplotlib.font_manager import FontProperties
        from matplotlib.textpath import TextPath

        path = TextPath((0.0, 0.0), "S", prop=FontProperties(size=size))
        return float(path.get_extents().height) / 72.0 / 2.0

    best_angle, best_gap = 0.0, -1e9
    for i in range(n):
        theta = (i + 0.5) * 2.0 * np.pi / n
        gap_units = 1e9
        for platform, _ in PANELS:
            values = tier_radii(platform)
            verts = [point(k * 2.0 * np.pi / n, values[k]) for k in range(n)]
            for tier in tiers:
                px, py = point(theta, tier)
                for k in range(n):
                    (ax_, ay), (bx, by) = verts[k], verts[(k + 1) % n]
                    gap_units = min(gap_units, _segment_distance(px, py, ax_, ay, bx, by))
        if gap_units > best_gap:
            best_angle, best_gap = np.degrees(theta), gap_units

    clearance_in = best_gap * in_per_unit - stroke_half_in
    size = TIER_LETTER_SIZES[-1]
    for candidate in TIER_LETTER_SIZES:
        if ink_half_height(candidate) <= clearance_in:
            size = candidate
            break
    residual = clearance_in - ink_half_height(size)
    return float(best_angle), float(size), float(residual)


@dataclass(frozen=True)
class Layout:
    """Every position the figure needs, solved once from the type sizes."""

    fig_w: float
    fig_h: float
    panel_w: float
    centers_x: tuple[float, ...]
    radius: float
    radar_center_y: float
    head_center_y: float
    letter_y: float
    kicker_y: float
    use_y: float
    legend_y: float
    qualification_y: float
    footnote_y: float
    title_y: float
    with_title: bool
    with_icons: bool

    def frac_y(self, y_from_top: float) -> float:
        """Inches from the top -> matplotlib figure fraction."""
        return 1.0 - y_from_top / self.fig_h

    def frac_x(self, x: float) -> float:
        return x / self.fig_w


@lru_cache(maxsize=8)
def solve_layout(*, with_title: bool = False, with_icons: bool = False) -> Layout:
    """Solve the composition from the type scale.

    The radar radius is *derived*, not chosen: an axis label anchored outward
    on a diagonal reaches ``0.87 * LABEL_FRAC * radius`` horizontally from the
    panel centre plus its own width, and that total has to stay inside the
    panel. Raising ``Typography.axis_label`` therefore shrinks the radar
    automatically instead of silently pushing a label into the next panel.
    """
    panel_w = (FIG_W - 2.0 * MARGIN_X) / 3.0
    budget = panel_w / 2.0 - GUTTER / 2.0

    # The widest label sets the constraint, and the widest one sits on a
    # diagonal axis, which is the worst case: it reaches outward horizontally
    # from the ring by its full width.
    sizes = [_text_size_in(label, TYPE.axis_label) for label in AXIS_LABELS]
    widest = max(w for w, _ in sizes)
    label_h = max(h for _, h in sizes)
    # sin(60 deg) = 0.866: the horizontal component of a diagonal axis.
    radius = (budget - widest - LABEL_CLEARANCE) / (0.866 * LABEL_FRAC)
    reach = LABEL_FRAC * radius + label_h  # centre -> outer edge of a label

    name_h = TYPE.platform_name * 1.35 / 72.0
    head_h = max(ICON_H, name_h) if with_icons else name_h

    y = MARGIN_TOP
    title_y = y
    if with_title:
        y += TITLE_BLOCK
    letter_y = y
    head_center_y = y + head_h / 2.0
    radar_center_y = y + head_h + GAP_HEAD_RADAR + reach
    kicker_y = radar_center_y + reach + GAP_RADAR_KICKER
    use_y = kicker_y + GAP_KICKER_USE
    n_use_lines = max(len(lines) for lines in USE_CASES.values())
    panel_bottom = use_y + (n_use_lines - 1) * USE_LEADING + 0.045
    legend_y = panel_bottom + GAP_PANEL_LEGEND
    qualification_y = legend_y + GAP_LEGEND_NOTE
    footnote_y = qualification_y + NOTE_LEADING
    fig_h = footnote_y + MARGIN_BOTTOM

    centers_x = tuple(MARGIN_X + (i + 0.5) * panel_w for i in range(3))

    return Layout(
        fig_w=FIG_W,
        fig_h=fig_h,
        panel_w=panel_w,
        centers_x=centers_x,
        radius=radius,
        radar_center_y=radar_center_y,
        head_center_y=head_center_y,
        letter_y=letter_y,
        kicker_y=kicker_y,
        use_y=use_y,
        legend_y=legend_y,
        qualification_y=qualification_y,
        footnote_y=footnote_y,
        title_y=title_y,
        with_title=with_title,
        with_icons=with_icons,
    )


# ---------------------------------------------------------------------------
# Schematics. Minimal line drawings in the platform colour: enough to say
# "this is the fixed one / the flying one / the driving one" at a glance, and
# no more. Each is drawn in its own small axes so it cannot disturb the radar.
# ---------------------------------------------------------------------------

ICON_LINEWIDTH = 0.9


def _icon_static(ax: Any, color: str) -> None:
    """Three recorder stations, each a microphone on a small tripod."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Rectangle

    ground = 0.07
    for cx in (0.17, 0.5, 0.83):
        # Tripod: two splayed legs and a foreshortened centre leg.
        apex = 0.36
        for dx in (-0.088, 0.0, 0.088):
            ax.add_line(
                Line2D([cx, cx + dx], [apex, ground], color=color, linewidth=ICON_LINEWIDTH)
            )
        # Recorder body on the head of the tripod.
        ax.add_patch(
            Rectangle(
                (cx - 0.068, apex),
                0.136,
                0.20,
                fill=False,
                edgecolor=color,
                linewidth=ICON_LINEWIDTH,
            )
        )
        # Short stem up to the microphone capsule.
        ax.add_line(Line2D([cx, cx], [0.56, 0.68], color=color, linewidth=ICON_LINEWIDTH))
        ax.add_patch(
            Circle((cx, 0.745), 0.062, fill=False, edgecolor=color, linewidth=ICON_LINEWIDTH)
        )
    ax.add_line(Line2D([0.03, 0.97], [ground, ground], color=color, linewidth=0.6))


def _icon_uav(ax: Any, color: str) -> None:
    """A quadrotor seen from slightly above: body, four arms, four rotors."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Ellipse, Rectangle

    arms = ((0.16, 0.62), (0.84, 0.62), (0.16, 0.24), (0.84, 0.24))
    for x, y in arms:
        ax.add_line(Line2D([0.5, x], [0.43, y], color=color, linewidth=ICON_LINEWIDTH))
        ax.add_patch(
            Ellipse(
                (x, y),
                width=0.30,
                height=0.09,
                fill=False,
                edgecolor=color,
                linewidth=ICON_LINEWIDTH,
            )
        )
    ax.add_patch(
        Rectangle(
            (0.38, 0.33),
            0.24,
            0.20,
            fill=False,
            edgecolor=color,
            linewidth=ICON_LINEWIDTH,
        )
    )


def _icon_ugv(ax: Any, color: str) -> None:
    """A tracked ground robot carrying a sensor mast.

    The track is drawn as a belt around two drive wheels rather than as a plain
    box, which is what makes it read as tracked rather than wheeled at 11 mm.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Arc, Circle, Rectangle

    wheel_y, wheel_r = 0.20, 0.135
    left, right = 0.28, 0.72
    # The belt itself: the two outer half-arcs plus the straight runs between
    # them. Drawn as arcs rather than full circles so the belt reads as one
    # closed track instead of a hull with two portholes in it.
    ax.add_patch(
        Arc(
            (left, wheel_y),
            2 * wheel_r,
            2 * wheel_r,
            theta1=90.0,
            theta2=270.0,
            edgecolor=color,
            linewidth=ICON_LINEWIDTH,
        )
    )
    ax.add_patch(
        Arc(
            (right, wheel_y),
            2 * wheel_r,
            2 * wheel_r,
            theta1=270.0,
            theta2=90.0,
            edgecolor=color,
            linewidth=ICON_LINEWIDTH,
        )
    )
    for y in (wheel_y - wheel_r, wheel_y + wheel_r):
        ax.add_line(Line2D([left, right], [y, y], color=color, linewidth=ICON_LINEWIDTH))
    # Drive sprockets inside the belt, and a pair of small road wheels.
    for cx in (left, right):
        ax.add_patch(
            Circle((cx, wheel_y), 0.072, fill=False, edgecolor=color, linewidth=ICON_LINEWIDTH)
        )
    for cx in (0.42, 0.58):
        ax.add_patch(Circle((cx, wheel_y), 0.036, fill=False, edgecolor=color, linewidth=0.6))

    # Hull, then the mast and its sensor head.
    ax.add_patch(
        Rectangle(
            (0.26, 0.335),
            0.48,
            0.185,
            fill=False,
            edgecolor=color,
            linewidth=ICON_LINEWIDTH,
        )
    )
    ax.add_line(Line2D([0.5, 0.5], [0.52, 0.85], color=color, linewidth=ICON_LINEWIDTH))
    ax.add_patch(Circle((0.5, 0.905), 0.055, fill=False, edgecolor=color, linewidth=ICON_LINEWIDTH))


ICONS = {"Static": _icon_static, "UAV": _icon_uav, "UGV": _icon_ugv}


def _draw_icon(fig: Any, platform: str, color: str, *, left: float, center_y: float) -> Any:
    """Place one schematic in its own axes; returns that axes."""
    lay = _ACTIVE_LAYOUT
    assert lay is not None, "draw the panel through build_figure"
    ax = fig.add_axes(
        (
            lay.frac_x(left),
            lay.frac_y(center_y + ICON_H / 2.0),
            ICON_W / lay.fig_w,
            ICON_H / lay.fig_h,
        )
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("auto")
    ax.axis("off")
    ax.patch.set_visible(False)
    ICONS[platform](ax, color)
    return ax


#: Set by :func:`build_figure` so :func:`draw_platform_panel` can keep the
#: signature the brief asks for while still reading the solved layout.
_ACTIVE_LAYOUT: Layout | None = None


# ---------------------------------------------------------------------------
# The panel
# ---------------------------------------------------------------------------


def draw_platform_panel(
    ax: Any,
    platform: str,
    values: list[float],
    color: str,
    axis_labels: list[str],
    use_case: tuple[str, ...],
    panel_label: str,
) -> None:
    """Draw one complete panel: letter, schematic, name, radar, use case.

    ``ax`` is the radar's polar axes; everything above and below it is placed
    in figure coordinates from that axes' own position, so the surrounding
    text can never pull the radar out of alignment with its neighbours.
    """
    lay = _ACTIVE_LAYOUT
    assert lay is not None, "layout not active; call build_figure"
    fig = ax.figure

    assert len(values) == len(axis_labels) == len(KPIS), "values and labels are out of step"
    expected = [float(TIER_VALUES[PLATFORM_TIERS[platform][kpi]]) for kpi in KPIS]
    assert values == expected, f"{platform}: drawn values are not the tier table's"

    center_x = (ax.get_position().x0 + ax.get_position().x1) / 2.0 * lay.fig_w

    _draw_radar(ax, values, color, axis_labels, lay.radius)

    # Panel letter, upper-left, plain bold, no box.
    fig.text(
        lay.frac_x(center_x - lay.panel_w / 2.0 + 0.02),
        lay.frac_y(lay.letter_y),
        panel_label,
        ha="left",
        va="top",
        fontsize=TYPE.panel_letter,
        fontweight="bold",
        color=INK,
    )

    # Platform name, alone or preceded by its schematic, centred as one group.
    name = platform.upper()
    if lay.with_icons:
        name_w = _text_size_in(name, TYPE.platform_name)[0]
        icon_left = center_x - (ICON_W + ICON_NAME_GAP + name_w) / 2.0
        _draw_icon(fig, platform, color, left=icon_left, center_y=lay.head_center_y)
        name_x, name_align = icon_left + ICON_W + ICON_NAME_GAP, "left"
    else:
        name_x, name_align = center_x, "center"
    fig.text(
        lay.frac_x(name_x),
        lay.frac_y(lay.head_center_y),
        name,
        ha=name_align,
        va="center",
        fontsize=TYPE.platform_name,
        fontweight="bold",
        color=color,
    )

    # Two-level bottom block: quiet kicker, then the statement itself.
    fig.text(
        lay.frac_x(center_x),
        lay.frac_y(lay.kicker_y),
        USE_CASE_KICKER,
        ha="center",
        va="top",
        fontsize=TYPE.kicker,
        color=FAINT,
    )
    for i, line in enumerate(use_case):
        fig.text(
            lay.frac_x(center_x),
            lay.frac_y(lay.use_y + i * USE_LEADING),
            line,
            ha="center",
            va="top",
            fontsize=TYPE.use_case,
            color=color,
        )


def _draw_radar(
    ax: Any, values: list[float], color: str, axis_labels: list[str], radius_in: float
) -> None:
    """The radar itself: identical axes, scale and order in every panel."""
    from matplotlib.patheffects import withStroke

    angles = np.linspace(0.0, 2.0 * np.pi, len(KPIS), endpoint=False)
    theta = np.concatenate([angles, angles[:1]])
    radius = np.asarray(values + values[:1], dtype=float)
    assert radius[0] == radius[-1], "polygon does not close on its first value"

    ax.set_theta_offset(np.pi / 2.0)
    ax.set_theta_direction(-1)
    ax.set_ylim(R_FLOOR, R_MAX)
    ax.set_xticks(angles)
    ax.set_xticklabels([])
    ax.set_yticks([float(v) for v in sorted(TIER_VALUES.values())])
    angle_deg, letter_size, _ = tier_letter_plan(round(radius_in, 6))
    ax.set_yticklabels([letter for letter, _ in TIER_WORDS], fontsize=letter_size, color=MUTED)
    ax.set_rlabel_position(angle_deg)
    for label in ax.get_yticklabels():
        label.set_path_effects([withStroke(linewidth=2.2, foreground="white")])
        label.set_zorder(6)
    ax.yaxis.set_zorder(6)
    ax.tick_params(axis="y", pad=0.0)

    ax.set_facecolor("white")
    ax.grid(True, color=GRID_COLOR, linewidth=0.45)
    ax.spines["polar"].set_linewidth(0.9)
    ax.spines["polar"].set_color(RING_COLOR)

    ax.fill(theta, radius, color=color, alpha=0.12, linewidth=0.0, zorder=2)
    # Unclipped: an S vertex sits exactly on the outer ring, where the axes
    # patch would otherwise slice the marker and the stroke in half.
    ax.plot(
        theta,
        radius,
        color=color,
        linewidth=POLYGON_LINEWIDTH,
        solid_joinstyle="round",
        zorder=3,
        clip_on=False,
    )
    ax.plot(
        theta[:-1],
        radius[:-1],
        linestyle="none",
        marker="o",
        markersize=3.6,
        color=color,
        markeredgecolor="white",
        markeredgewidth=0.6,
        zorder=4,
        clip_on=False,
    )

    for angle, label in zip(angles, axis_labels, strict=True):
        x, y = np.sin(angle), np.cos(angle)
        ax.text(
            angle,
            R_LABEL,
            label,
            ha="center" if abs(x) < 1e-6 else ("left" if x > 0 else "right"),
            va="center" if abs(y) < 1e-6 else ("bottom" if y > 0 else "top"),
            fontsize=TYPE.axis_label,
            color=INK,
            linespacing=1.25,
            clip_on=False,
        )


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def _text_boxes(fig: Any) -> list[tuple[str, Any]]:
    renderer = fig.canvas.get_renderer()
    boxes: list[tuple[str, Any]] = []
    for text in fig.texts:
        if text.get_text():
            boxes.append((text.get_text(), text.get_window_extent(renderer)))
    for ax in fig.axes:
        for text in ax.texts:
            if text.get_text():
                boxes.append((text.get_text(), text.get_window_extent(renderer)))
        if getattr(ax, "axison", True):
            for text in ax.get_yticklabels():
                if text.get_text() and text.get_visible():
                    boxes.append((text.get_text(), text.get_window_extent(renderer)))
    return boxes


def verify(fig: Any, layout: Layout, radars: list[Any]) -> None:
    """Refuse to export a composition that fails its own stated requirements.

    Checks the four things this figure can get silently wrong: panels of
    unequal size or misaligned centres, text falling off the canvas (there is
    no tight crop to rescue it), two labels overlapping, and a label crossing
    into the neighbouring panel.
    """
    fig.canvas.draw()

    positions = [ax.get_position() for ax in radars]
    widths = {round(p.width, 9) for p in positions}
    heights = {round(p.height, 9) for p in positions}
    tops = {round(p.y1, 9) for p in positions}
    assert len(widths) == 1, f"radar panels differ in width: {widths}"
    assert len(heights) == 1, f"radar panels differ in height: {heights}"
    assert len(tops) == 1, f"radar centres are not aligned vertically: {tops}"
    centres = [round((p.x0 + p.x1) / 2.0 * layout.fig_w, 6) for p in positions]
    spacings = {round(b - a, 4) for a, b in zip(centres[:-1], centres[1:], strict=True)}
    assert len(spacings) == 1, f"panel centres are not evenly spaced: {centres}"

    boxes = _text_boxes(fig)
    canvas_w, canvas_h = fig.get_size_inches() * fig.dpi

    for text, box in boxes:
        assert box.x0 >= -0.5 and box.x1 <= canvas_w + 0.5, f"{text!r} is clipped horizontally"
        assert box.y0 >= -0.5 and box.y1 <= canvas_h + 0.5, f"{text!r} is clipped vertically"

    for i, (text_a, box_a) in enumerate(boxes):
        for text_b, box_b in boxes[i + 1 :]:
            overlap_w = min(box_a.x1, box_b.x1) - max(box_a.x0, box_b.x0)
            overlap_h = min(box_a.y1, box_b.y1) - max(box_a.y0, box_b.y0)
            assert overlap_w <= 0.5 or overlap_h <= 0.5, f"{text_a!r} overlaps {text_b!r}"

    # Panel boundaries, in display pixels. Axis labels must stay inside their
    # own panel; the shared strip below the panels is exempt by construction.
    shared = {QUALIFICATION, FOOTNOTE, TIER_LEGEND, OPTIONAL_TITLE}
    px_per_in = fig.dpi
    for text, box in boxes:
        if text in shared:
            continue
        # Assign each text to the NEAREST panel centre rather than to whichever
        # panel happens to contain its midpoint: a label that had already run
        # past the boundary would otherwise fall outside every panel and skip
        # the check that exists to catch exactly that.
        mid = (box.x0 + box.x1) / 2.0 / px_per_in
        index = min(range(3), key=lambda i: abs(layout.centers_x[i] - mid))
        left = (layout.centers_x[index] - layout.panel_w / 2.0) * px_per_in
        right = (layout.centers_x[index] + layout.panel_w / 2.0) * px_per_in
        assert box.x0 >= left - 0.5, f"{text!r} crosses the left edge of panel {index}"
        assert box.x1 <= right + 0.5, f"{text!r} crosses the right edge of panel {index}"


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------


def build_figure(*, with_title: bool = False, with_icons: bool = False) -> tuple[Any, Layout]:
    """Assemble the three-panel figure. Returns the figure and its layout."""
    global _ACTIVE_LAYOUT

    apply_style()
    import matplotlib.pyplot as plt

    # Fixed canvas: the printed width is a specification, so the export must
    # not be resized by a tight crop. verify() takes over that job.
    plt.rcParams["savefig.bbox"] = None

    layout = solve_layout(with_title=with_title, with_icons=with_icons)
    _ACTIVE_LAYOUT = layout

    fig = plt.figure(figsize=(layout.fig_w, layout.fig_h))
    fig.patch.set_facecolor("white")

    radars: list[Any] = []
    letters = ("(a)", "(b)", "(c)")
    for index, ((platform, _), centre) in enumerate(zip(PANELS, layout.centers_x, strict=True)):
        rect = (
            layout.frac_x(centre - layout.radius),
            layout.frac_y(layout.radar_center_y + layout.radius),
            2.0 * layout.radius / layout.fig_w,
            2.0 * layout.radius / layout.fig_h,
        )
        ax = fig.add_axes(rect, projection="polar")
        radars.append(ax)
        draw_platform_panel(
            ax,
            platform,
            tier_radii(platform),
            PLATFORM_COLORS[platform],
            AXIS_LABELS,
            USE_CASES[platform],
            letters[index],
        )

    if with_title:
        fig.text(
            0.5,
            layout.frac_y(layout.title_y),
            OPTIONAL_TITLE,
            ha="center",
            va="top",
            fontsize=TYPE.title,
            fontweight="bold",
            color=INK,
        )

    fig.text(
        0.5,
        layout.frac_y(layout.legend_y),
        TIER_LEGEND,
        ha="center",
        va="top",
        fontsize=TYPE.legend,
        color=INK,
    )
    fig.text(
        0.5,
        layout.frac_y(layout.qualification_y),
        QUALIFICATION,
        ha="center",
        va="top",
        fontsize=TYPE.note,
        color=MUTED,
    )
    fig.text(
        0.5,
        layout.frac_y(layout.footnote_y),
        FOOTNOTE,
        ha="center",
        va="top",
        fontsize=TYPE.note,
        color=MUTED,
    )

    return fig, layout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPO / "figures")
    parser.add_argument("--formats", nargs="+", default=["pdf", "svg", "png"])
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument(
        "--icons",
        action="store_true",
        help="draw the platform schematics beside the names; off by default, so the "
        "heading is the platform name alone",
    )
    parser.add_argument(
        "--title",
        action="store_true",
        help="draw the figure title inside the image, for standalone review; "
        "leave it off for the manuscript, where the caption supplies it",
    )
    args = parser.parse_args(argv)
    assert args.dpi >= 300, "the PNG deliverable must be at least 300 dpi"

    import matplotlib.pyplot as plt

    fig, layout = build_figure(with_title=args.title, with_icons=args.icons)
    radars = [ax for ax in fig.axes if ax.name == "polar"]
    verify(fig, layout, radars)
    paths = save_figure(fig, args.output, STEM, formats=tuple(args.formats), dpi=args.dpi)
    plt.close(fig)

    print(
        f"figure {layout.fig_w:.3f} x {layout.fig_h:.3f} in "
        f"({layout.fig_w * 25.4:.1f} x {layout.fig_h * 25.4:.1f} mm), "
        f"aspect {layout.fig_w / layout.fig_h:.2f}:1"
    )
    print(
        f"radar diameter {2 * layout.radius:.3f} in ({2 * layout.radius * 25.4:.1f} mm), "
        f"axis labels {TYPE.axis_label:g} pt"
    )
    angle, letter_pt, residual = tier_letter_plan(round(layout.radius, 6))
    room = "clear" if residual >= 0 else f"{-residual * 25.4:.2f} mm short, bridged by the halo"
    print(f"tier letters: {angle:.0f} deg bisector, {letter_pt:g} pt, {room}")
    for platform, _ in PANELS:
        tiers = " ".join(PLATFORM_TIERS[platform][k] for k in KPIS)
        radii = [int(v) for v in tier_radii(platform)]
        print(f"{platform:7s} {PLATFORM_COLORS[platform]}  tiers {tiers}  radii {radii}")
    print("verified: equal panels, aligned centres, nothing clipped, no overlapping text")
    for path in paths:
        shown = path.relative_to(REPO) if path.is_relative_to(REPO) else path
        print(f"wrote {shown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

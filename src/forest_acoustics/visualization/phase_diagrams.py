"""Platform-selection phase diagrams and Pareto-front plots (PNG output).

Implements the visualization side of math-model PDF Sec. 19 (phase
diagrams: which platform wins across a 2-D grid of factor levels) and
Sec. 18 (Pareto-front plots of two competing objectives), consuming the
tables produced by :mod:`forest_acoustics.experiments.aggregation`
(``platform_comparison.parquet``) and :mod:`forest_acoustics.metrics.pareto`
(:func:`~forest_acoustics.metrics.pareto.pareto_front`).

Matplotlib is an optional dependency (the ``viz`` extra, see
``pyproject.toml``): it is imported lazily, inside each plotting function,
with the non-interactive ``Agg`` backend forced *before* ``pyplot`` is
imported. This keeps ``forest_acoustics`` (and this module, and
:mod:`forest_acoustics.visualization`) importable in headless environments
and in installs that skip the ``viz`` extra; only calling a plotting
function requires matplotlib to actually be present.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from forest_acoustics.io.results import read_parquet
from forest_acoustics.metrics.pareto import pareto_front

__all__ = [
    "PLATFORM_COLORS",
    "plot_pareto_front",
    "plot_phase_diagram",
]

#: Fixed, colorblind-safe categorical color order (validated palette; see
#: the ``dataviz`` skill's ``references/palette.md``). Assigned to platforms
#: in sorted-name order so the same platform always gets the same color
#: across figures, never cycled or reassigned based on which platforms
#: happen to be present.
PLATFORM_COLORS: tuple[str, ...] = (
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#e87ba4",  # magenta
    "#008300",  # green
    "#4a3aa7",  # violet
    "#e34948",  # red
)

#: Fill color for a grid cell with no observed (factor_x, factor_y)
#: combination in the input table.
_NO_DATA_COLOR = "#e1e0d9"


def _import_pyplot() -> Any:
    """Import ``matplotlib.pyplot`` with the headless ``Agg`` backend forced.

    Raises a clear :class:`RuntimeError` (rather than an ``ImportError``
    traceback) if matplotlib is not installed, so callers -- including the
    CLI's ``ERROR: ...`` contract -- can present a clean message.
    """
    try:
        import matplotlib
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for plotting; install the 'viz' extra") from exc
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _load_platform_comparison(platform_comparison: pd.DataFrame | str | Path) -> pd.DataFrame:
    if isinstance(platform_comparison, pd.DataFrame):
        return platform_comparison
    return read_parquet(platform_comparison)


def _resolve_factor_column(df: pd.DataFrame, name: str) -> str:
    """Resolve ``name`` to an actual column of ``df``, trying both the bare
    factor name and the ``factor_``-prefixed form.
    """
    candidates = [name]
    if name.startswith("factor_"):
        candidates.append(name[len("factor_") :])
    else:
        candidates.append(f"factor_{name}")

    for candidate in candidates:
        if candidate in df.columns:
            return candidate

    available = sorted(c for c in df.columns if isinstance(c, str) and c.startswith("factor_"))
    raise ValueError(
        f"factor column {name!r} not found in platform_comparison columns "
        f"(tried {candidates}); available factor_* columns: {available}"
    )


def _display_name(column: str) -> str:
    return column[len("factor_") :] if column.startswith("factor_") else column


def _sorted_levels(series: pd.Series) -> list[object]:
    """Unique, non-null values of ``series`` in a deterministic order.

    Tries a natural sort first (works for numeric or same-typed string
    levels); falls back to sorting by ``str()`` if the values are not
    directly comparable (e.g. a mix of types).
    """
    values = series.dropna().unique().tolist()
    try:
        return sorted(values)
    except TypeError:
        return sorted(values, key=str)


def plot_phase_diagram(
    platform_comparison: pd.DataFrame | str | Path,
    factor_x: str,
    factor_y: str,
    *,
    out_path: str | Path,
    title: str | None = None,
) -> Path:
    """Render a 2-D platform-selection phase diagram to a PNG file.

    ``platform_comparison`` is either the
    :func:`forest_acoustics.experiments.aggregation.platform_comparison`
    DataFrame directly, or a path to its serialized
    ``platform_comparison.parquet``. ``factor_x`` / ``factor_y`` name the
    two factor columns to grid over; either the bare factor name (e.g.
    ``"traversability"``) or the full ``factor_``-prefixed column name (e.g.
    ``"factor_traversability"``) is accepted and resolved against the
    table's actual columns.

    Each cell of the ``factor_x`` x ``factor_y`` grid is colored by its
    ``best_platform``. If more than one row of ``platform_comparison`` maps
    to the same (factor_x, factor_y) combination (e.g. because other
    factor columns vary and were not pre-filtered by the caller), the
    cell's color is the *mode* of ``best_platform`` across those rows
    (ties broken alphabetically, matching
    :func:`forest_acoustics.experiments.aggregation.platform_comparison`'s
    own tie-breaking rule). A combination with no matching rows at all is
    drawn as an explicit "no data" cell rather than silently omitted.

    A single-value factor axis (only one distinct level present) is
    rendered as a 1-wide or 1-tall grid rather than raising.

    Colors are assigned to platforms in sorted-name order from the fixed
    :data:`PLATFORM_COLORS` sequence, so a given platform's color is stable
    across figures regardless of which other platforms are present.

    Returns the ``out_path`` it wrote to, as a :class:`~pathlib.Path`.
    """
    df = _load_platform_comparison(platform_comparison)
    if "best_platform" not in df.columns:
        raise ValueError(
            "platform_comparison is missing a 'best_platform' column; "
            f"available columns: {list(df.columns)}"
        )

    x_col = _resolve_factor_column(df, factor_x)
    y_col = _resolve_factor_column(df, factor_y)

    x_levels = _sorted_levels(df[x_col])
    y_levels = _sorted_levels(df[y_col])

    grid: list[list[str | None]] = []
    for y_val in y_levels:
        row_platforms: list[str | None] = []
        for x_val in x_levels:
            subset = df.loc[(df[x_col] == x_val) & (df[y_col] == y_val), "best_platform"]
            subset = subset.dropna()
            if subset.empty:
                row_platforms.append(None)
            else:
                modes = subset.mode()
                row_platforms.append(str(modes.iloc[0]) if not modes.empty else None)
        grid.append(row_platforms)

    platforms = sorted({p for row in grid for p in row if p is not None})
    color_by_platform = {
        p: PLATFORM_COLORS[i % len(PLATFORM_COLORS)] for i, p in enumerate(platforms)
    }

    plt = _import_pyplot()
    import numpy as np
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Patch

    image = np.ones((len(y_levels), len(x_levels), 4), dtype=float)
    has_missing = False
    for yi, row in enumerate(grid):
        for xi, platform in enumerate(row):
            if platform is None:
                has_missing = True
                image[yi, xi] = to_rgba(_NO_DATA_COLOR)
            else:
                image[yi, xi] = to_rgba(color_by_platform[platform])

    fig, ax = plt.subplots(
        figsize=(max(4.0, 1.2 * len(x_levels)), max(3.0, 1.0 * len(y_levels))),
    )
    ax.imshow(image, origin="lower", aspect="auto")
    ax.set_xticks(range(len(x_levels)))
    ax.set_xticklabels([str(v) for v in x_levels], rotation=30, ha="right")
    ax.set_yticks(range(len(y_levels)))
    ax.set_yticklabels([str(v) for v in y_levels])
    ax.set_xlabel(_display_name(x_col))
    ax.set_ylabel(_display_name(y_col))
    ax.set_title(title or f"Best platform by {_display_name(x_col)} x {_display_name(y_col)}")

    legend_handles = [Patch(facecolor=color_by_platform[p], label=p) for p in platforms]
    if has_missing:
        legend_handles.append(Patch(facecolor=_NO_DATA_COLOR, label="no data"))
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        frameon=False,
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_pareto_front(
    df: pd.DataFrame,
    objectives: Sequence[str],
    minimize: Mapping[str, bool] | Sequence[bool],
    *,
    out_path: str | Path,
    label_col: str | None = None,
    title: str | None = None,
) -> Path:
    """Scatter-plot two objectives with the Pareto-optimal subset highlighted.

    All rows of ``df`` are plotted as a scatter of the two named
    ``objectives`` (in the given ``minimize`` sense per objective -- see
    :func:`forest_acoustics.metrics.pareto.pareto_front`, which computes the
    non-dominated subset used here). The Pareto front is drawn in a second
    color, both as highlighted points and as a connecting line (ordered by
    the first objective, matching ``pareto_front``'s own deterministic
    ascending sort).

    ``label_col``, if given and present in ``df``, annotates every point
    with its value from that column.

    Exactly 2 objectives are required; anything else raises
    :class:`ValueError`, since a scatter plot has only two spatial axes.

    Returns the ``out_path`` it wrote to, as a :class:`~pathlib.Path`.
    """
    objectives = list(objectives)
    if len(objectives) != 2:
        raise ValueError(f"plot_pareto_front requires exactly 2 objectives, got {len(objectives)}")

    front = pareto_front(df, objectives, minimize)

    plt = _import_pyplot()

    x_obj, y_obj = objectives
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    ax.scatter(
        df[x_obj],
        df[y_obj],
        color=PLATFORM_COLORS[0],
        alpha=0.6,
        label="all scenarios",
        zorder=2,
    )
    if not front.empty:
        front_sorted = front.sort_values(by=x_obj, kind="stable")
        ax.plot(
            front_sorted[x_obj],
            front_sorted[y_obj],
            color=PLATFORM_COLORS[1],
            linewidth=1.5,
            zorder=3,
        )
        ax.scatter(
            front[x_obj],
            front[y_obj],
            color=PLATFORM_COLORS[1],
            edgecolor="white",
            linewidth=0.5,
            s=70,
            label="Pareto front",
            zorder=4,
        )

    if label_col is not None and label_col in df.columns:
        for _, row in df.iterrows():
            ax.annotate(
                str(row[label_col]),
                (row[x_obj], row[y_obj]),
                fontsize=8,
                textcoords="offset points",
                xytext=(4, 4),
            )

    ax.set_xlabel(x_obj)
    ax.set_ylabel(y_obj)
    ax.set_title(title or f"Pareto front: {x_obj} vs {y_obj}")
    ax.legend(loc="best", frameon=False)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path

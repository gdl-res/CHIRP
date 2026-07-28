"""Maps, trajectories, diagnostics, and phase-diagram plotting.

Matplotlib-dependent plotting (:mod:`forest_acoustics.visualization.phase_diagrams`)
is imported lazily *inside* each plotting function, with the headless ``Agg``
backend forced before ``pyplot`` is imported -- so importing this package (and
`forest_acoustics` generally) never requires matplotlib, and only actually
calling a plotting function does. See ``pyproject.toml``'s ``viz`` extra.
"""

from __future__ import annotations

from forest_acoustics.visualization.phase_diagrams import (
    PLATFORM_COLORS,
    plot_pareto_front,
    plot_phase_diagram,
)

__all__ = [
    "PLATFORM_COLORS",
    "plot_pareto_front",
    "plot_phase_diagram",
]

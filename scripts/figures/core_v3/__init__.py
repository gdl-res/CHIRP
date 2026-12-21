"""Figure builders for the core_v3 programme.

Same contract as the sensitivity figures -- ``build(ctx) -> FigureData | None``,
registered in ``scripts/make_core_v3_figures.py`` -- and the same shared style
and colour rules, so a platform looks identical across both programmes. Tables
come from ``analysis/core_v3/data/``.
"""

from pathlib import Path

#: This programme's analysis tables.
DATA_DIR = Path(__file__).resolve().parents[3] / "analysis" / "core_v3" / "data"

"""Figure builders for the paper_v1 manuscript programme.

Same contract as the earlier programmes -- ``build(ctx) -> FigureData | None``,
registered in ``scripts/make_paper_v1_figures.py`` -- and the same shared style
and colour rules, so a platform looks identical in every figure of every
programme. Tables come from ``analysis/paper_v1/data/``.

Axis and legend text is manuscript-facing: internal level names are mapped
through ``paper.labels`` at the drawing boundary, never in the analysis layer.
"""

from pathlib import Path

#: This programme's analysis tables.
DATA_DIR = Path(__file__).resolve().parents[3] / "analysis" / "paper_v1" / "data"

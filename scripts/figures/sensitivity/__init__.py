"""Figure builders for the platform-sensitivity program.

Each module exposes one or more ``build(ctx) -> FigureData | None`` functions,
registered in ``scripts/make_sensitivity_figures.py``. They read the analysis
CSVs written by ``scripts/analyze_sensitivity.py`` -- not the raw replication
parquet -- because those CSVs are the joined, quality-checked,
denominator-carrying source of truth, and a figure that re-derives its own
numbers is a second implementation that can disagree with the tables.
"""

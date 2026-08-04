"""Figure generation for the manuscript, from the corrected (v2) results.

Entry point: ``scripts/make_paper_figures.py``. Each ``fig*`` module exposes a
``build(ctx)`` returning :class:`~scripts.figures.data.FigureData`, so figures
can be rendered individually or as a set.

Nothing here reads or writes simulation state: the modules consume the parquet
tables already written under ``results/corrected_v2/`` and emit images plus the
plotted values. The one exception is the occupancy diagnostic (S4), which
rebuilds the latent truth to obtain a quantity the outputs do not store; it
still writes only into the figure output directory.
"""

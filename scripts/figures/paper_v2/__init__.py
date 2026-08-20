"""Figure builders for the revised (``paper_v2``) manuscript figure set.

Same contract as the earlier programmes -- ``build(ctx) -> FigureData | None``,
registered in ``scripts/make_paper_v2_figures.py`` -- and the same shared style,
so a platform is the same colour, marker and dash in every figure of every
programme.

This programme re-reads ``analysis/paper_v1/data/``: the revision changes which
figures carry the argument and how they are drawn, not the analysis behind them.
No experiment is re-run and no number is recomputed except where a figure needs
replication-level spread that the aggregated tables do not carry.

Two naming decisions are local to this programme:

* ``support_richness_recall`` is published as **"Support richness recall"**, not
  the ``paper_v1`` string "Species richness recall". The override lives here so
  ``paper_v1`` output stays byte-stable; the tables under
  ``analysis/paper_v1/tables/`` still carry the old string, which is recorded in
  the validation report as an unresolved inconsistency for the owner.
* Pairwise contrasts keep the ``ugv_array_phys`` / ``ugv_array_opti`` split where
  the source table has it, and never merge it into the collapsed ``ugv_array``
  used by ``core_comparison.csv``.
"""

from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

#: Analysis tables. Shared with paper_v1 -- this programme redraws, not reanalyses.
DATA_DIR = REPO / "analysis" / "paper_v1" / "data"

#: Replication-level parquet, for the figures that show simulation spread.
RESULTS_DIR = REPO / "results" / "paper_v1"

#: Published metric names for this programme. Overrides ``paper.labels``.
METRIC_LABELS: dict[str, str] = {
    "support_richness_recall": "Support richness recall",
    "source_recall": "Source recall",
    "rare_species_detection_probability": "Rare-species detection probability",
    "false_absence_rate": "False-absence rate",
}

#: The predefined effect-size tolerance. Not a statistical equivalence test.
TOLERANCE = 0.02


def metric_label(metric: str) -> str:
    """Published name for ``metric``."""
    return METRIC_LABELS.get(metric, metric.replace("_", " ").capitalize())

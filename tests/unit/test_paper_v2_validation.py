"""The paper_v2 anchor checks must pass on the real tables, and fail on bad ones.

The point of the validation layer is that a figure can never be drawn from data
that has stopped reproducing a number the manuscript reports. A test that only
confirmed the happy path would leave the important half unverified, so the
failure path is asserted directly: a deliberately corrupted frame must be
rejected.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from figures.paper_v2 import DATA_DIR, validate  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (DATA_DIR / "core_comparison.csv").exists(),
    reason="paper_v1 analysis tables are not present",
)


def test_every_anchor_reproduces_on_the_real_tables() -> None:
    report = validate.run_checks(DATA_DIR)
    assert report.checks, "no checks ran"
    assert report.failures == [], "\n".join(
        f"{c.figure}: {c.name}: expected {c.expected}, observed {c.observed}"
        for c in report.failures
    )


def test_the_route_policy_ratio_is_flagged_not_asserted() -> None:
    """The one brief number that does not reproduce must surface as a flag.

    Reporting it as an advisory rather than a hard failure is a deliberate
    choice: the brief says to stop and flag a disagreement, and failing the
    build on a soft magnitude claim in one supplementary panel would block nine
    figures that are correct.
    """
    report = validate.run_checks(DATA_DIR)
    flagged = [c for c in report.advisories if "distance ratio" in c.name]
    assert len(flagged) == 1
    assert flagged[0].expected == "2.4"
    assert flagged[0].observed == "2.71"


def test_the_two_microphone_counting_bases_are_both_checked() -> None:
    """The 1-mic anchor is pooled over self-noise; the 4-mic anchors are not.

    Encoding one blanket rule would fail a correct table, so both bases are
    named explicitly and both must be present.
    """
    report = validate.run_checks(DATA_DIR)
    names = [c.name for c in report.checks if c.figure == "fig03"]
    assert any("POOLED over self-noise" in n for n in names)
    assert any("nominal self-noise" in n for n in names)
    assert any("matched self-noise" in n for n in names)


def test_unequal_contrast_counts_across_the_ladder_are_recorded() -> None:
    """n is 16 at one microphone and 32 at two and four; a reader must be told."""
    report = validate.run_checks(DATA_DIR)
    check = next(c for c in report.checks if "contrasts per panel" in c.name)
    assert check.passed
    assert check.observed == "(16, 32, 32)"


def test_a_corrupted_table_fails_loudly(tmp_path: Path) -> None:
    """Flip one preference and the build must refuse to draw."""
    for name in (
        "core_comparison",
        "metric_saturation",
        "microphone_ladder",
        "ugv_realized_coverage",
        "disturbance_mechanism_split",
        "feasibility_two_part",
        "effect_size_distribution",
        "equivalence_threshold",
        "seed_stability_agreement",
        "propagation_preference_changes",
        "propagation_robustness",
        "attrition_threshold",
    ):
        pd.read_csv(DATA_DIR / f"{name}.csv").to_csv(tmp_path / f"{name}.csv", index=False)

    core = pd.read_csv(tmp_path / "core_comparison.csv")
    target = core.index[
        (core["metric"] == "source_recall")
        & (core["platform_a"] == "static")
        & (core["platform_b"] == "ugv")
        & (core["factor_duration"] == "d1")
        & (core["preferred_platform"] == "static")
    ][0]
    core.loc[target, "preferred_platform"] = "ugv"
    core.to_csv(tmp_path / "core_comparison.csv", index=False)

    report = validate.run_checks(tmp_path)
    assert report.failures, "a flipped preference was not detected"
    assert any("static vs ugv at d1" in c.name for c in report.failures)


def test_a_missing_source_table_raises(tmp_path: Path) -> None:
    with pytest.raises(validate.ValidationFailure):
        validate.run_checks(tmp_path)


def test_the_report_records_the_unresolved_metric_rename(tmp_path: Path) -> None:
    """The report must not let the naming split be forgotten."""
    report = validate.run_checks(DATA_DIR)
    path = validate.write_report(report, tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "Support richness recall" in text
    assert "UNRESOLVED" in text
    assert "no interval in this figure set was invented" in text.lower()

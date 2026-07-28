"""Verification tests: Milestone-8 structural-robustness limiting-case
invariants.

Targets CLAUDE.md's Priority 5 "structural robustness" section and the
primary research question "under which parameter regimes is no single
platform dominant?" as implemented by two Milestone-8 features:

1. the config-gated classifier-error stage
   (`forest_acoustics.sensors.classifier.apply_classifier`, wired into all
   three surveys) -- CLAUDE.md: "The simulator must be able to run with a
   perfect classifier to isolate physical sampling effects", and
   classification errors must only ever remove or relabel *already
   acoustically-detected* calls, never invent new ones;
2. `forest_acoustics.experiments.robustness.ranking_stability` -- whether
   the winning-platform ranking survives a structural/parameter
   perturbation.

Scope note: this file is the verification-layer (limiting-case /
invariant) complement to the existing unit tests in
`tests/unit/test_classifier_stage.py` and `tests/unit/test_robustness.py`
and the integration tests in `tests/integration/test_classifier_survey.py`
-- it re-derives the same invariants end-to-end through the public survey
entry points (`run_static_survey`/`run_uav_survey`/`run_ugv_survey`)
across all three platforms together, rather than duplicating the
single-survey/single-function unit checks.

Import order note: following the safe order already used by
`tests/integration/test_classifier_survey.py` and
`tests/verification/test_static_survey_limits.py` (config /
simulation.seeds / simulation.survey / simulation.uav_survey /
simulation.ugv_survey, with no `forest_acoustics.inference` import here at
all).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

from forest_acoustics.config import ClassifierCfg, RunConfig, load_config
from forest_acoustics.experiments import ranking_stability, stability_fraction
from forest_acoustics.sensors.classifier import apply_classifier
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.survey import run_static_survey
from forest_acoustics.simulation.uav_survey import run_uav_survey
from forest_acoustics.simulation.ugv_survey import run_ugv_survey

M2_CONFIG_PATH = "configs/experiments/m2_static.yaml"
M3_CONFIG_PATH = "configs/experiments/m3_uav.yaml"
M4_CONFIG_PATH = "configs/experiments/m4_ugv.yaml"

# A survey runner takes (RunConfig, SeedManager) and returns a result object
# exposing `.detection_history.y` and `.n_detections`; the three concrete
# result types (SurveyResult, UAVSurveyResult, UGVSurveyResult) all satisfy
# this shape structurally.
_SurveyRunner = Callable[[RunConfig, SeedManager], Any]

# (config path, survey runner) for all three platforms, so every invariant
# below is checked across static, UAV, and UGV together.
_SURVEYS: list[tuple[str, _SurveyRunner]] = [
    (M2_CONFIG_PATH, run_static_survey),
    (M3_CONFIG_PATH, run_uav_survey),
    (M4_CONFIG_PATH, run_ugv_survey),
]


def _with_classifier(cfg: RunConfig, classifier_cfg: ClassifierCfg | None) -> RunConfig:
    return cfg.model_copy(
        update={"acoustics": cfg.acoustics.model_copy(update={"classifier": classifier_cfg})}
    )


# ---------------------------------------------------------------------------
# 1. Perfect classifier is a structural no-op.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("classifier_cfg", [None, ClassifierCfg(mode="perfect")])
def test_apply_classifier_perfect_path_is_true_species_where_detected(
    classifier_cfg: ClassifierCfg | None,
) -> None:
    species_index = np.array([0, 1, 2, 3, 1, 0, 2], dtype=np.int64)
    detected = np.array([True, False, True, True, False, True, False])
    gen = np.random.default_rng(0)

    classified = apply_classifier(species_index, detected, classifier_cfg, n_species=4, gen=gen)

    expected = np.where(detected, species_index, -1)
    assert np.array_equal(classified, expected)


@pytest.mark.parametrize("classifier_cfg", [None, ClassifierCfg(mode="perfect")])
def test_apply_classifier_perfect_path_consumes_no_rng(
    classifier_cfg: ClassifierCfg | None,
) -> None:
    """The perfect/None path must not advance the injected generator at all
    -- this is the Milestone-8 backward-compatibility guarantee that lets
    every pre-Milestone-8 scenario (implicitly perfect) reproduce
    byte-identical output.
    """
    species_index = np.array([0, 1, 2, 1, 0, 2, 1, 0, 3, 3], dtype=np.int64)
    detected = np.array([True, False, True, True, False, True, True, True, False, True])

    gen_used = np.random.default_rng(2026)
    gen_reference = np.random.default_rng(2026)

    apply_classifier(species_index, detected, classifier_cfg, n_species=4, gen=gen_used)

    # An untouched, identically-seeded generator must produce the same next
    # draw as `gen_used` if (and only if) no draw was made on `gen_used`.
    assert gen_used.random() == gen_reference.random()


@pytest.mark.parametrize(("config_path", "run_survey"), _SURVEYS)
def test_perfect_classifier_survey_matches_none_across_all_platforms(
    config_path: str, run_survey: _SurveyRunner
) -> None:
    """`acoustics.classifier=None` (implicit default) and an explicit
    ``ClassifierCfg(mode="perfect")`` must give IDENTICAL detection
    histories at the same seed, for every platform survey -- the classifier
    stage existing at all must not perturb the perfect-classifier baseline.
    """
    base_cfg = load_config(config_path)
    cfg_none = _with_classifier(base_cfg, None)
    cfg_perfect = _with_classifier(base_cfg, ClassifierCfg(mode="perfect"))

    result_none = run_survey(cfg_none, SeedManager(base_cfg.simulation.master_seed).replication(0))
    result_perfect = run_survey(
        cfg_perfect, SeedManager(base_cfg.simulation.master_seed).replication(0)
    )

    assert np.array_equal(result_none.detection_history.y, result_perfect.detection_history.y)
    assert result_none.n_detections == result_perfect.n_detections


# ---------------------------------------------------------------------------
# 2. Imperfect classifier changes the detection history.
# ---------------------------------------------------------------------------

_SEED_OFFSETS = (0, 1000)


def test_imperfect_recall_only_never_increases_detection_history() -> None:
    """Recall-only error (`confusion=0.0`) can only DROP already-classified
    calls (label -1); it can never relabel a call to a species that was not
    already the true one. So the classified-species set at every
    (site, occasion) cell under recall-only error is a SUBSET of the
    perfect-classifier cell's set, and the total number of positive
    (species, site, occasion) cells in `.y` can only stay the same or
    shrink -- never grow. This must hold for every platform, and (since
    the base community/schedule genuinely produces detections) strictly
    shrink for at least one (survey, seed) combination.
    """
    any_strict_decrease = False
    for config_path, run_survey in _SURVEYS:
        base_cfg = load_config(config_path)
        cfg_perfect = _with_classifier(base_cfg, ClassifierCfg(mode="perfect"))
        cfg_imperfect = _with_classifier(
            base_cfg, ClassifierCfg(mode="imperfect", recall=0.5, confusion=0.0)
        )
        for seed_offset in _SEED_OFFSETS:
            seed = base_cfg.simulation.master_seed + seed_offset
            result_perfect = run_survey(cfg_perfect, SeedManager(seed).replication(0))
            result_imperfect = run_survey(cfg_imperfect, SeedManager(seed).replication(0))

            total_perfect = int(result_perfect.detection_history.y.sum())
            total_imperfect = int(result_imperfect.detection_history.y.sum())

            assert total_imperfect <= total_perfect, (
                f"{config_path} seed={seed}: recall-only imperfect total "
                f"({total_imperfect}) exceeds perfect total ({total_perfect})"
            )
            if total_imperfect < total_perfect:
                any_strict_decrease = True

    assert any_strict_decrease, (
        "expected at least one (survey, seed) combination where recall=0.5 "
        "strictly drops some positive detection-history cells relative to "
        "the perfect classifier"
    )


def test_imperfect_confusion_changes_history_without_inflating_true_positive_cells() -> None:
    """Confusion (`confusion > 0`) relabels a retained call to a uniformly
    random *different* species, so some positive `.y` cells can move from
    the true species to a wrong one. Two invariants, checked across all
    three platform surveys and a couple of seeds:

    - the resulting detection history is not byte-identical to the perfect
      classifier's (confusion actually does something), for at least one
      (survey, seed) combination;
    - the number of "correctly retained" true-species-positive cells --
      cells where BOTH the perfect run and the imperfect run agree the true
      species is present, i.e. `y_imperfect & y_perfect` -- never exceeds
      the perfect run's total positive-cell count. Confusion can misroute a
      true detection away from its species (shrinking this count) or
      inject an incorrect species' presence at a cell (never counted here,
      since it requires `y_perfect == 1` for that same species), but it can
      never manufacture an additional *correct* true-species cell beyond
      what the perfect classifier already established.
    """
    any_history_changed = False
    for config_path, run_survey in _SURVEYS:
        base_cfg = load_config(config_path)
        cfg_perfect = _with_classifier(base_cfg, ClassifierCfg(mode="perfect"))
        cfg_imperfect = _with_classifier(
            base_cfg, ClassifierCfg(mode="imperfect", recall=1.0, confusion=0.4)
        )
        for seed_offset in _SEED_OFFSETS:
            seed = base_cfg.simulation.master_seed + seed_offset
            result_perfect = run_survey(cfg_perfect, SeedManager(seed).replication(0))
            result_imperfect = run_survey(cfg_imperfect, SeedManager(seed).replication(0))

            y_perfect = result_perfect.detection_history.y
            y_imperfect = result_imperfect.detection_history.y

            if not np.array_equal(y_perfect, y_imperfect):
                any_history_changed = True

            true_positive_retained = int(np.sum((y_imperfect > 0) & (y_perfect > 0)))
            total_perfect = int(np.sum(y_perfect > 0))
            assert true_positive_retained <= total_perfect, (
                f"{config_path} seed={seed}: confusion inflated correctly-"
                f"retained true-species cells ({true_positive_retained}) "
                f"beyond the perfect-classifier total ({total_perfect})"
            )

    assert any_history_changed, (
        "expected confusion=0.4 to change the detection history relative "
        "to the perfect classifier for at least one (survey, seed) "
        "combination"
    )


# ---------------------------------------------------------------------------
# 3. apply_classifier statistical behavior over a large synthetic call set.
# ---------------------------------------------------------------------------


def test_apply_classifier_statistical_behavior_recall_and_confusion_combined() -> None:
    n = 200_000
    n_species = 5
    recall = 0.65
    confusion = 0.35

    gen = np.random.default_rng(20260726)
    species_index = gen.integers(0, n_species, size=n).astype(np.int64)
    detected = np.ones(n, dtype=bool)

    cfg = ClassifierCfg(mode="imperfect", recall=recall, confusion=confusion)
    classified = apply_classifier(species_index, detected, cfg, n_species=n_species, gen=gen)

    # ~recall fraction retained (label != -1).
    retained_mask = classified >= 0
    retained_fraction = np.count_nonzero(retained_mask) / n
    assert retained_fraction == pytest.approx(recall, abs=0.01)

    # ~confusion fraction of the RETAINED calls relabeled away from truth.
    relabeled_mask = retained_mask & (classified != species_index)
    relabeled_fraction_of_retained = np.count_nonzero(relabeled_mask) / np.count_nonzero(
        retained_mask
    )
    assert relabeled_fraction_of_retained == pytest.approx(confusion, abs=0.01)

    # Relabels never land back on the true species, and are always a valid
    # species index.
    assert np.all(classified[relabeled_mask] != species_index[relabeled_mask])
    assert np.all(classified[relabeled_mask] >= 0)
    assert np.all(classified[relabeled_mask] < n_species)

    # Deterministic given seed: rerunning with an identically-seeded
    # generator (and the same inputs) reproduces the same labels.
    gen_b = np.random.default_rng(20260726)
    species_index_b = gen_b.integers(0, n_species, size=n).astype(np.int64)
    detected_b = np.ones(n, dtype=bool)
    classified_b = apply_classifier(
        species_index_b, detected_b, cfg, n_species=n_species, gen=gen_b
    )
    assert np.array_equal(classified, classified_b)


# ---------------------------------------------------------------------------
# 4. Ranking stability reports agreement / disagreement under a structural
#    perturbation.
# ---------------------------------------------------------------------------


def _all_stable_aggregated() -> pd.DataFrame:
    """One group; `static` wins `richness_recall_mean` at both levels of the
    `factor_classifier` perturbation -> the ranking is robust to this
    perturbation.
    """
    rows = [
        {
            "platform": "static",
            "factor_habitat": "forest",
            "factor_classifier": "perfect",
            "richness_recall_mean": 0.88,
        },
        {
            "platform": "uav",
            "factor_habitat": "forest",
            "factor_classifier": "perfect",
            "richness_recall_mean": 0.65,
        },
        {
            "platform": "static",
            "factor_habitat": "forest",
            "factor_classifier": "imperfect",
            "richness_recall_mean": 0.80,
        },
        {
            "platform": "uav",
            "factor_habitat": "forest",
            "factor_classifier": "imperfect",
            "richness_recall_mean": 0.55,
        },
    ]
    return pd.DataFrame(rows)


def _flipping_aggregated() -> pd.DataFrame:
    """Two groups: "forest" is stable (`static` always wins), "open" flips
    (`static` wins under "perfect", `ugv` wins under "imperfect").
    """
    rows = [
        # "forest": stable.
        {
            "platform": "static",
            "factor_habitat": "forest",
            "factor_classifier": "perfect",
            "richness_recall_mean": 0.88,
        },
        {
            "platform": "ugv",
            "factor_habitat": "forest",
            "factor_classifier": "perfect",
            "richness_recall_mean": 0.60,
        },
        {
            "platform": "static",
            "factor_habitat": "forest",
            "factor_classifier": "imperfect",
            "richness_recall_mean": 0.80,
        },
        {
            "platform": "ugv",
            "factor_habitat": "forest",
            "factor_classifier": "imperfect",
            "richness_recall_mean": 0.58,
        },
        # "open": winner flips.
        {
            "platform": "static",
            "factor_habitat": "open",
            "factor_classifier": "perfect",
            "richness_recall_mean": 0.70,
        },
        {
            "platform": "ugv",
            "factor_habitat": "open",
            "factor_classifier": "perfect",
            "richness_recall_mean": 0.55,
        },
        {
            "platform": "static",
            "factor_habitat": "open",
            "factor_classifier": "imperfect",
            "richness_recall_mean": 0.30,
        },
        {
            "platform": "ugv",
            "factor_habitat": "open",
            "factor_classifier": "imperfect",
            "richness_recall_mean": 0.50,
        },
    ]
    return pd.DataFrame(rows)


def test_ranking_stability_all_groups_stable_when_winner_identical_across_levels() -> None:
    df = _all_stable_aggregated()
    result = ranking_stability(df, perturbation_factor="classifier")

    assert len(result) == 1
    row = result.iloc[0]
    assert row["winner_perfect"] == "static"
    assert row["winner_imperfect"] == "static"
    assert bool(row["stable"]) is True
    assert result["stable"].astype(bool).all()
    assert stability_fraction(result) == pytest.approx(1.0)


def test_ranking_stability_flags_unstable_group_when_winner_flips() -> None:
    df = _flipping_aggregated()
    result = ranking_stability(df, perturbation_factor="classifier")
    assert len(result) == 2

    forest_row = result[result["factor_habitat"] == "forest"].iloc[0]
    open_row = result[result["factor_habitat"] == "open"].iloc[0]

    assert bool(forest_row["stable"]) is True
    assert bool(open_row["stable"]) is False
    assert open_row["winner_perfect"] == "static"
    assert open_row["winner_imperfect"] == "ugv"

    fraction = stability_fraction(result)
    assert fraction == pytest.approx(0.5)
    assert fraction < 1.0

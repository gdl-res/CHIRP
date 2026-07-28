"""Integration tests for the Milestone-8 config-gated classifier stage wired
into all three surveys (`run_static_survey`, `run_uav_survey`,
`run_ugv_survey`).

Verifies:
- ``cfg.acoustics.classifier is None`` (the implicit default) produces
  byte-identical results to an explicit ``ClassifierCfg(mode="perfect")``,
  for every survey.
- an imperfect classifier (``recall < 1``) never increases the total number
  of detections recorded in the aggregated detection history relative to the
  perfect-classifier run, for every survey.
"""

from __future__ import annotations

import numpy as np

from forest_acoustics.config import ClassifierCfg, RunConfig, load_config
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.survey import run_static_survey
from forest_acoustics.simulation.uav_survey import run_uav_survey
from forest_acoustics.simulation.ugv_survey import run_ugv_survey

M2_CONFIG_PATH = "configs/experiments/m2_static.yaml"
M3_CONFIG_PATH = "configs/experiments/m3_uav.yaml"
M4_CONFIG_PATH = "configs/experiments/m4_ugv.yaml"


def _with_classifier(cfg: RunConfig, classifier_cfg: ClassifierCfg | None) -> RunConfig:
    return cfg.model_copy(
        update={"acoustics": cfg.acoustics.model_copy(update={"classifier": classifier_cfg})}
    )


# ---------------------------------------------------------------------------
# None vs. explicit perfect: byte-identical for every survey.
# ---------------------------------------------------------------------------


def test_static_survey_none_classifier_matches_explicit_perfect() -> None:
    base_cfg = load_config(M2_CONFIG_PATH)
    cfg_none = _with_classifier(base_cfg, None)
    cfg_perfect = _with_classifier(base_cfg, ClassifierCfg(mode="perfect"))

    result_none = run_static_survey(
        cfg_none, SeedManager(base_cfg.simulation.master_seed).replication(0)
    )
    result_perfect = run_static_survey(
        cfg_perfect, SeedManager(base_cfg.simulation.master_seed).replication(0)
    )

    assert np.array_equal(result_none.detection_history.y, result_perfect.detection_history.y)
    assert result_none.n_detections == result_perfect.n_detections
    assert result_none.n_calls == result_perfect.n_calls


def test_uav_survey_none_classifier_matches_explicit_perfect() -> None:
    base_cfg = load_config(M3_CONFIG_PATH)
    cfg_none = _with_classifier(base_cfg, None)
    cfg_perfect = _with_classifier(base_cfg, ClassifierCfg(mode="perfect"))

    result_none = run_uav_survey(
        cfg_none, SeedManager(base_cfg.simulation.master_seed).replication(0)
    )
    result_perfect = run_uav_survey(
        cfg_perfect, SeedManager(base_cfg.simulation.master_seed).replication(0)
    )

    assert np.array_equal(result_none.detection_history.y, result_perfect.detection_history.y)
    assert result_none.n_detections == result_perfect.n_detections
    assert result_none.n_calls == result_perfect.n_calls


def test_ugv_survey_none_classifier_matches_explicit_perfect() -> None:
    base_cfg = load_config(M4_CONFIG_PATH)
    cfg_none = _with_classifier(base_cfg, None)
    cfg_perfect = _with_classifier(base_cfg, ClassifierCfg(mode="perfect"))

    result_none = run_ugv_survey(
        cfg_none, SeedManager(base_cfg.simulation.master_seed).replication(0)
    )
    result_perfect = run_ugv_survey(
        cfg_perfect, SeedManager(base_cfg.simulation.master_seed).replication(0)
    )

    assert np.array_equal(result_none.detection_history.y, result_perfect.detection_history.y)
    assert result_none.n_detections == result_perfect.n_detections
    assert result_none.n_calls == result_perfect.n_calls


# ---------------------------------------------------------------------------
# Perfect-default is unaffected by the "classifier" stream even existing:
# running the *unmodified* base config (implicit None) must match a run
# where the classifier stream is exercised by another scenario -- i.e. the
# base config's own results are unchanged from before Milestone 8. This is
# effectively covered by the existing deterministic tests in
# test_survey.py / test_uav_survey.py / test_ugv_survey.py (unmodified), so
# here we only check the imperfect-vs-perfect comparison below.
# ---------------------------------------------------------------------------


def test_static_survey_imperfect_classifier_does_not_increase_total_detections() -> None:
    base_cfg = load_config(M2_CONFIG_PATH)
    cfg_perfect = _with_classifier(base_cfg, ClassifierCfg(mode="perfect"))
    cfg_imperfect = _with_classifier(base_cfg, ClassifierCfg(mode="imperfect", recall=0.5))

    result_perfect = run_static_survey(
        cfg_perfect, SeedManager(base_cfg.simulation.master_seed).replication(0)
    )
    result_imperfect = run_static_survey(
        cfg_imperfect, SeedManager(base_cfg.simulation.master_seed).replication(0)
    )

    # `n_detections` counts *acoustic* detections and is unaffected by the
    # classifier stage (see survey.py docstring); the classifier only
    # changes which species labels the aggregated `y` history credits.
    assert result_imperfect.n_detections == result_perfect.n_detections

    total_y_perfect = int(result_perfect.detection_history.y.sum())
    total_y_imperfect = int(result_imperfect.detection_history.y.sum())
    assert total_y_imperfect <= total_y_perfect


def test_uav_survey_imperfect_classifier_does_not_increase_total_detections() -> None:
    base_cfg = load_config(M3_CONFIG_PATH)
    cfg_perfect = _with_classifier(base_cfg, ClassifierCfg(mode="perfect"))
    cfg_imperfect = _with_classifier(base_cfg, ClassifierCfg(mode="imperfect", recall=0.5))

    result_perfect = run_uav_survey(
        cfg_perfect, SeedManager(base_cfg.simulation.master_seed).replication(0)
    )
    result_imperfect = run_uav_survey(
        cfg_imperfect, SeedManager(base_cfg.simulation.master_seed).replication(0)
    )

    assert result_imperfect.n_detections == result_perfect.n_detections

    total_y_perfect = int(result_perfect.detection_history.y.sum())
    total_y_imperfect = int(result_imperfect.detection_history.y.sum())
    assert total_y_imperfect <= total_y_perfect


def test_ugv_survey_imperfect_classifier_does_not_increase_total_detections() -> None:
    base_cfg = load_config(M4_CONFIG_PATH)
    cfg_perfect = _with_classifier(base_cfg, ClassifierCfg(mode="perfect"))
    cfg_imperfect = _with_classifier(base_cfg, ClassifierCfg(mode="imperfect", recall=0.5))

    result_perfect = run_ugv_survey(
        cfg_perfect, SeedManager(base_cfg.simulation.master_seed).replication(0)
    )
    result_imperfect = run_ugv_survey(
        cfg_imperfect, SeedManager(base_cfg.simulation.master_seed).replication(0)
    )

    assert result_imperfect.n_detections == result_perfect.n_detections

    total_y_perfect = int(result_perfect.detection_history.y.sum())
    total_y_imperfect = int(result_imperfect.detection_history.y.sum())
    assert total_y_imperfect <= total_y_perfect

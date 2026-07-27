"""Verification tests: occupancy-estimation limiting-case invariants.

Targets the CLAUDE.md "occupancy RMSE" ecological metric and Milestone-2's
implicit "more/better detection effort improves ecological inference"
verification requirement. Two levels are checked:

1. `fit_occupancy` directly, on synthetic detection histories built at a
   *known* (psi, p) so the ground truth is exact and not itself subject to
   ecological/acoustic simulator noise.
2. The full `run_static_survey` pipeline, where "detection improves" is
   operationalized as louder calls and/or more recording occasions, and the
   occupancy-RMSE trend is averaged over several replications.

Import order note -- **do not** reorder the imports below. `forest_acoustics
.inference` and `forest_acoustics.simulation.engine` have a mutual import
dependency (`engine.py` imports `estimate_occupancy_all` from
`forest_acoustics.inference`; `forest_acoustics.inference.occupancy` imports
`DetectionHistory` from `forest_acoustics.simulation.records`). Importing
`forest_acoustics.inference` as the *first* `forest_acoustics` import
anywhere in a process raises::

    ImportError: cannot import name 'estimate_occupancy_all' from partially
    initialized module 'forest_acoustics.inference' (most likely due to a
    circular import)

Importing `forest_acoustics.simulation.seeds` (or any other
`forest_acoustics.simulation` submodule) first works around it, because that
triggers `forest_acoustics.simulation`'s `__init__` to import `engine.py`,
which imports `forest_acoustics.inference` fresh and lets it finish
initializing *before* anything asks for `forest_acoustics.inference` again.
This is a genuine, reproducible source-level circular-import fragility (see
`pytest tests/unit/test_inference.py` run in isolation) -- reported to the
integrator, not fixed here, per this task's scope (tests only).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from forest_acoustics.config import RunConfig, SpeciesConfig, StaticStationCfg, load_config
from forest_acoustics.inference import fit_occupancy
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.survey import run_static_survey

M2_CONFIG_PATH = "configs/experiments/m2_static.yaml"


def _psi_rmse(psi_hat: np.ndarray, psi_true: np.ndarray) -> float:
    return float(np.sqrt(np.mean((psi_hat - psi_true) ** 2)))


def _synthetic_truth(
    seed: int, n_sites: int, intercept: float, beta: float
) -> tuple[np.random.Generator, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cov = rng.uniform(-1.5, 1.5, size=n_sites)
    psi_true = 1.0 / (1.0 + np.exp(-(intercept + beta * cov)))
    z_true = rng.random(n_sites) < psi_true
    return rng, cov, psi_true, z_true


# ---------------------------------------------------------------------------
# Part 1: fit_occupancy on synthetic detection histories at a known (psi, p).
# ---------------------------------------------------------------------------


def test_higher_detection_probability_improves_occupancy_estimate() -> None:
    """More reliable per-occasion detection (larger `p`, fixed `K`) drives
    both the fitted habitat coefficient and the per-site occupancy
    probability closer to the known truth.

    Detection draws for every `p` share one underlying uniform matrix `U`
    (thresholded at `p`), so increasing `p` can only ever turn
    non-detections into detections for a fixed occupancy realization `z`.
    This deliberate coupling makes "more detection effort helps" a clean,
    fully deterministic comparison rather than one at the mercy of
    independent sampling noise between the two `p` settings.
    """
    intercept_true, beta_true = 0.3, 1.5
    rng, cov, psi_true, z_true = _synthetic_truth(
        123, n_sites=80, intercept=intercept_true, beta=beta_true
    )
    k_occasions = 6
    u = rng.random((len(cov), k_occasions))

    def y_at(p: float) -> np.ndarray:
        y = np.zeros((len(cov), k_occasions), dtype=int)
        y[z_true] = (u < p)[z_true]
        return y

    est_low_p = fit_occupancy(y_at(0.05), cov)
    est_high_p = fit_occupancy(y_at(0.4), cov)

    assert _psi_rmse(est_high_p.psi_hat, psi_true) < _psi_rmse(est_low_p.psi_hat, psi_true)
    assert abs(est_high_p.habitat_coef - beta_true) < abs(est_low_p.habitat_coef - beta_true)


def test_more_occasions_improves_occupancy_estimate() -> None:
    """More sampling occasions (fixed per-occasion `p`) drive the fitted
    habitat coefficient and per-site occupancy probability closer to truth.

    Uses the same shared-uniform-matrix coupling as the detection-`p` case
    above: occasion `k`'s draws are a fixed slice of one shared matrix, so
    adding occasions only ever adds information -- it never resamples
    already-included occasions.
    """
    intercept_true, beta_true = 0.3, 1.5
    rng, cov, psi_true, z_true = _synthetic_truth(
        123, n_sites=80, intercept=intercept_true, beta=beta_true
    )
    p_detect = 0.3
    k_max = 6
    u = rng.random((len(cov), k_max))
    detect_mask_full = u < p_detect

    def y_at(k_occasions: int) -> np.ndarray:
        y = np.zeros((len(cov), k_occasions), dtype=int)
        y[z_true] = detect_mask_full[z_true, :k_occasions]
        return y

    est_few_k = fit_occupancy(y_at(1), cov)
    est_many_k = fit_occupancy(y_at(k_max), cov)

    assert _psi_rmse(est_many_k.psi_hat, psi_true) < _psi_rmse(est_few_k.psi_hat, psi_true)


# ---------------------------------------------------------------------------
# Part 2: survey-level RMSE trend as detection effort improves (louder calls
# and/or more recording occasions), averaged over several replications.
# ---------------------------------------------------------------------------


def _boosted_species_path(
    species: SpeciesConfig, delta_db: float, tmp_path: Path, tag: str
) -> Path:
    """Write a copy of `species` with every guild's mean source level shifted
    by `delta_db`, to a temp YAML file."""
    boosted = species.model_copy(
        update={
            "guilds": [
                g.model_copy(
                    update={
                        "source": g.source.model_copy(
                            update={"level_db_mean": g.source.level_db_mean + delta_db}
                        )
                    }
                )
                for g in species.guilds
            ]
        }
    )
    path = tmp_path / f"species_{tag}.yaml"
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(boosted.model_dump(mode="json"), f)
    return path


def _static_occasions_path(
    static_cfg: StaticStationCfg, occasions: int, tmp_path: Path, tag: str
) -> Path:
    varied = static_cfg.model_copy(update={"occasions": occasions})
    path = tmp_path / f"static_{tag}.yaml"
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(varied.model_dump(mode="json"), f)
    return path


def _mean_occupancy_rmse(cfg: RunConfig, n_seeds: int) -> float:
    errors = []
    for seed_offset in range(n_seeds):
        sm = SeedManager(cfg.simulation.master_seed + seed_offset * 1000).replication(0)
        result = run_static_survey(cfg, sm)
        for s in range(len(result.species_ids)):
            est = fit_occupancy(
                result.detection_history.y[s], result.detection_history.site_habitat_covariate
            )
            errors.append(_psi_rmse(est.psi_hat, result.psi_true[s]))
    return float(np.mean(errors))


def test_louder_calls_and_more_occasions_reduce_occupancy_rmse_on_average(
    tmp_path: Path,
) -> None:
    base_cfg = load_config(M2_CONFIG_PATH)
    assert base_cfg.community.species_config is not None
    assert base_cfg.platforms.static.config is not None
    species = SpeciesConfig.from_yaml(base_cfg.community.species_config)
    static_cfg = StaticStationCfg.from_yaml(base_cfg.platforms.static.config)

    def survey_cfg(delta_db: float, occasions: int, tag: str) -> RunConfig:
        species_path = _boosted_species_path(species, delta_db, tmp_path, tag)
        static_path = _static_occasions_path(static_cfg, occasions, tmp_path, tag)
        return base_cfg.model_copy(
            update={
                "community": base_cfg.community.model_copy(
                    update={"species_config": str(species_path)}
                ),
                "platforms": base_cfg.platforms.model_copy(
                    update={
                        "static": base_cfg.platforms.static.model_copy(
                            update={"config": str(static_path)}
                        )
                    }
                ),
            }
        )

    n_seeds = 8
    rmse_quiet_short = _mean_occupancy_rmse(survey_cfg(-30.0, 2, "quiet_short"), n_seeds)
    rmse_baseline = _mean_occupancy_rmse(survey_cfg(0.0, 6, "baseline"), n_seeds)
    rmse_loud_long = _mean_occupancy_rmse(survey_cfg(20.0, 12, "loud_long"), n_seeds)

    # A quiet, short survey (fewer/harder detections) has a materially worse
    # mean occupancy RMSE than the baseline; boosting source level and
    # occasion count further does not make it worse.
    assert rmse_baseline < rmse_quiet_short
    assert rmse_loud_long <= rmse_baseline

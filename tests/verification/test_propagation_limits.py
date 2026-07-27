"""Verification tests: acoustic-propagation limiting-case invariants.

Targets CLAUDE.md's "Verification tests" requirement ("received level
decreases monotonically with distance") plus the per-loss-term monotonicity
and decibel-power-combination invariants documented in
`forest_acoustics.acoustics.attenuation`/`.propagation`/`.masking`.

These checks are deliberately directional/bound checks (monotonicity,
limiting values) rather than exact-magnitude regression checks -- see
`tests/unit/test_acoustics.py` for exact-value unit tests of the same
functions. Everything here is fully deterministic (no random seeds needed
for the propagation math itself; `combine_levels_db` sanity uses a seeded
`Generator` only to exercise many input pairs at once).
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.acoustics import (
    atmospheric_loss_db,
    combine_levels_db,
    received_level_db,
    spreading_loss_db,
    vegetation_loss_db,
)

_DISTANCES_M = np.array([1.0, 5.0, 20.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0])

# (spreading_exponent_db, air_coef_db_per_m, veg_coef_db_per_m, canopy_cover)
# combinations spanning: pure spherical spreading, pure cylindrical
# spreading, spreading+atmospheric only, spreading+vegetation only, and all
# three loss terms together.
_PROPAGATION_SETTINGS = [
    (20.0, 0.0, 0.0, 0.0),
    (10.0, 0.0, 0.0, 0.0),
    (20.0, 0.02, 0.0, 0.0),
    (20.0, 0.0, 0.05, 0.6),
    (20.0, 0.01, 0.03, 0.9),
]


# ---------------------------------------------------------------------------
# Distance monotonicity of the combined received-level model.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spreading_exponent_db,air_coef_db_per_m,veg_coef_db_per_m,canopy_cover",
    _PROPAGATION_SETTINGS,
)
def test_received_level_strictly_decreases_with_distance(
    spreading_exponent_db: float,
    air_coef_db_per_m: float,
    veg_coef_db_per_m: float,
    canopy_cover: float,
) -> None:
    """Deterministic (`stochastic_sd_db=0`) received level must strictly
    decrease as source-sensor distance increases, for every loss-term
    combination -- with and without atmospheric/vegetation attenuation.
    """
    level = received_level_db(
        90.0,
        _DISTANCES_M,
        spreading_exponent_db=spreading_exponent_db,
        air_coef_db_per_m=air_coef_db_per_m,
        veg_coef_db_per_m=veg_coef_db_per_m,
        canopy_cover=canopy_cover,
        gen=None,
        stochastic_sd_db=0.0,
    )
    assert np.all(np.diff(level) < 0.0)


# ---------------------------------------------------------------------------
# Each independently-testable loss term is monotone non-decreasing in r.
# ---------------------------------------------------------------------------


def test_spreading_loss_monotone_non_decreasing_in_distance() -> None:
    loss = spreading_loss_db(_DISTANCES_M, exponent_db=20.0)
    assert np.all(np.diff(loss) >= 0.0)


def test_atmospheric_loss_monotone_non_decreasing_in_distance() -> None:
    loss = atmospheric_loss_db(_DISTANCES_M, coef_db_per_m=0.015)
    assert np.all(np.diff(loss) >= 0.0)


def test_vegetation_loss_monotone_non_decreasing_in_distance() -> None:
    loss = vegetation_loss_db(_DISTANCES_M, veg_coef_db_per_m=0.04, canopy_cover=0.5)
    assert np.all(np.diff(loss) >= 0.0)


# ---------------------------------------------------------------------------
# combine_levels_db: power-sum sanity.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("level_db", [0.0, 40.0, 70.0, 100.0])
def test_combine_levels_db_equal_levels_add_about_3_02_db(level_db: float) -> None:
    combined = float(combine_levels_db(level_db, level_db))
    assert combined == pytest.approx(level_db + 10.0 * np.log10(2.0), abs=1e-9)
    assert combined == pytest.approx(level_db + 3.0103, abs=1e-3)


def test_combine_levels_db_neg_inf_is_no_op() -> None:
    for level_db in (-10.0, 0.0, 55.0, 120.0):
        assert float(combine_levels_db(level_db, float("-inf"))) == pytest.approx(level_db)
        assert float(combine_levels_db(float("-inf"), level_db)) == pytest.approx(level_db)


def test_combine_levels_db_result_never_below_max_input() -> None:
    rng = np.random.default_rng(0)
    a = rng.uniform(-20.0, 100.0, size=200)
    b = rng.uniform(-20.0, 100.0, size=200)
    combined = combine_levels_db(a, b)
    assert np.all(combined >= np.maximum(a, b) - 1e-9)


# ---------------------------------------------------------------------------
# Vegetation/canopy-cover effect: more cover -> more vegetation loss -> lower
# received level, monotone in cover.
# ---------------------------------------------------------------------------


def test_higher_canopy_cover_gives_more_vegetation_loss_and_lower_received_level() -> None:
    r_m = 300.0
    covers = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

    losses = np.array(
        [float(vegetation_loss_db(r_m, veg_coef_db_per_m=0.03, canopy_cover=c)) for c in covers]
    )
    assert np.all(np.diff(losses) >= 0.0)

    levels = np.array(
        [
            float(
                received_level_db(
                    95.0,
                    r_m,
                    spreading_exponent_db=20.0,
                    air_coef_db_per_m=0.0,
                    veg_coef_db_per_m=0.03,
                    canopy_cover=c,
                    gen=None,
                    stochastic_sd_db=0.0,
                )
            )
            for c in covers
        ]
    )
    assert np.all(np.diff(levels) <= 0.0)
    assert levels[0] > levels[-1]

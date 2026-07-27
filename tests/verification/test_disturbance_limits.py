"""Verification tests: behavioral-disturbance limiting-case invariants
(math-model doc §7; CLAUDE.md "Disturbance implementation" verification
bullets).

Targets, verbatim, CLAUDE.md's disturbance "Tests must verify" list:

- zero disturbance amplitude leaves calling unchanged;
- recovery approaches baseline at long elapsed time;
- larger recovery time slows return to baseline;
- disturbance decreases with distance;
- repeated exposures do not create invalid negative call rates.

Every check here is rooted in the actual shipped Milestone-3 scenario
disturbance config (``configs/experiments/m3_uav.yaml``'s
``disturbance:`` block, ``suppression_amplitude=0.6``, ``radius_m=40``,
``recovery_time_s=300``), complementing (not duplicating)
``tests/unit/test_disturbance.py``'s function-level, ad hoc-parameter
coverage of the same equations: this module re-establishes the acceptance
criteria against the real configuration a scenario run would actually use,
and adds a repeated-exposure (two sequential platform visits) check and a
wide-sweep bounds check that the unit-test layer does not construct.

Import order note: imports ``forest_acoustics.config`` before
``forest_acoustics.disturbance``/``forest_acoustics.simulation.records``,
matching every other file in this directory's practice of never letting
``forest_acoustics.inference`` be the first ``forest_acoustics`` import in a
process (see ``tests/verification/test_occupancy_recovery.py``'s module
docstring) -- moot here in isolation since this file never imports
``forest_acoustics.inference`` at all, but kept consistent for safety when
run as part of the full suite.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.config import DisturbanceCfg, load_config
from forest_acoustics.disturbance import (
    apply_suppression,
    exposure_factor,
    horizontal_decay,
    recovery_multiplier,
    suppression_probability,
)
from forest_acoustics.simulation.records import CallSet

M3_CONFIG_PATH = "configs/experiments/m3_uav.yaml"
SPECIES_IDS = ["test_species"]


def _m3_disturbance_cfg(**overrides: float | bool) -> DisturbanceCfg:
    """The real Milestone-3 scenario's `DisturbanceCfg`, optionally perturbed."""
    cfg = load_config(M3_CONFIG_PATH).disturbance
    if overrides:
        cfg = cfg.model_copy(update=overrides)
    return cfg


def _make_calls(
    n: int,
    x_m: np.ndarray | float,
    t_s: np.ndarray | float,
    z_m: np.ndarray | float = 5.0,
) -> CallSet:
    return CallSet(
        species_index=np.zeros(n, dtype=np.int64),
        source_id=np.arange(n, dtype=np.int64),
        t_s=np.broadcast_to(np.asarray(t_s, dtype=np.float64), (n,)).copy(),
        x_m=np.broadcast_to(np.asarray(x_m, dtype=np.float64), (n,)).copy(),
        y_m=np.zeros(n),
        z_m=np.broadcast_to(np.asarray(z_m, dtype=np.float64), (n,)).copy(),
        level_db=np.full(n, 80.0),
        center_frequency_hz=np.full(n, 2000.0),
        bandwidth_hz=np.full(n, 500.0),
        duration_s=np.full(n, 1.0),
        species_ids=SPECIES_IDS,
    )


# ---------------------------------------------------------------------------
# "Zero disturbance amplitude leaves calling unchanged."
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"suppression_amplitude": 0.0},
        {"enabled": False},
        {"behavioral_suppression": False},
    ],
    ids=["zero-amplitude", "disturbance-disabled", "behavioral-suppression-disabled"],
)
def test_no_op_conditions_leave_calls_unchanged(overrides: dict[str, float | bool]) -> None:
    cfg = _m3_disturbance_cfg(**overrides)
    calls = _make_calls(n=50, x_m=np.linspace(0.0, 100.0, 50), t_s=np.linspace(0.0, 500.0, 50))
    gen = np.random.default_rng(0)

    out = apply_suppression(calls, 0.0, 0.0, 5.0, arrival_time_s=0.0, cfg=cfg, gen=gen)

    assert len(out) == len(calls)
    np.testing.assert_array_equal(out.t_s, calls.t_s)
    np.testing.assert_array_equal(out.x_m, calls.x_m)
    np.testing.assert_array_equal(out.source_id, calls.source_id)


# ---------------------------------------------------------------------------
# "Recovery approaches baseline at long elapsed time" / "== 1-A at elapsed 0".
# ---------------------------------------------------------------------------


def test_recovery_multiplier_at_zero_elapsed_equals_one_minus_amplitude() -> None:
    cfg = _m3_disturbance_cfg()
    m = recovery_multiplier(
        0.0, amplitude=cfg.suppression_amplitude, recovery_time_s=cfg.recovery_time_s
    )
    assert m == pytest.approx(1.0 - cfg.suppression_amplitude)


def test_recovery_multiplier_approaches_one_as_elapsed_grows() -> None:
    cfg = _m3_disturbance_cfg()
    m = recovery_multiplier(
        1.0e7, amplitude=cfg.suppression_amplitude, recovery_time_s=cfg.recovery_time_s
    )
    assert m == pytest.approx(1.0, abs=1e-9)


def test_recovery_multiplier_is_monotonically_increasing_in_elapsed_time() -> None:
    cfg = _m3_disturbance_cfg()
    elapsed = np.linspace(0.0, 10.0 * cfg.recovery_time_s, 100)
    m = recovery_multiplier(
        elapsed, amplitude=cfg.suppression_amplitude, recovery_time_s=cfg.recovery_time_s
    )
    assert np.all(np.diff(m) > 0.0)


# ---------------------------------------------------------------------------
# "Larger recovery time slows the return to baseline."
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("elapsed_s", [1.0, 50.0, 300.0, 1000.0])
def test_larger_recovery_time_gives_smaller_multiplier_at_fixed_elapsed(elapsed_s: float) -> None:
    cfg = _m3_disturbance_cfg()
    fast_tau = recovery_multiplier(
        elapsed_s, amplitude=cfg.suppression_amplitude, recovery_time_s=cfg.recovery_time_s
    )
    slow_tau = recovery_multiplier(
        elapsed_s, amplitude=cfg.suppression_amplitude, recovery_time_s=10.0 * cfg.recovery_time_s
    )
    # A larger tau means more suppression remains at any fixed positive
    # elapsed time, i.e. a *smaller* recovery multiplier.
    assert slow_tau < fast_tau


# ---------------------------------------------------------------------------
# "Disturbance decreases with distance."
# ---------------------------------------------------------------------------


def test_suppression_probability_strictly_decreasing_in_distance() -> None:
    cfg = _m3_disturbance_cfg()
    distances = np.array([0.0, 5.0, 20.0, 40.0, 80.0, 160.0])
    calls = _make_calls(
        n=len(distances), x_m=distances, t_s=1.0
    )  # elapsed = 1s, well after arrival

    p = suppression_probability(calls, 0.0, 0.0, 5.0, arrival_time_s=0.0, cfg=cfg)
    assert np.all(np.diff(p) < 0.0)


def test_exposure_factor_strictly_decreasing_in_distance() -> None:
    cfg = _m3_disturbance_cfg()
    distances = np.array([0.0, 5.0, 20.0, 40.0, 80.0, 160.0])
    exposure = exposure_factor(distances, 5.0, 5.0, cfg.radius_m, cfg.vertical_scale_m)
    assert np.all(np.diff(exposure) < 0.0)


def test_horizontal_decay_strictly_decreasing_in_distance() -> None:
    cfg = _m3_disturbance_cfg()
    distances = np.array([0.0, 5.0, 20.0, 40.0, 80.0, 160.0])
    decay = horizontal_decay(distances, cfg.radius_m)
    assert np.all(np.diff(decay) < 0.0)


# ---------------------------------------------------------------------------
# "Repeated exposures do not create invalid negative call rates" / bounded
# probability across a wide sweep.
# ---------------------------------------------------------------------------


def test_suppression_probability_bounded_across_wide_parameter_sweep() -> None:
    rng = np.random.default_rng(11)
    n = 500
    distances = rng.uniform(0.0, 2000.0, n)
    z_m = rng.uniform(-50.0, 200.0, n)
    # Elapsed times ranging from well before arrival (negative) to far after.
    t_s = rng.uniform(-10_000.0, 10_000.0, n)
    calls = _make_calls(n=n, x_m=distances, t_s=t_s, z_m=z_m)

    for amplitude in (0.0, 0.2, 0.5, 0.8, 1.0):
        cfg = _m3_disturbance_cfg(suppression_amplitude=amplitude)
        p = suppression_probability(calls, 0.0, 0.0, 5.0, arrival_time_s=0.0, cfg=cfg)
        assert np.all(p >= 0.0)
        assert np.all(p <= 1.0)
        assert np.all(np.isfinite(p))


def test_repeated_exposure_never_produces_invalid_or_growing_call_counts() -> None:
    """Two sequential platform visits (e.g. a UGV or UAV revisiting the same
    site) must only ever thin the call set further, never grow it or drive
    any downstream count negative, and every recomputed suppression
    probability on the once-thinned set must remain a valid probability.
    """
    cfg = _m3_disturbance_cfg(suppression_amplitude=0.9)
    n = 3000
    calls = _make_calls(n=n, x_m=0.0, t_s=5.0)

    first_visit = apply_suppression(
        calls, 0.0, 0.0, 5.0, arrival_time_s=0.0, cfg=cfg, gen=np.random.default_rng(1)
    )
    assert 0 <= len(first_visit) <= len(calls)

    second_arrival_s = 10.0
    second_visit = apply_suppression(
        first_visit,
        0.0,
        0.0,
        5.0,
        arrival_time_s=second_arrival_s,
        cfg=cfg,
        gen=np.random.default_rng(2),
    )
    assert 0 <= len(second_visit) <= len(first_visit) <= len(calls)

    p_after_first = suppression_probability(
        first_visit, 0.0, 0.0, 5.0, arrival_time_s=second_arrival_s, cfg=cfg
    )
    assert np.all(p_after_first >= 0.0)
    assert np.all(p_after_first <= 1.0)


# ---------------------------------------------------------------------------
# "Suppression reduces calls": monotonic non-increasing in amplitude, never
# an increase relative to the zero-amplitude baseline.
# ---------------------------------------------------------------------------


def test_higher_amplitude_never_increases_expected_call_count() -> None:
    n = 4000
    calls = _make_calls(n=n, x_m=0.0, t_s=5.0)  # co-located, well within arrival window
    amplitudes = (0.0, 0.3, 0.6, 0.9)

    mean_counts = []
    for amplitude in amplitudes:
        cfg = _m3_disturbance_cfg(suppression_amplitude=amplitude)
        counts = [
            len(apply_suppression(calls, 0.0, 0.0, 5.0, 0.0, cfg, np.random.default_rng(seed)))
            for seed in range(5)
        ]
        mean_counts.append(float(np.mean(counts)))

    # Zero amplitude is an exact no-op: every replicate keeps every call.
    assert mean_counts[0] == pytest.approx(n)
    # Strictly, monotonically non-increasing as amplitude grows, with a
    # substantial reduction at high amplitude.
    assert all(a >= b for a, b in zip(mean_counts, mean_counts[1:], strict=False))
    assert mean_counts[-1] < 0.5 * n

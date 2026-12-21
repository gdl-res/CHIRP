"""Gate 3: limiting behaviour of the corrected disturbance model.

Corrective plan section 8.4. The first two tests are the ones that matter most:
they pin the *direction* the legacy model got backwards. Under the legacy
impulse formulation a wider approach radius or a slower platform gave the caller
more elapsed recovery time by the start of recording, so both *reduced*
suppression -- the opposite of the design intent, and a model that rewarded
mobile platforms for approaching more intrusively.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.config.models import DisturbanceCfg
from forest_acoustics.disturbance.trajectory import (
    PresenceSegments,
    disturbance_state,
    effective_recording_fraction_v2,
    retained_fraction,
    suppression_probability_v2,
)
from forest_acoustics.simulation.records import CallSet

CALLER_XY = (100.0, 100.0)
PLATFORM_XY = (100.0, 100.0)
ARRIVAL_S = 1000.0
DWELL_S = 300.0


def make_cfg(**overrides: object) -> DisturbanceCfg:
    base = {
        "enabled": True,
        "behavioral_suppression": True,
        "masking": True,
        "model": "trajectory_state",
        "suppression_amplitude": 0.5,
        "radius_m": 50.0,
        "recovery_time_s": 300.0,
        "vertical_scale_m": 20.0,
    }
    base.update(overrides)
    return DisturbanceCfg.model_validate(base)


def visit_segments(
    *,
    approach_radius_m: float = 0.0,
    speed_ms: float = 5.0,
    settling_s: float = 0.0,
    settling_weight_mode: str = "settling",
    cfg: DisturbanceCfg | None = None,
) -> PresenceSegments:
    """A single platform visit: approach, optional settling, then recording."""
    cfg = cfg or make_cfg()
    approach_s = approach_radius_m / speed_ms if speed_ms > 0 else 0.0

    # (start_s, end_s, mode), in chronological order.
    spans: list[tuple[float, float, str]] = []
    if approach_s > 0:
        spans.append((ARRIVAL_S - approach_s, ARRIVAL_S, "transit"))
    if settling_s > 0:
        spans.append((ARRIVAL_S, ARRIVAL_S + settling_s, settling_weight_mode))
    spans.append((ARRIVAL_S + settling_s, ARRIVAL_S + settling_s + DWELL_S, "recording"))

    n = len(spans)
    return PresenceSegments(
        x_m=np.full(n, PLATFORM_XY[0]),
        y_m=np.full(n, PLATFORM_XY[1]),
        z_m=np.full(n, 2.0),
        start_s=np.array([s for s, _, _ in spans], dtype=np.float64),
        end_s=np.array([e for _, e, _ in spans], dtype=np.float64),
        mode_weight=np.array(
            [
                cfg.mode_exposure_weight.get(m, cfg.default_mode_exposure_weight)
                for _, _, m in spans
            ],
            dtype=np.float64,
        ),
    )


def state_at(t_s: float, segments: PresenceSegments, cfg: DisturbanceCfg) -> float:
    return float(
        disturbance_state(
            np.array([CALLER_XY[0]]),
            np.array([CALLER_XY[1]]),
            np.array([2.0]),
            np.array([t_s]),
            segments,
            cfg,
        )[0]
    )


# --------------------------------------------------------------------------
# The two inverted directions
# --------------------------------------------------------------------------


@pytest.mark.parametrize("radius_m", [0.0, 25.0, 50.0, 100.0, 200.0])
def test_wider_approach_radius_cannot_reduce_suppression_at_recording_start(
    radius_m: float,
) -> None:
    cfg = make_cfg()
    baseline = state_at(ARRIVAL_S, visit_segments(approach_radius_m=0.0, cfg=cfg), cfg)
    widened = state_at(ARRIVAL_S, visit_segments(approach_radius_m=radius_m, cfg=cfg), cfg)
    assert widened >= baseline - 1e-12


def test_approach_suppression_is_strictly_monotone_in_the_radius() -> None:
    cfg = make_cfg()
    states = [
        state_at(ARRIVAL_S, visit_segments(approach_radius_m=r, cfg=cfg), cfg)
        for r in (0.0, 25.0, 50.0, 100.0, 200.0)
    ]
    assert all(b > a for a, b in zip(states[:-1], states[1:], strict=True)), states


@pytest.mark.parametrize("speed_ms", [20.0, 10.0, 5.0, 2.0, 1.0])
def test_slower_approach_cannot_reduce_accumulated_exposure(speed_ms: float) -> None:
    cfg = make_cfg()
    fast = state_at(
        ARRIVAL_S, visit_segments(approach_radius_m=100.0, speed_ms=20.0, cfg=cfg), cfg
    )
    slower = state_at(
        ARRIVAL_S, visit_segments(approach_radius_m=100.0, speed_ms=speed_ms, cfg=cfg), cfg
    )
    assert slower >= fast - 1e-12


def test_slower_approach_is_strictly_monotone() -> None:
    cfg = make_cfg()
    states = [
        state_at(ARRIVAL_S, visit_segments(approach_radius_m=100.0, speed_ms=v, cfg=cfg), cfg)
        for v in (20.0, 10.0, 5.0, 2.0, 1.0)
    ]
    assert all(b > a for a, b in zip(states[:-1], states[1:], strict=True)), states


# --------------------------------------------------------------------------
# Recovery
# --------------------------------------------------------------------------


def test_longer_quiet_settling_improves_recovery() -> None:
    """With the platform quiet, D decays -- so more settling means more calls."""
    cfg = make_cfg(mode_exposure_weight={"transit": 1.0, "settling": 0.0, "recording": 0.0})
    fractions = []
    for settling_s in (0.0, 60.0, 300.0, 900.0):
        segments = visit_segments(approach_radius_m=100.0, settling_s=settling_s, cfg=cfg)
        start = ARRIVAL_S + settling_s
        fractions.append(
            effective_recording_fraction_v2(
                CALLER_XY[0], CALLER_XY[1], 2.0, start, start + DWELL_S, segments, cfg
            )
        )
    assert all(b > a for a, b in zip(fractions[:-1], fractions[1:], strict=True)), fractions


def test_longer_recovery_time_slows_the_return_to_baseline() -> None:
    states = []
    for tau in (60.0, 300.0, 1200.0):
        cfg = make_cfg(recovery_time_s=tau)
        segments = visit_segments(approach_radius_m=100.0, cfg=cfg)
        # Long after the visit, a larger tau leaves more disturbance behind.
        states.append(state_at(ARRIVAL_S + DWELL_S + 1200.0, segments, cfg))
    assert all(b > a for a, b in zip(states[:-1], states[1:], strict=True)), states


def test_state_decays_to_zero_long_after_departure() -> None:
    cfg = make_cfg()
    segments = visit_segments(approach_radius_m=100.0, cfg=cfg)
    assert state_at(ARRIVAL_S + DWELL_S + 100_000.0, segments, cfg) == pytest.approx(0.0)


def test_disturbance_decreases_with_distance() -> None:
    cfg = make_cfg()
    segments = visit_segments(approach_radius_m=100.0, cfg=cfg)
    distances = np.array([0.0, 25.0, 50.0, 100.0, 200.0])
    states = disturbance_state(
        CALLER_XY[0] + distances,
        np.full(distances.size, CALLER_XY[1]),
        np.full(distances.size, 2.0),
        np.full(distances.size, ARRIVAL_S + DWELL_S / 2),
        segments,
        cfg,
    )
    assert np.all(np.diff(states) < 0.0)


# --------------------------------------------------------------------------
# Identities and bounds
# --------------------------------------------------------------------------


def test_zero_amplitude_is_the_identity() -> None:
    cfg = make_cfg(suppression_amplitude=0.0)
    segments = visit_segments(approach_radius_m=100.0, cfg=cfg)
    assert state_at(ARRIVAL_S + 1.0, segments, cfg) == 0.0
    assert effective_recording_fraction_v2(
        CALLER_XY[0], CALLER_XY[1], 2.0, ARRIVAL_S, ARRIVAL_S + DWELL_S, segments, cfg
    ) == 1.0


def test_no_segments_is_the_identity() -> None:
    cfg = make_cfg()
    empty = PresenceSegments(*[np.empty(0) for _ in range(6)])
    assert state_at(ARRIVAL_S, empty, cfg) == 0.0


def test_state_is_zero_before_the_platform_arrives() -> None:
    cfg = make_cfg()
    segments = visit_segments(approach_radius_m=100.0, speed_ms=5.0, cfg=cfg)
    approach_start = ARRIVAL_S - 100.0 / 5.0
    assert state_at(approach_start - 1.0, segments, cfg) == 0.0


def test_probabilities_stay_within_the_unit_interval() -> None:
    cfg = make_cfg(suppression_amplitude=1.0, radius_m=1000.0, vertical_scale_m=1000.0)
    segments = visit_segments(approach_radius_m=5000.0, speed_ms=0.1, cfg=cfg)
    calls = _uniform_calls(n=500, t0=ARRIVAL_S, t1=ARRIVAL_S + DWELL_S)
    p = suppression_probability_v2(calls, segments, cfg)
    assert np.all(p >= 0.0) and np.all(p <= 1.0)


def test_retained_fraction_is_bounded() -> None:
    assert np.all(retained_fraction(np.array([0.0, 1.0, 10.0, 1e6])) <= 1.0)
    assert np.all(retained_fraction(np.array([0.0, 1.0, 10.0, 1e6])) >= 0.0)


def test_guild_sensitivity_scales_the_response() -> None:
    cfg = make_cfg()
    segments = visit_segments(approach_radius_m=100.0, cfg=cfg)
    args = (
        np.full(3, CALLER_XY[0]),
        np.full(3, CALLER_XY[1]),
        np.full(3, 2.0),
        np.full(3, ARRIVAL_S + 10.0),
        segments,
        cfg,
    )
    states = disturbance_state(*args, sensitivity=np.array([0.0, 1.0, 2.0]))
    assert states[0] == 0.0
    assert states[2] == pytest.approx(2.0 * states[1])


# --------------------------------------------------------------------------
# Analytic / Monte Carlo agreement (corrective plan section 8.5)
# --------------------------------------------------------------------------


def _uniform_calls(n: int, t0: float, t1: float) -> CallSet:
    """Calls uniform in time at one position, so the time-average is the target."""
    t = np.linspace(t0, t1, num=n, endpoint=False)
    return CallSet(
        species_index=np.zeros(n, dtype=np.int64),
        source_id=np.zeros(n, dtype=np.int64),
        t_s=t,
        x_m=np.full(n, CALLER_XY[0]),
        y_m=np.full(n, CALLER_XY[1]),
        z_m=np.full(n, 2.0),
        level_db=np.full(n, 80.0),
        center_frequency_hz=np.full(n, 4000.0),
        bandwidth_hz=np.full(n, 1000.0),
        duration_s=np.full(n, 0.2),
        species_ids=["g0"],
    )


def test_monte_carlo_retained_fraction_matches_the_analytic_expectation() -> None:
    """The two must agree because they are the same D(t), not two formulas."""
    cfg = make_cfg(suppression_amplitude=0.8, radius_m=100.0, vertical_scale_m=100.0)
    segments = visit_segments(approach_radius_m=100.0, settling_s=120.0, cfg=cfg)
    window_start = ARRIVAL_S + 120.0
    window_end = window_start + DWELL_S

    analytic = effective_recording_fraction_v2(
        CALLER_XY[0], CALLER_XY[1], 2.0, window_start, window_end, segments, cfg
    )

    calls = _uniform_calls(n=200_000, t0=window_start, t1=window_end)
    p = suppression_probability_v2(calls, segments, cfg)
    gen = np.random.default_rng(20260803)
    retained = float(np.mean(gen.random(len(calls)) >= p))

    assert retained == pytest.approx(analytic, abs=0.005)


def test_analytic_fraction_decreases_as_amplitude_grows() -> None:
    fractions = []
    for amplitude in (0.0, 0.25, 0.5, 0.9):
        cfg = make_cfg(suppression_amplitude=amplitude, radius_m=100.0)
        segments = visit_segments(approach_radius_m=100.0, cfg=cfg)
        fractions.append(
            effective_recording_fraction_v2(
                CALLER_XY[0], CALLER_XY[1], 2.0, ARRIVAL_S, ARRIVAL_S + DWELL_S, segments, cfg
            )
        )
    assert all(b < a for a, b in zip(fractions[:-1], fractions[1:], strict=True)), fractions


def test_state_is_independent_of_quadrature_resolution() -> None:
    """No hidden timestep: the state is an exact superposition."""
    cfg = make_cfg()
    segments = visit_segments(approach_radius_m=100.0, cfg=cfg)
    coarse = effective_recording_fraction_v2(
        CALLER_XY[0], CALLER_XY[1], 2.0, ARRIVAL_S, ARRIVAL_S + DWELL_S,
        segments, cfg, n_quadrature=64,
    )
    fine = effective_recording_fraction_v2(
        CALLER_XY[0], CALLER_XY[1], 2.0, ARRIVAL_S, ARRIVAL_S + DWELL_S,
        segments, cfg, n_quadrature=4096,
    )
    assert coarse == pytest.approx(fine, rel=1e-4)


def test_repeated_visits_accumulate_without_leaving_the_unit_interval() -> None:
    """Corrective plan: repeated exposures must not create invalid rates."""
    cfg = make_cfg(suppression_amplitude=0.9, radius_m=200.0, vertical_scale_m=200.0)
    n_visits = 20
    starts = ARRIVAL_S + np.arange(n_visits) * 400.0
    segments = PresenceSegments(
        x_m=np.full(n_visits, PLATFORM_XY[0]),
        y_m=np.full(n_visits, PLATFORM_XY[1]),
        z_m=np.full(n_visits, 2.0),
        start_s=starts,
        end_s=starts + 300.0,
        mode_weight=np.ones(n_visits),
    )
    calls = _uniform_calls(n=1000, t0=ARRIVAL_S, t1=starts[-1] + 300.0)
    p = suppression_probability_v2(calls, segments, cfg)
    assert np.all(p >= 0.0) and np.all(p <= 1.0)
    # A later visit lands on top of residual disturbance from earlier ones.
    assert state_at(float(starts[-1] + 10.0), segments, cfg) > state_at(
        float(starts[0] + 10.0), segments, cfg
    )

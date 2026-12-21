r"""Trajectory-driven disturbance state (corrective plan sections 4.4, 4.5, 8).

What was wrong
--------------
The legacy model represents a platform visit as a single exponential decaying
from one onset instant, and represents *approach* by moving that onset earlier
(``uav_survey.py:553``, ``ugv_survey.py:497``). Because the exponential is
monotonically decreasing in elapsed time, moving the onset earlier means more
elapsed time by the moment recording starts -- so a **wider approach radius, or
a slower platform, reduces suppression**. That is the opposite of the stated
design intent, and it means the legacy model rewards mobile platforms for
approaching more intrusively.

The corrected model
-------------------
A disturbance state per caller, driven by the platform's realized presence
timeline:

.. math::

    \frac{dD}{dt} = u(t) - \frac{D(t)}{\tau},
    \qquad
    \lambda(t) = \lambda_0(t)\, e^{-D(t)}.

``u(t)`` is the instantaneous disturbance input: platform amplitude, scaled by
the operating mode (a driving UGV disturbs more than one sitting with its motors
off), the horizontal and vertical exposure kernels, and the guild's sensitivity.

Because the equation is linear, its solution is an exact superposition over the
platform's presence segments -- no ODE integrator, no timestep:

.. math::

    D(t) = \int_0^t u(s)\, e^{-(t-s)/\tau}\, ds
         = \sum_i u_i \tau
           \left[
             e^{-(t - \min(b_i, t))/\tau} - e^{-(t - a_i)/\tau}
           \right],

summing over presence segments :math:`[a_i, b_i)` that began before ``t``.

This gives the required directions **by construction**, not by tuning:

- a wider approach radius raises ``u`` (the kernel is increasing in the radius)
  *and* lengthens the approach segment, so suppression can only increase;
- a slower approach lengthens the segment, so accumulated exposure can only
  increase;
- quiet settling contributes little or no input, so ``D`` decays during it and
  longer settling improves recovery;
- a larger ``tau`` slows that decay.

One definition, everywhere
--------------------------
The same :func:`disturbance_state` drives call thinning, the effective-recording
diagnostic, recovery curves and minimum-settling calculations. The legacy
analytic diagnostic disagreed with the realized thinning in four independent
ways -- it assumed exposure ``= 1``, ignored the approach offset, was
time-weighted where the realized fraction was call-weighted, and extrapolated a
single window across all passes. Sharing one function removes the class of
discrepancy rather than reconciling the numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .exposure import exposure_factor

if TYPE_CHECKING:
    from forest_acoustics.config.models import DisturbanceCfg
    from forest_acoustics.simulation.records import CallSet, ReceiverIntervals

__all__ = [
    "PresenceSegments",
    "disturbance_state",
    "effective_recording_fraction_v2",
    "retained_fraction",
    "segments_from_intervals",
    "suppression_probability_v2",
]

#: Pairs evaluated per batch when accumulating the state, bounding peak memory
#: for large call sets without changing results (the sum is exact either way).
_CHUNK_CALLS = 4096


@dataclass(frozen=True)
class PresenceSegments:
    """Where a platform was, when, and how loudly, over one survey.

    Attributes
    ----------
    x_m, y_m, z_m:
        Platform position during each segment.
    start_s, end_s:
        Half-open presence window.
    mode_weight:
        Relative disturbance input for the segment's operating mode.
    """

    x_m: NDArray[np.float64]
    y_m: NDArray[np.float64]
    z_m: NDArray[np.float64]
    start_s: NDArray[np.float64]
    end_s: NDArray[np.float64]
    mode_weight: NDArray[np.float64]

    def __len__(self) -> int:
        return int(self.x_m.size)


def segments_from_intervals(
    intervals: ReceiverIntervals, cfg: DisturbanceCfg
) -> PresenceSegments:
    """Derive presence segments from a platform's realized receiver intervals.

    Every interval contributes, recording or not: a platform settling with its
    motors off, or approaching a waypoint, is present and disturbing even though
    it is not yet listening. That is precisely the timeline the legacy model
    could not represent.
    """
    n = len(intervals)
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return PresenceSegments(
            x_m=empty,
            y_m=empty.copy(),
            z_m=empty.copy(),
            start_s=empty.copy(),
            end_s=empty.copy(),
            mode_weight=empty.copy(),
        )

    weights = np.array(
        [
            float(
                cfg.mode_exposure_weight.get(
                    str(mode), cfg.default_mode_exposure_weight
                )
            )
            for mode in intervals.platform_mode
        ],
        dtype=np.float64,
    )
    return PresenceSegments(
        x_m=np.asarray(intervals.x_m, dtype=np.float64),
        y_m=np.asarray(intervals.y_m, dtype=np.float64),
        z_m=np.asarray(intervals.z_m, dtype=np.float64),
        start_s=np.asarray(intervals.active_start_s, dtype=np.float64),
        end_s=np.asarray(intervals.active_end_s, dtype=np.float64),
        mode_weight=weights,
    )


def _segment_input(
    segments: PresenceSegments,
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    z_m: NDArray[np.float64],
    cfg: DisturbanceCfg,
    sensitivity: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Disturbance input ``u`` per (point, segment), shape ``(N, M)``."""
    dx = x_m[:, None] - segments.x_m[None, :]
    dy = y_m[:, None] - segments.y_m[None, :]
    horizontal_m = np.sqrt(dx * dx + dy * dy)

    exposure = exposure_factor(
        horizontal_m,
        z_m[:, None],
        segments.z_m[None, :],
        cfg.radius_m,
        cfg.vertical_scale_m,
    )
    # Returned as ``u * tau`` rather than ``u``, which is what makes
    # ``suppression_amplitude`` interpretable: under sustained full exposure the
    # state approaches exactly ``A``, so the retained call rate approaches
    # ``exp(-A)`` regardless of ``tau``. Without this normalization the input
    # would be a rate whose steady state is ``A * tau``, and a few minutes of
    # proximity at a plausible ``tau`` would silence a caller completely.
    return (
        float(cfg.suppression_amplitude)
        * sensitivity[:, None]
        * segments.mode_weight[None, :]
        * exposure
    )


def disturbance_state(
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    z_m: NDArray[np.float64],
    t_s: NDArray[np.float64],
    segments: PresenceSegments,
    cfg: DisturbanceCfg,
    *,
    sensitivity: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    r"""Disturbance state ``D`` at each query point and time.

    Exact solution of :math:`dD/dt = u(t) - D/\tau` for piecewise-constant
    input, evaluated by superposition over presence segments. No timestep is
    involved, so the result is independent of any discretization.

    Args:
        x_m, y_m, z_m: query positions (e.g. call emission positions).
        t_s: query times, same length.
        segments: the platform's presence timeline.
        cfg: disturbance configuration.
        sensitivity: per-point guild sensitivity multiplier; ``1.0`` when
            omitted.

    Returns:
        ``D >= 0``, same length as the query arrays.
    """
    n = int(np.asarray(x_m).size)
    if n == 0 or len(segments) == 0 or cfg.suppression_amplitude == 0.0:
        return np.zeros(n, dtype=np.float64)

    tau = float(cfg.recovery_time_s)
    sens = (
        np.ones(n, dtype=np.float64)
        if sensitivity is None
        else np.asarray(sensitivity, dtype=np.float64)
    )

    x = np.asarray(x_m, dtype=np.float64)
    y = np.asarray(y_m, dtype=np.float64)
    z = np.asarray(z_m, dtype=np.float64)
    t = np.asarray(t_s, dtype=np.float64)

    out = np.zeros(n, dtype=np.float64)
    for lo in range(0, n, _CHUNK_CALLS):
        hi = min(lo + _CHUNK_CALLS, n)
        u = _segment_input(segments, x[lo:hi], y[lo:hi], z[lo:hi], cfg, sens[lo:hi])

        t_chunk = t[lo:hi, None]
        start = segments.start_s[None, :]
        end = np.minimum(segments.end_s[None, :], t_chunk)

        # Only segments that had already begun contribute.
        active = start < t_chunk
        # The integral of a constant input decaying with time constant tau.
        # `u` already carries the tau normalization (see `_segment_input`), so
        # tau does not appear as a multiplier here -- it only sets the shape.
        contribution = np.exp(-np.maximum(t_chunk - end, 0.0) / tau) - np.exp(
            -np.maximum(t_chunk - start, 0.0) / tau
        )
        out[lo:hi] = np.sum(np.where(active, u * contribution, 0.0), axis=1)

    return np.maximum(out, 0.0)


def retained_fraction(state: NDArray[np.float64]) -> NDArray[np.float64]:
    r"""Fraction of the baseline call rate that survives: :math:`e^{-D}`."""
    return np.exp(-np.asarray(state, dtype=np.float64))


def suppression_probability_v2(
    calls: CallSet,
    segments: PresenceSegments,
    cfg: DisturbanceCfg,
    *,
    sensitivity: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    r"""Per-call suppression probability, :math:`1 - e^{-D(t)}`.

    Bounded in ``[0, 1)`` by construction rather than by clipping, so no call
    can ever be more than certainly suppressed and no ad-hoc clamp hides a
    parameterization that has run away.
    """
    state = disturbance_state(
        calls.x_m, calls.y_m, calls.z_m, calls.t_s, segments, cfg, sensitivity=sensitivity
    )
    return 1.0 - retained_fraction(state)


def effective_recording_fraction_v2(
    x_m: float,
    y_m: float,
    z_m: float,
    window_start_s: float,
    window_end_s: float,
    segments: PresenceSegments,
    cfg: DisturbanceCfg,
    *,
    n_quadrature: int = 128,
    sensitivity: float = 1.0,
) -> float:
    r"""Time-averaged retained call rate over a recording window.

    .. math::

        \frac{1}{T}\int_{w}^{w+T} e^{-D(t)}\, dt

    by uniform quadrature over the *same* :func:`disturbance_state` the thinning
    uses. The legacy diagnostic used an independent closed form that assumed
    exposure ``= 1`` and ignored the approach entirely, so it could not agree
    with the realized retained fraction even in principle.

    Evaluated at one caller position, so it answers "what fraction of calls from
    a caller *here* survive?" -- unlike the legacy form, which implicitly placed
    the caller on top of the platform.
    """
    if window_end_s <= window_start_s:
        return 0.0
    if cfg.suppression_amplitude == 0.0 or len(segments) == 0:
        return 1.0

    t = np.linspace(window_start_s, window_end_s, num=max(2, n_quadrature))
    state = disturbance_state(
        np.full(t.size, float(x_m)),
        np.full(t.size, float(y_m)),
        np.full(t.size, float(z_m)),
        t,
        segments,
        cfg,
        sensitivity=np.full(t.size, float(sensitivity)),
    )
    return float(np.trapezoid(retained_fraction(state), t) / (t[-1] - t[0]))

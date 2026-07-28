"""Effective recording time under post-arrival recovery (math-model doc §13).

A recording that starts only after a settling period ``W`` following a
disturbing platform's arrival (or approach-radius entry) does not sample at
the caller's full baseline activity: activity is still recovering according
to the elapsed-time shape in :mod:`.recovery`. This module quantifies how
much *recovered-activity-equivalent* recording time a window of nominal
duration ``T_rec`` starting at settling offset ``W`` actually captures, and
the inverse question of how much settling is needed before recording starts
to guarantee a target level of instantaneous recovery.

All functions here are pure and take the recovery-model parameters
(``amplitude``, ``recovery_time_s``) directly rather than a config object, so
they can be reused independently of any particular platform or survey type.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .recovery import recovery_multiplier

__all__ = [
    "effective_recording_fraction",
    "effective_recording_time_s",
    "min_settling_time_s",
    "recovery_curve",
]


def effective_recording_time_s(
    recording_time_s: float,
    settling_time_s: float,
    amplitude: float,
    recovery_time_s: float,
) -> float:
    """Recovered-activity-equivalent recording time, seconds (§13, eq. 103).

    Integrates the recovery multiplier
    ``R(t - t_a) = 1 - amplitude * exp(-(t - t_a) / recovery_time_s)`` over
    the recording window ``[t_a + W, t_a + W + T_rec]`` (``t_a`` the
    platform's arrival/exposure-onset time, ``W = settling_time_s``,
    ``T_rec = recording_time_s``), giving the closed form::

        T_eff = T_rec - amplitude * recovery_time_s
                * (exp(-W / tau) - exp(-(W + T_rec) / tau))

    where ``tau = recovery_time_s``. This is the recording duration that
    would have produced the same expected number of calls if activity had
    been at the undisturbed baseline throughout.

    Limiting cases (handled explicitly to avoid NaN/inf, not by relying on
    the closed form's own limits):

    - ``recording_time_s <= 0``: returns ``0.0`` (nothing was recorded).
    - ``amplitude == 0`` or ``recovery_time_s <= 0``: returns
      ``recording_time_s`` unchanged (no suppression, or instantaneous
      recovery -- either way the window sees full baseline activity
      throughout).

    The result is always clamped to ``[0, recording_time_s]``: the integrand
    ``R`` never exceeds ``1``, so ``T_eff`` can never exceed ``T_rec``, and it
    is never negative because ``R >= 1 - amplitude >= 0``. The clamp is a
    numerical safety net against floating-point round-off, not a case this
    model is expected to hit in practice.

    Args:
        recording_time_s: nominal recording window duration, seconds
            (``T_rec``). Must be ``>= 0`` for a meaningful result (values
            ``<= 0`` short-circuit to ``0.0``).
        settling_time_s: elapsed time between the platform's
            arrival/exposure onset and the start of recording, seconds
            (``W``). Expected ``>= 0``.
        amplitude: maximum fractional suppression, ``A`` in ``[0, 1]``.
        recovery_time_s: exponential recovery time constant, seconds
            (``tau``). Must be ``> 0`` for the closed form to apply; ``<= 0``
            is treated as instantaneous recovery.

    Returns:
        Effective recording time in seconds, in ``[0, recording_time_s]``.
    """
    if recording_time_s <= 0.0:
        return 0.0
    if amplitude == 0.0 or recovery_time_s <= 0.0:
        return float(recording_time_s)

    tau = recovery_time_s
    w = settling_time_s
    t_rec = recording_time_s
    t_eff = t_rec - amplitude * tau * (np.exp(-w / tau) - np.exp(-(w + t_rec) / tau))
    return float(np.clip(t_eff, 0.0, t_rec))


def effective_recording_fraction(
    recording_time_s: float,
    settling_time_s: float,
    amplitude: float,
    recovery_time_s: float,
) -> float:
    """Effective recording time as a fraction of nominal recording time.

    ``effective_recording_time_s(...) / recording_time_s``, in ``[0, 1]``.
    Returns ``1.0`` when ``recording_time_s <= 0`` (a degenerate empty
    window is trivially "fully" effective -- there is no shortfall to
    report), matching the convention that an empty window contributes no
    bias.

    Args:
        recording_time_s: nominal recording window duration, seconds.
        settling_time_s: elapsed time between platform arrival and the
            start of recording, seconds.
        amplitude: maximum fractional suppression, ``A`` in ``[0, 1]``.
        recovery_time_s: exponential recovery time constant, seconds.

    Returns:
        Fraction in ``[0, 1]``.
    """
    if recording_time_s <= 0.0:
        return 1.0
    t_eff = effective_recording_time_s(
        recording_time_s, settling_time_s, amplitude, recovery_time_s
    )
    return float(np.clip(t_eff / recording_time_s, 0.0, 1.0))


def min_settling_time_s(target_fraction: float, amplitude: float, recovery_time_s: float) -> float:
    """Settling time needed for a target INSTANTANEOUS recovery at recording start.

    Finds ``W`` such that the instantaneous recovered-activity multiplier at
    the moment recording begins, ``R(W) = 1 - amplitude * exp(-W / tau)``,
    is ``>= target_fraction``::

        W = -tau * ln((1 - target_fraction) / amplitude)

    when ``amplitude > 0``, ``recovery_time_s > 0``, and
    ``(1 - target_fraction) < amplitude`` (i.e. the target exceeds the
    instantaneous recovery already present at ``W = 0``, namely
    ``1 - amplitude``). Otherwise the target is already met at ``W = 0`` (no
    settling needed) and ``0.0`` is returned -- this covers ``amplitude ==
    0`` (no suppression to recover from) and ``recovery_time_s <= 0``
    (instantaneous recovery) as well as any ``target_fraction <= 1 -
    amplitude``.

    This is an *instantaneous* criterion (recovery right at the instant
    recording starts), distinct from :func:`effective_recording_fraction`,
    which integrates recovery over the whole recording window. A settling
    time chosen by this function guarantees the recovery level at the start
    of the window; it does not by itself guarantee the same fraction
    averaged over the window (though because ``R`` is monotonically
    increasing, the window-averaged fraction will be at least as large).

    Args:
        target_fraction: desired instantaneous recovery level, in ``[0,
            1)``. (A target of exactly ``1.0`` would require infinite
            settling time whenever ``amplitude > 0``; callers needing that
            should treat it as a separate, explicitly-unbounded case rather
            than calling this function.)
        amplitude: maximum fractional suppression, ``A`` in ``[0, 1]``.
        recovery_time_s: exponential recovery time constant, seconds
            (``tau``). Must be ``> 0`` for the closed form to apply.

    Returns:
        Required settling time in seconds, ``>= 0``. Never negative.
    """
    if amplitude <= 0.0 or recovery_time_s <= 0.0:
        return 0.0
    if (1.0 - target_fraction) >= amplitude:
        return 0.0

    tau = recovery_time_s
    w = -tau * np.log((1.0 - target_fraction) / amplitude)
    return float(max(w, 0.0))


def recovery_curve(
    amplitude: float, recovery_time_s: float, elapsed_times_s: ArrayLike
) -> NDArray[np.float64]:
    """Recovery multiplier evaluated over an array of elapsed times.

    Thin convenience wrapper around
    :func:`forest_acoustics.disturbance.recovery.recovery_multiplier` for
    generating recovery curves for plotting/analysis: ``R(elapsed) = 1 -
    amplitude * exp(-elapsed / recovery_time_s)``.

    Handles ``recovery_time_s <= 0`` (instantaneous recovery) explicitly:
    the multiplier is ``1 - amplitude`` exactly at ``elapsed == 0`` and
    ``1.0`` for every ``elapsed > 0`` (recovery is complete an instant after
    exposure onset), avoiding division-by-zero in the underlying
    ``exp(-elapsed / recovery_time_s)`` term.

    Args:
        amplitude: maximum fractional suppression, ``A`` in ``[0, 1]``.
        recovery_time_s: exponential recovery time constant, seconds
            (``tau``).
        elapsed_times_s: array of elapsed times since exposure onset,
            seconds. Expected ``>= 0``, monotonically non-decreasing for the
            "increasing in elapsed" guarantee to correspond to an ordered
            curve, but any array is accepted.

    Returns:
        Array (matching ``elapsed_times_s``'s shape) of recovery
        multipliers in ``[1 - amplitude, 1]``, non-decreasing in
        ``elapsed_times_s``.
    """
    t = np.asarray(elapsed_times_s, dtype=np.float64)
    if recovery_time_s <= 0.0:
        return np.where(t <= 0.0, 1.0 - amplitude, 1.0)
    return recovery_multiplier(t, amplitude, recovery_time_s)

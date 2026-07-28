"""Repeated exposure, habituation, and multi-pass cumulative suppression (§7.6).

Two related effects are modeled:

1. **Habituation** (:func:`habituated_amplitude`): a caller's maximum
   suppression amplitude decays geometrically (in log-space, exponentially)
   with the number of prior exposures to a disturbing platform, reflecting
   reduced behavioral sensitivity after repeated encounters (eq. 51).
2. **Cumulative suppression** (:func:`cumulative_suppression`): when several
   disturbance passes (e.g. repeated platform visits, or overlapping
   exposure from multiple platforms) each contribute an instantaneous
   suppression term, the total suppression is their sum -- but summed
   suppression terms can formally exceed ``1`` when passes overlap strongly,
   which would imply a negative retained-calling fraction. This module
   clamps the combined total to ``[0, 1]`` so that ``1 - total`` is always a
   valid probability, directly satisfying CLAUDE.md's verification
   requirement that "repeated exposures do not create invalid negative call
   rates."
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["cumulative_suppression", "habituated_amplitude"]


def habituated_amplitude(
    base_amplitude: float, n_previous_exposures: float, habituation_rate: float
) -> float:
    """Habituated suppression amplitude after prior exposures (§7.6, eq. 51).

    ``A^(n) = base_amplitude * exp(-habituation_rate * n_previous_exposures)``.
    Equal to ``base_amplitude`` when ``n_previous_exposures == 0`` (the first
    exposure is unaffected by habituation) or when ``habituation_rate == 0``
    (habituation disabled). Monotonically decreasing in both
    ``n_previous_exposures`` and ``habituation_rate``, and always in
    ``[0, base_amplitude]`` (the exponential factor is in ``(0, 1]``).

    Args:
        base_amplitude: the naive (non-habituated) maximum suppression
            amplitude, ``A0`` in ``[0, 1]``
            (``DisturbanceCfg.suppression_amplitude``).
        n_previous_exposures: number of prior disturbance exposures the
            caller has experienced, ``n``. Expected ``>= 0``; need not be an
            integer (e.g. a fractional/effective exposure count is
            acceptable).
        habituation_rate: habituation decay rate, ``eta``
            (``DisturbanceCfg.habituation_rate``). Expected ``>= 0``; ``0``
            disables habituation.

    Returns:
        Habituated amplitude in ``[0, base_amplitude]``.
    """
    return float(base_amplitude * np.exp(-habituation_rate * n_previous_exposures))


def cumulative_suppression(
    exposure_factors: ArrayLike,
    elapsed_times_s: ArrayLike,
    amplitude: float,
    recovery_time_s: float,
) -> float:
    """Combined instantaneous suppression from multiple overlapping passes (§7.6, eq. 50 form).

    Each pass ``k`` (e.g. a repeated platform visit, or a distinct
    disturbing platform) contributes an instantaneous suppression term
    ``amplitude * exposure_factors[k] * exp(-elapsed_times_s[k] /
    recovery_time_s)``, following the same elapsed-time recovery shape as
    :func:`forest_acoustics.disturbance.recovery.suppression_at_elapsed`, but
    scaled per-pass by that pass's spatial/behavioral exposure factor
    (``exposure_factors[k]`` in ``[0, 1]``, e.g. from
    :func:`forest_acoustics.disturbance.exposure.exposure_factor`).

    The total is the sum of all per-pass contributions, clamped to
    ``[0, 1]``::

        total = clip(sum_k(amplitude * exposure_factors[k]
                            * exp(-elapsed_times_s[k] / recovery_time_s)), 0, 1)

    Clamping the sum to ``<= 1`` is what guarantees the resulting retained
    calling fraction, ``1 - total``, is never negative, even when many
    strong, near-simultaneous passes would otherwise sum to an
    unphysical total suppression greater than 100%. This directly implements
    CLAUDE.md's verification requirement that repeated exposures never
    produce invalid negative call rates.

    Args:
        exposure_factors: per-pass instantaneous exposure factor, each in
            ``[0, 1]`` (see :mod:`.exposure`). Array of length ``K`` (number
            of passes).
        elapsed_times_s: per-pass elapsed time since that pass's
            arrival/exposure onset, seconds. Same length as
            `exposure_factors`; expected ``>= 0`` for each entry (a pass that
            has not yet begun influencing the caller should be excluded by
            the caller rather than passed in with a negative elapsed time).
        amplitude: maximum fractional suppression per pass, ``A`` in
            ``[0, 1]`` (shared across all passes; use
            :func:`habituated_amplitude` beforehand to account for
            per-pass habituation if desired).
        recovery_time_s: exponential recovery time constant, seconds
            (``tau``). Must be ``> 0``.

    Returns:
        Combined suppression fraction in ``[0, 1]``.
    """
    factors = np.asarray(exposure_factors, dtype=np.float64)
    elapsed = np.asarray(elapsed_times_s, dtype=np.float64)
    contributions = amplitude * factors * np.exp(-elapsed / recovery_time_s)
    total = float(np.sum(contributions))
    return float(np.clip(total, 0.0, 1.0))

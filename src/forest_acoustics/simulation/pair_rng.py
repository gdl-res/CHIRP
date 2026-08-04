"""Counter-based random draws for (call, receiver) detection pairs.

Why this exists
---------------
:func:`~forest_acoustics.acoustics.detection.observe_calls` draws from a
sequential :class:`numpy.random.Generator`, so the values a given call receives
depend on how many *other* calls were in the same batch. Under the corrected
multi-receiver model that is fatal in three ways:

1. **Pruning would change results.** Dropping a pair that could not plausibly
   have been detected would shift every subsequent draw, so the optimized and
   reference matchers could not be compared by equality -- only statistically.
2. **Iteration order would matter.** Chunking a large pair array, or evaluating
   intervals in a different order, would silently change the outcome.
3. **Memory could not be bounded.** Evaluating pairs in fixed-size chunks is
   only safe if chunk boundaries are irrelevant to the values drawn.

:class:`PairRandom` removes all three by making each pair's draws a pure
function of ``(stream key, receiver_id, call_index, slot)``. The pair
``(r, c)`` gets the same numbers regardless of whether it was evaluated first,
last, alone, or not at all. Gate 2's "reference and optimized agree" then
becomes exact array equality rather than a tolerance argument.

The mixing function
-------------------
A SplitMix64-style finalizer over 64-bit lanes, evaluated vectorized in numpy.
It is deliberately simple, dependency-free, and **frozen**: it is part of the
reproducibility contract, so changing the constants changes recorded results.
Statistical quality requirements here are modest -- the draws must be uniform
and independent across both the receiver and call axes, which
``tests/unit/test_pair_rng.py`` checks directly -- and this is not a
cryptographic construction.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from forest_acoustics.simulation.seeds import SeedManager

__all__ = ["PairRandom"]

# SplitMix64 constants (Steele, Lea & Flood 2014). Frozen: part of the
# reproducibility contract.
_GOLDEN_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_MIX_A = np.uint64(0xBF58476D1CE4E5B9)
_MIX_B = np.uint64(0x94D049BB133111EB)
_SHIFT_30 = np.uint64(30)
_SHIFT_27 = np.uint64(27)
_SHIFT_31 = np.uint64(31)

#: Mantissa shift turning a uint64 into a float64 in [0, 1) with 53 bits of
#: resolution -- the same construction numpy uses internally.
_MANTISSA_SHIFT = np.uint64(11)
_TWO_POW_NEG_53 = float(2.0**-53)

#: Distinct lanes so the propagation and detection draws for one pair are
#: independent of each other.
_SLOT_PROPAGATION_A = np.uint64(0x1000)
_SLOT_PROPAGATION_B = np.uint64(0x2000)
_SLOT_DETECTION = np.uint64(0x3000)

#: Guards `sqrt(-2 log u)` against `u == 0` in the Box-Muller transform.
_EPS = float(np.finfo(np.float64).tiny)


def _splitmix64(value: NDArray[np.uint64]) -> NDArray[np.uint64]:
    """Vectorized SplitMix64 finalizer."""
    with np.errstate(over="ignore"):
        z = value + _GOLDEN_GAMMA
        z = (z ^ (z >> _SHIFT_30)) * _MIX_A
        z = (z ^ (z >> _SHIFT_27)) * _MIX_B
        return np.asarray(z ^ (z >> _SHIFT_31), dtype=np.uint64)


def _uniform(
    key: np.uint64,
    receiver_id: NDArray[np.uint64],
    call_index: NDArray[np.uint64],
    slot: np.uint64,
) -> NDArray[np.float64]:
    """Uniform ``[0, 1)`` draws for each pair, in the given lane."""
    with np.errstate(over="ignore"):
        # Mix the two identifiers into separate bit regions before hashing so
        # that (r, c) and (c, r) do not collide.
        mixed = _splitmix64(receiver_id * _GOLDEN_GAMMA + key + slot)
        mixed = _splitmix64(mixed ^ (call_index + _GOLDEN_GAMMA))
    return np.asarray((mixed >> _MANTISSA_SHIFT).astype(np.float64) * _TWO_POW_NEG_53)


class PairRandom:
    """Position-independent random draws for (call, receiver) pairs.

    Parameters
    ----------
    sm:
        A replication-level seed manager.
    namespace:
        The RNG namespace keying this platform's observation draws, e.g.
        ``"platform/uav/sensor"``. Different platforms therefore get
        independent draws over the same shared truth.
    """

    __slots__ = ("_key", "namespace")

    def __init__(self, sm: SeedManager, namespace: str) -> None:
        self.namespace = namespace
        state = sm.stream_seed_sequence(namespace).generate_state(2, dtype=np.uint32)
        self._key = np.uint64(int(state[0]) << 32 | int(state[1]))

    def propagation_normal(
        self, receiver_id: np.ndarray, call_index: np.ndarray
    ) -> NDArray[np.float64]:
        """Standard-normal propagation deviates, one per pair.

        Box-Muller over two independent uniform lanes, so the result is a pure
        function of the pair identity.
        """
        r = np.asarray(receiver_id, dtype=np.uint64)
        c = np.asarray(call_index, dtype=np.uint64)
        u1 = _uniform(self._key, r, c, _SLOT_PROPAGATION_A)
        u2 = _uniform(self._key, r, c, _SLOT_PROPAGATION_B)
        radius = np.sqrt(-2.0 * np.log(np.maximum(u1, _EPS)))
        return np.asarray(radius * np.cos(2.0 * np.pi * u2), dtype=np.float64)

    def detection_uniform(
        self, receiver_id: np.ndarray, call_index: np.ndarray
    ) -> NDArray[np.float64]:
        """Uniform ``[0, 1)`` deviates used to threshold detection probability."""
        return _uniform(
            self._key,
            np.asarray(receiver_id, dtype=np.uint64),
            np.asarray(call_index, dtype=np.uint64),
            _SLOT_DETECTION,
        )

    def draws(
        self, receiver_id: np.ndarray, call_index: np.ndarray
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Both draw arrays for a pair batch, as ``(normal, uniform)``."""
        return (
            self.propagation_normal(receiver_id, call_index),
            self.detection_uniform(receiver_id, call_index),
        )

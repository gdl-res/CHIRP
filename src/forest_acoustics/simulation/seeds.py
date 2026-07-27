"""Deterministic seed management for independent, reproducible RNG streams.

CLAUDE.md's "Deterministic reproducibility" requirement calls for a master
random seed, derived seeds per module and per replication, and independent
random-number streams for landscape generation, species occurrence, animal
movement, call generation, propagation variability, sensor noise, classifier
outcomes, and route-policy randomness.

This module implements that contract on top of :class:`numpy.random.SeedSequence`,
which is the standard NumPy mechanism for deriving statistically independent
random streams from a single integer seed.

Design
------
Every stream (and every replication) is identified by a fixed
``(entropy, spawn_key)`` pair. Because :class:`numpy.random.SeedSequence`
construction is a pure function of its ``entropy`` and ``spawn_key`` (it does
not mutate any external state), deriving sequences this way -- rather than by
repeatedly calling ``SeedSequence.spawn`` on a shared, stateful parent -- makes
every derivation idempotent: calling :meth:`SeedManager.generator` or
:meth:`SeedManager.replication` twice with the same arguments always yields
seed sequences with identical state, regardless of call order or how many
other streams/replications have been requested in the meantime.

Namespacing tags keep the different derivation "families" from colliding:

- master-manager streams use ``spawn_key = (_STREAM_TAG, stream_index)``;
- a replication's own identity uses ``spawn_key = (_REPLICATION_TAG, rep_id)``;
- a replication's per-stream children use
  ``spawn_key = (_REPLICATION_TAG, rep_id, stream_index)``.

Tuples of different lengths/contents never collide under SeedSequence's
hashing, so master streams, replication identities, and replication streams
are all mutually independent.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

__all__ = ["STREAM_NAMES", "SeedManager"]

#: Names of the independent random-number streams required by
#: CLAUDE.md's reproducibility section. Order is significant: it fixes the
#: spawn-key index assigned to each stream and must not be reordered without
#: breaking reproducibility of previously recorded seeds.
STREAM_NAMES: tuple[str, ...] = (
    "landscape",
    "occurrence",
    "movement",
    "calls",
    "propagation",
    "sensor",
    "classifier",
    "routing",
)

_STREAM_TAG = 0
_REPLICATION_TAG = 1


def _seed_sequence(master_seed: int, spawn_key: tuple[int, ...]) -> np.random.SeedSequence:
    """Deterministically derive a child seed sequence from ``master_seed``.

    Using an explicit ``spawn_key`` (rather than calling ``.spawn()`` on a
    shared, stateful parent sequence) makes the derivation a pure function of
    its arguments: repeated calls with the same arguments always produce a
    seed sequence with identical state.
    """
    return np.random.SeedSequence(entropy=master_seed, spawn_key=spawn_key)


def _stream_sequences_for(
    master_seed: int, spawn_key_prefix: tuple[int, ...]
) -> dict[str, np.random.SeedSequence]:
    """Build the per-stream seed sequence mapping for a given key prefix."""
    return {
        name: _seed_sequence(master_seed, (*spawn_key_prefix, index))
        for index, name in enumerate(STREAM_NAMES)
    }


class SeedManager:
    """Deterministic source of independent RNG streams for one simulation run.

    Parameters
    ----------
    master_seed:
        The single top-level integer seed for the run. All streams and all
        replications derived from this manager (or from a fresh manager
        constructed with the same ``master_seed``) are fully determined by
        this value.

    Attributes
    ----------
    master_seed:
        The master seed this manager (and any of its replications) was
        ultimately derived from.
    replication_id:
        ``None`` for the root/master manager. For a manager returned by
        :meth:`replication`, the replication index it represents.
    """

    __slots__ = ("master_seed", "replication_id", "_stream_sequences", "_own_sequence")

    def __init__(
        self,
        master_seed: int,
        *,
        replication_id: int | None = None,
        _stream_sequences: Mapping[str, np.random.SeedSequence] | None = None,
    ) -> None:
        self.master_seed = master_seed
        self.replication_id = replication_id

        if _stream_sequences is not None:
            # Internal path used by `replication()`: streams were already
            # derived with the replication-specific spawn key prefix.
            self._stream_sequences: dict[str, np.random.SeedSequence] = dict(_stream_sequences)
        else:
            self._stream_sequences = _stream_sequences_for(master_seed, (_STREAM_TAG,))

        if replication_id is None:
            self._own_sequence = np.random.SeedSequence(entropy=master_seed)
        else:
            self._own_sequence = _seed_sequence(master_seed, (_REPLICATION_TAG, replication_id))

    def generator(self, stream: str) -> np.random.Generator:
        """Return an independent :class:`numpy.random.Generator` for ``stream``.

        Calling this method more than once with the same stream name on the
        same manager instance always returns a generator seeded to produce
        the identical sequence of draws (deterministic, non-consuming
        derivation).

        Raises
        ------
        ValueError
            If ``stream`` is not one of :data:`STREAM_NAMES`.
        """
        try:
            sequence = self._stream_sequences[stream]
        except KeyError:
            raise ValueError(
                f"Unknown RNG stream {stream!r}; expected one of {STREAM_NAMES}"
            ) from None
        return np.random.default_rng(sequence)

    def replication(self, rep_id: int) -> SeedManager:
        """Return a new child manager for Monte Carlo replication ``rep_id``.

        The child's streams are derived deterministically from
        ``(master_seed, rep_id)`` and are independent both from this
        manager's own streams and from every other replication's streams.
        """
        stream_sequences = _stream_sequences_for(self.master_seed, (_REPLICATION_TAG, rep_id))
        return SeedManager(
            self.master_seed,
            replication_id=rep_id,
            _stream_sequences=stream_sequences,
        )

    def replication_seed(self) -> int:
        """Return a stable integer identifying this manager's seed state.

        Suitable for recording in output-row provenance (e.g. alongside
        ``scenario_id``/``replication_id``). Deterministic for a given
        ``(master_seed, replication_id)`` pair and differs across
        replications.
        """
        state = self._own_sequence.generate_state(1, dtype=np.uint32)
        return int(state[0])

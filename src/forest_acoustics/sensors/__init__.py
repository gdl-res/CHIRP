"""Microphone, array, platform self-noise, and classifier response models.

Milestone-2 public API: passband/noise-combination/array-gain helpers in
:mod:`.microphone`, the mode-dependent platform self-noise table in
:mod:`.platform_noise`, and the :class:`~.classifier.PerfectClassifier` /
:class:`~.classifier.ConfusionMatrixClassifier` response models.
"""

from .classifier import ConfusionMatrixClassifier, PerfectClassifier
from .microphone import array_gain_db, effective_noise_db, in_passband
from .platform_noise import PLATFORM_NOISE_DB, platform_noise_db

__all__ = [
    "PLATFORM_NOISE_DB",
    "ConfusionMatrixClassifier",
    "PerfectClassifier",
    "array_gain_db",
    "effective_noise_db",
    "in_passband",
    "platform_noise_db",
]

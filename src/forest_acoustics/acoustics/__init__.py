"""Sound source, propagation, attenuation, masking, and detection models.

Milestone-2 public API: the independently testable loss terms in
:mod:`.attenuation`, the minimum-viable propagation model in
:mod:`.propagation`, the decibel-power-combination utility in
:mod:`.masking`, and the SNR/detection-probability model plus the top-level
:func:`observe_calls` entry point in :mod:`.detection`.
"""

from .attenuation import atmospheric_loss_db, spreading_loss_db, vegetation_loss_db
from .detection import detection_probability, observe_calls, sample_detection, snr_db
from .masking import combine_levels_db
from .propagation import distance_3d_m, received_level_db

__all__ = [
    "atmospheric_loss_db",
    "combine_levels_db",
    "detection_probability",
    "distance_3d_m",
    "observe_calls",
    "received_level_db",
    "sample_detection",
    "snr_db",
    "spreading_loss_db",
    "vegetation_loss_db",
]

"""Platform-induced behavioral disturbance, suppression, recovery, and displacement.

Milestone-3 public API (math-model doc §7): the spatial exposure kernel in
:mod:`.exposure`, the elapsed-time recovery shape in :mod:`.recovery`, and
the call-set thinning (suppression) entry points in :mod:`.suppression`.

Milestone-6 disturbance-STUDY analytics (math-model doc §13 and §7.6): the
effective-recording-time and minimum-settling-time analysis in
:mod:`.effective_recording`, and the habituation / multi-pass cumulative
suppression analysis in :mod:`.repeated`.
"""

from .effective_recording import (
    effective_recording_fraction,
    effective_recording_time_s,
    min_settling_time_s,
    recovery_curve,
)
from .exposure import exposure_factor, horizontal_decay, vertical_sensitivity
from .recovery import recovery_multiplier, suppression_at_elapsed
from .repeated import cumulative_suppression, habituated_amplitude
from .suppression import apply_suppression, suppression_probability

__all__ = [
    "apply_suppression",
    "cumulative_suppression",
    "effective_recording_fraction",
    "effective_recording_time_s",
    "exposure_factor",
    "habituated_amplitude",
    "horizontal_decay",
    "min_settling_time_s",
    "recovery_curve",
    "recovery_multiplier",
    "suppression_at_elapsed",
    "suppression_probability",
    "vertical_sensitivity",
]

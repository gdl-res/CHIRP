"""Platform-induced behavioral disturbance, suppression, recovery, and displacement.

Milestone-3 public API (math-model doc §7): the spatial exposure kernel in
:mod:`.exposure`, the elapsed-time recovery shape in :mod:`.recovery`, and
the call-set thinning (suppression) entry points in :mod:`.suppression`.
"""

from .exposure import exposure_factor, horizontal_decay, vertical_sensitivity
from .recovery import recovery_multiplier, suppression_at_elapsed
from .suppression import apply_suppression, suppression_probability

__all__ = [
    "apply_suppression",
    "exposure_factor",
    "horizontal_decay",
    "recovery_multiplier",
    "suppression_at_elapsed",
    "suppression_probability",
    "vertical_sensitivity",
]

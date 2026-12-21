"""Per-platform adapters for the corrected survey pipeline.

Each adapter answers the only two questions that remain platform-specific once
truth generation and detection are shared:

``plan``
    Where are this platform's receivers, and when are they live?
``disturb``
    Which calls survive this platform's behavioral disturbance?

Everything downstream -- matching, history construction, metrics -- is identical
across platforms, which is what makes cross-platform differences attributable to
the sampling design rather than to three separately-written pipelines.
"""

from __future__ import annotations

from .base import PlatformAdapter, PlatformPlan, get_adapter

__all__ = ["PlatformAdapter", "PlatformPlan", "get_adapter"]

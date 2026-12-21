"""Shared pieces of the `paper_v1` manuscript programme.

Kept separate from ``scripts/sensitivity`` because that package is the older
programme's design and must stay frozen: its manifests are executed and its
results published. The analysis *machinery* in ``sensitivity.core`` and
``sensitivity.qc`` is programme-agnostic and is imported here rather than
copied.
"""

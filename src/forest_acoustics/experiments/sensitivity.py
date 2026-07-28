"""Variance-based (Sobol) global sensitivity analysis.

Implements the Saltelli sampling scheme and the Jansen (1999) / Saltelli
(2010) estimators for first-order (``S_i``) and total-order (``S_Ti``)
Sobol sensitivity indices, generic over any scalar function of a parameter
vector. This module has no dependency on the rest of the simulator: it is a
pure numpy implementation intended to be pointed at an arbitrary model
output (a scenario's metric, an aggregated experiment column, or an
analytic test function).

Background
----------
For a scalar model output ``Y = f(X_1, ..., X_D)`` with independent inputs,
the Sobol first-order index ``S_i`` measures the fraction of ``Var(Y)``
explained by ``X_i`` alone, and the total-order index ``S_Ti`` measures the
fraction of ``Var(Y)`` explained by ``X_i`` and all of its interactions
with the other inputs. ``S_i <= S_Ti`` always; ``S_Ti - S_i`` (or, more
precisely, the gap between the sum of first-order indices and 1) indicates
interaction effects.

Sampling
--------
:func:`sobol_sample` draws two independent ``(n_base, D)`` base matrices
``A`` and ``B`` (plain uniform draws scaled to ``bounds`` -- a full
Latin-hypercube or quasi-random (Sobol') sequence would reduce estimator
variance for a fixed ``n_base`` but is not implemented here to keep this
module numpy-only and dependency-free; ``n_base`` can be increased instead
to control estimator noise), then builds ``D`` "radial" matrices ``AB_i``,
each equal to ``A`` with column ``i`` replaced by ``B``'s column ``i``.
Evaluating the model on ``A``, ``B``, and every ``AB_i`` costs
``n_base * (D + 2)`` model runs -- the standard Saltelli sampling cost.

Estimators
----------
Both indices below use the Jansen (1999) mean-squared-difference
estimators, which are numerically well-behaved and only require the ``A``,
``B``, and ``AB_i`` outputs (no extra ``BA_i`` matrices):

.. code-block:: text

    Var(Y)  ~= var(concatenate(y_A, y_B))
    S_i     ~= (Var(Y) - 0.5 * mean((y_B - y_AB_i) ** 2)) / Var(Y)
    S_Ti    ~= 0.5 * mean((y_A - y_AB_i) ** 2) / Var(Y)

``S_i`` and ``S_Ti`` are finite-sample estimates and can fall slightly
outside ``[0, 1]`` due to estimator noise (especially for indices near
zero, or when ``Var(Y)`` is estimated from a small ``n_base``). They are
clipped to ``[0.0, 1.5]`` -- wide enough that genuine estimator noise is
still visible (a small negative or slightly-over-1 index is expected) while
guarding against nonsensical outliers if ``Var(Y)`` underflows to (near)
zero.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "SobolResult",
    "analyze_sobol",
    "sobol_indices",
    "sobol_sample",
]

_CLIP_LOW = 0.0
_CLIP_HIGH = 1.5


@dataclass
class SobolResult:
    """First- and total-order Sobol indices for a set of named parameters."""

    param_names: list[str]
    first_order: np.ndarray
    total_order: np.ndarray
    n_base: int

    def as_dataframe(self) -> pd.DataFrame:
        """Return the indices as a tidy ``(param, first_order, total_order)`` table."""
        return pd.DataFrame(
            {
                "param": self.param_names,
                "first_order": self.first_order,
                "total_order": self.total_order,
            }
        )


def sobol_sample(
    bounds: Sequence[tuple[float, float]],
    n_base: int,
    *,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Draw Saltelli-style sample matrices for Sobol index estimation.

    Parameters
    ----------
    bounds:
        Per-parameter ``(low, high)`` range, length ``D``.
    n_base:
        Number of base sample rows. Total model evaluations required to use
        the output is ``n_base * (D + 2)``.
    seed:
        Seed for ``numpy.random.default_rng``. Identical ``(bounds, n_base,
        seed)`` always produces identical matrices.

    Returns
    -------
    A tuple ``(A, B, AB)`` where ``A`` and ``B`` are independent ``(n_base,
    D)`` uniform draws scaled to ``bounds``, and ``AB`` is a list of ``D``
    matrices, each ``(n_base, D)``, where ``AB[i]`` equals ``A`` with column
    ``i`` replaced by ``B``'s column ``i``.
    """
    if n_base <= 0:
        raise ValueError(f"n_base must be positive, got {n_base}")
    n_params = len(bounds)
    if n_params == 0:
        raise ValueError("bounds must contain at least one (low, high) pair")
    for bound_low, bound_high in bounds:
        if not bound_high > bound_low:
            raise ValueError(f"each bound must satisfy high > low, got ({bound_low}, {bound_high})")

    rng = np.random.default_rng(seed)
    low_bounds = np.array([b[0] for b in bounds], dtype=float)
    high_bounds = np.array([b[1] for b in bounds], dtype=float)
    span = high_bounds - low_bounds

    # Draw one combined uniform block so that A and B are independent draws
    # from the same underlying stream (rather than two separate rng calls,
    # which would also be independent but this keeps the draw order
    # explicit and easy to reason about for determinism).
    unit_a = rng.random((n_base, n_params))
    unit_b = rng.random((n_base, n_params))
    a = low_bounds + unit_a * span
    b = low_bounds + unit_b * span

    ab_matrices: list[np.ndarray] = []
    for i in range(n_params):
        ab_i = a.copy()
        ab_i[:, i] = b[:, i]
        ab_matrices.append(ab_i)

    return a, b, ab_matrices


def sobol_indices(
    y_a: np.ndarray,
    y_b: np.ndarray,
    y_ab: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate first- and total-order Sobol indices (Jansen 1999 estimators).

    Parameters
    ----------
    y_a, y_b:
        Model outputs evaluated on the ``A`` and ``B`` matrices from
        :func:`sobol_sample`, each shape ``(n_base,)``.
    y_ab:
        Model outputs evaluated on each ``AB_i`` matrix, a length-``D``
        sequence of ``(n_base,)`` arrays.

    Returns
    -------
    ``(first_order, total_order)``, each a length-``D`` array, clipped to
    ``[0.0, 1.5]`` (see module docstring for why the clip range is wide
    rather than the textbook ``[0, 1]``).
    """
    y_a = np.asarray(y_a, dtype=float)
    y_b = np.asarray(y_b, dtype=float)
    if y_a.shape != y_b.shape:
        raise ValueError(f"y_a and y_b must have the same shape, got {y_a.shape} vs {y_b.shape}")

    combined = np.concatenate([y_a, y_b])
    variance = float(np.var(combined))

    n_params = len(y_ab)
    first_order = np.empty(n_params, dtype=float)
    total_order = np.empty(n_params, dtype=float)

    if variance <= 0.0:
        # Degenerate model output (constant function): indices are undefined;
        # report zero rather than dividing by zero.
        first_order[:] = 0.0
        total_order[:] = 0.0
        return first_order, total_order

    for i, y_ab_i in enumerate(y_ab):
        y_ab_i = np.asarray(y_ab_i, dtype=float)
        first_order[i] = (variance - 0.5 * np.mean((y_b - y_ab_i) ** 2)) / variance
        total_order[i] = 0.5 * np.mean((y_a - y_ab_i) ** 2) / variance

    np.clip(first_order, _CLIP_LOW, _CLIP_HIGH, out=first_order)
    np.clip(total_order, _CLIP_LOW, _CLIP_HIGH, out=total_order)
    return first_order, total_order


def analyze_sobol(
    func: Callable[[np.ndarray], float],
    bounds: Sequence[tuple[float, float]],
    param_names: Sequence[str],
    *,
    n_base: int = 1024,
    seed: int = 0,
) -> SobolResult:
    """Sample, evaluate, and estimate Sobol indices for ``func`` over ``bounds``.

    ``func`` is called once per sample row (``n_base * (len(bounds) + 2)``
    calls total) with a 1-D parameter vector and must return a single
    float. For a vectorized model, evaluate the returned ``sobol_sample``
    matrices directly and call :func:`sobol_indices` instead of this
    convenience wrapper.

    Parameters
    ----------
    func:
        Model function, ``param_vector -> float``.
    bounds:
        Per-parameter ``(low, high)`` range, same length as ``param_names``.
    param_names:
        Human-readable parameter names, in the same order as ``bounds``.
    n_base:
        Number of base sample rows (see :func:`sobol_sample`). Kept modest
        by default since ``func`` may be expensive.
    seed:
        Seed forwarded to :func:`sobol_sample`.
    """
    if len(bounds) != len(param_names):
        raise ValueError(
            f"bounds and param_names must have the same length, "
            f"got {len(bounds)} and {len(param_names)}"
        )

    a, b, ab_matrices = sobol_sample(bounds, n_base, seed=seed)

    y_a = np.array([func(row) for row in a], dtype=float)
    y_b = np.array([func(row) for row in b], dtype=float)
    y_ab = [np.array([func(row) for row in ab_i], dtype=float) for ab_i in ab_matrices]

    first_order, total_order = sobol_indices(y_a, y_b, y_ab)

    return SobolResult(
        param_names=list(param_names),
        first_order=first_order,
        total_order=total_order,
        n_base=n_base,
    )

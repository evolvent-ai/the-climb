"""Trusted float64 KKT verifier for bounded-row and bounded-variable LPs.

The implementation follows the row/variable-bound formulation recorded in the
canonical proposal. It deliberately does not consume solver-reported status,
objective, residuals, iterations, or runtime.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class KKTResult:
    rho_primal: float
    rho_dual: float
    rho_stationarity: float
    rho_gap: float
    error: float
    primal_objective: float
    dual_objective: float

    def to_dict(self) -> dict[str, float | None]:
        # An infinite support function is an ordinary failed certificate.
        # Preserve that outcome in strict JSON without turning it into a
        # trusted evaluator serialization failure.
        return {name: value if np.isfinite(value) else None for name, value in asdict(self).items()}


def _vector(name: str, value: Any, size: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite float64 values")
    return array


def _bounds(name: str, lower: Any, upper: Any, size: int) -> tuple[np.ndarray, np.ndarray]:
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if lo.shape != (size,) or hi.shape != (size,):
        raise ValueError(f"{name} bounds must both have shape ({size},)")
    if np.any(np.isnan(lo)) or np.any(np.isnan(hi)):
        raise ValueError(f"{name} bounds may not contain NaN")
    if np.any(lo > hi):
        raise ValueError(f"{name} lower bound exceeds upper bound")
    return lo, hi


def _finite_bound_norm(lower: np.ndarray, upper: np.ndarray) -> float:
    finite = np.concatenate((lower[np.isfinite(lower)], upper[np.isfinite(upper)]))
    return float(np.linalg.norm(finite)) if finite.size else 0.0


def _interval_violation(value: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    below = np.zeros_like(value)
    above = np.zeros_like(value)
    lower_finite = np.isfinite(lower)
    upper_finite = np.isfinite(upper)
    below[lower_finite] = np.maximum(lower[lower_finite] - value[lower_finite], 0.0)
    above[upper_finite] = np.maximum(value[upper_finite] - upper[upper_finite], 0.0)
    return float(np.linalg.norm(below + above))


def _dual_cone_distance(value: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Distance to vectors whose interval support function is finite.

    This is applied to ``y``/``r`` after accounting for the proposal's
    ``p(-y)``/``p(-r)`` convention: lower-only coordinates require nonnegative
    values, upper-only coordinates require nonpositive values, free primal
    coordinates require a zero dual value, and ranged/fixed coordinates allow
    either sign.
    """

    lower_finite = np.isfinite(lower)
    upper_finite = np.isfinite(upper)
    violation = np.zeros_like(value)
    lower_only = lower_finite & ~upper_finite
    upper_only = ~lower_finite & upper_finite
    free = ~lower_finite & ~upper_finite
    violation[lower_only] = np.minimum(value[lower_only], 0.0)
    violation[upper_only] = np.maximum(value[upper_only], 0.0)
    violation[free] = value[free]
    return float(np.linalg.norm(violation))


def _support(value: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Compute ``max lower<=z<=upper value^T z`` without ``0 * inf``."""

    positive = value > 0.0
    negative = value < 0.0
    if np.any(positive & ~np.isfinite(upper)) or np.any(negative & ~np.isfinite(lower)):
        return float("inf")
    total = 0.0
    if np.any(positive):
        total += float(np.dot(value[positive], upper[positive]))
    if np.any(negative):
        total += float(np.dot(value[negative], lower[negative]))
    return total


def _maximum_residual(*values: float) -> float:
    """A nonfinite component invalidates a certificate, including NaN."""
    return max(values) if all(np.isfinite(value) for value in values) else float("inf")


def verify_kkt(
    matrix: Any,
    objective: Any,
    constraint_lower: Any,
    constraint_upper: Any,
    variable_lower: Any,
    variable_upper: Any,
    primal: Any,
    dual: Any,
    reduced_cost: Any | None = None,
) -> KKTResult:
    """Recompute normalized primal, dual, and gap residuals in float64."""

    shape = getattr(matrix, "shape", None)
    if not isinstance(shape, tuple) or len(shape) != 2:
        raise ValueError("matrix must expose a two-dimensional shape")
    m, n = (int(shape[0]), int(shape[1]))
    c = _vector("objective", objective, n)
    x = _vector("primal", primal, n)
    y = _vector("dual", dual, m)
    lc, uc = _bounds("constraint", constraint_lower, constraint_upper, m)
    lv, uv = _bounds("variable", variable_lower, variable_upper, n)

    ax = np.asarray(matrix @ x, dtype=np.float64).reshape(-1)
    aty = np.asarray(matrix.T @ y, dtype=np.float64).reshape(-1)
    if ax.shape != (m,) or aty.shape != (n,):
        raise ValueError("matrix products have inconsistent dimensions")
    if not np.all(np.isfinite(ax)) or not np.all(np.isfinite(aty)):
        raise ValueError("matrix products must be finite")

    rho_constraints = _interval_violation(ax, lc, uc) / (1.0 + _finite_bound_norm(lc, uc))
    rho_variables = _interval_violation(x, lv, uv) / (1.0 + _finite_bound_norm(lv, uv))
    rho_primal = _maximum_residual(rho_constraints, rho_variables)

    r = c - aty if reduced_cost is None else _vector("reduced_cost", reduced_cost, n)
    rho_stationarity = float(np.linalg.norm(c - aty - r)) / (
        1.0 + float(np.linalg.norm(c))
    )
    rho_y = _dual_cone_distance(y, lc, uc) / (1.0 + float(np.linalg.norm(y)))
    rho_r = _dual_cone_distance(r, lv, uv) / (
        1.0 + float(np.linalg.norm(c))
    )
    rho_dual = _maximum_residual(rho_y, rho_r, rho_stationarity)

    primal_objective = float(np.dot(c, x))
    row_support = _support(-y, lc, uc)
    variable_support = _support(-r, lv, uv)
    dual_objective = -row_support - variable_support
    gap_numerator = abs(primal_objective - dual_objective)
    gap_denominator = 1.0 + abs(primal_objective) + abs(dual_objective)
    if np.isfinite(gap_numerator) and np.isfinite(gap_denominator):
        rho_gap = gap_numerator / gap_denominator
    else:
        rho_gap = float("inf")
    error = _maximum_residual(rho_primal, rho_dual, rho_gap)
    return KKTResult(
        rho_primal=float(rho_primal),
        rho_dual=float(rho_dual),
        rho_stationarity=float(rho_stationarity),
        rho_gap=float(rho_gap),
        error=float(error),
        primal_objective=primal_objective,
        dual_objective=float(dual_objective),
    )


def certified(result: KKTResult, epsilon: float) -> bool:
    return bool(np.isfinite(result.error) and 0.0 <= result.error <= float(epsilon))

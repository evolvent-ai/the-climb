"""Anytime convex QCQP solver for diagonal-plus-factor operators and boxes."""

from __future__ import annotations

import math
import time

import numpy as np


class BudgetExpired(Exception):
    """Leave a nested linear solve and return the last accepted point."""


class Progress:
    """Compare primal iterates with a common, monotonically improving dual bound.

    At the origin both normalized errors are at most one under the public
    scaling. Use ten geometric tolerances down to the accuracy floor to
    schedule reports. The lower bound is a floating point estimate.
    """

    tolerances = tuple(10.0 ** (-14 * k / 10) for k in range(1, 11))

    def __init__(self, case, report_checkpoint):
        self.report = report_checkpoint
        self.best = np.zeros(int(case["dimension"]), dtype=np.float64)
        self.objective = 0.0
        initial = -case["constraint_rhs"] / case["constraint_scale"]
        self.violation = max(0.0, float(np.max(initial)))
        self.lower_bound = -math.inf
        self.level = 0

    def observe(self, x, value, lower, violation):
        if not all(math.isfinite(v) for v in (value, lower, violation)):
            return math.inf
        self.lower_bound = max(self.lower_bound, lower)
        scale = 1.0 + abs(self.lower_bound)
        error = max(0.0, violation, (value - self.lower_bound) / scale)
        previous = max(self.violation, (self.objective - self.lower_bound) / scale)
        report_due = self.level < len(self.tolerances) and error <= self.tolerances[self.level]
        if error > previous and not report_due:
            return error
        point = x if isinstance(x, np.ndarray) else x.cpu().numpy()
        if not np.isfinite(point).all():
            return math.inf
        if error <= previous:
            self.best = point.copy()
            self.objective = value
            self.violation = max(0.0, violation)
        if report_due:
            while self.level < len(self.tolerances) and error <= self.tolerances[self.level]:
                self.level += 1
            self.report(point.copy())
        return error


def multiplier_step(matrix, residual, current, check_time):
    """Maximize the concave dual model with nonnegative updated multipliers."""
    active = current > 0.0
    tolerance = 2e-15 * (1.0 + np.max(np.abs(residual)))
    for iteration in range(6 * len(current)):
        check_time()
        # Work in increments to preserve small updates near stationarity.
        delta = np.where(active, 0.0, -current)
        if np.any(active):
            rhs = (residual - matrix @ delta)[active]
            block = matrix[np.ix_(active, active)]
            try:
                delta[active] = np.linalg.solve(block, rhs)
            except np.linalg.LinAlgError:
                # Dependent rows may have nonunique multipliers.
                delta[active] = np.linalg.lstsq(block, rhs, rcond=None)[0]
        updated = current + delta
        reduced_gradient = residual - matrix @ delta
        negative = active & (updated < -tolerance)
        violated = (~active) & (reduced_gradient > tolerance)
        if not np.any(negative | violated):
            break
        if iteration < 6:
            active = (active & ~negative) | violated
        elif np.any(negative):
            active[np.argmin(updated)] = False
        else:
            active[np.argmax(np.where(active, -np.inf, reduced_gradient))] = True
    return np.maximum(updated, 0.0), np.maximum(delta, -current)


def solve_dense(case, progress, check_time):
    """Projected Newton steps with an active set for the small dual QP."""
    n, m = int(case["dimension"]), int(case["num_constraints"])
    lower, upper = case["lower_bound"], case["upper_bound"]
    factor = case["objective_factor"]
    objective_matrix = factor.T @ factor
    objective_matrix.flat[:: n + 1] += case["objective_diag"]
    c = case["objective_linear"]
    factors = case["constraint_factor"]
    check_time()
    matrices = factors.transpose(0, 2, 1) @ factors
    indices = np.arange(n)
    matrices[:, indices, indices] += case["constraint_diag"]
    scale = case["row_scale"]
    matrices /= scale[:, None, None]
    flat = matrices.reshape(m, -1)
    stacked = matrices.reshape(-1, n)
    linear = case["constraint_linear"] / scale[:, None]
    rhs = case["constraint_rhs"] / scale
    error_scale = case["constraint_scale"] / scale

    x = np.zeros(n)
    z = np.full(m, 0.35)
    regularization = 1.0
    max_steps = 48
    for iteration in range(max_steps + 1):
        check_time()
        hx = objective_matrix @ x
        row_products = (stacked @ x).reshape(m, n)
        jacobian = row_products + linear
        g = (0.5 * row_products + linear) @ x - rhs
        lag_gradient = hx + c + z @ jacobian
        objective = (0.5 * hx + c) @ x
        # Minimize the affine support of the Lagrangian over the box.
        corner_step = np.where(lag_gradient > 0.0, lower - x, upper - x)
        bound = objective + z @ g + lag_gradient @ corner_step
        error = progress.observe(x, objective, bound, np.max(g / error_scale))
        if iteration == max_steps or error <= 7e-15 or not math.isfinite(error):
            break

        fixed = ((x == lower) & (lag_gradient > 0.0)) | ((x == upper) & (lag_gradient < 0.0))
        free = ~fixed
        if not np.any(free):
            break
        check_time()
        hessian = objective_matrix + (z @ flat).reshape(n, n)
        hessian.flat[:: n + 1] += regularization
        rows = jacobian[:, free]
        try:
            directions = np.linalg.solve(
                hessian[np.ix_(free, free)],
                np.column_stack((-lag_gradient[free], rows.T)),
            )
            unconstrained = directions[:, 0]
            responses = directions[:, 1:]
            schur = rows @ responses
            diagonal = schur.diagonal()
            row_scale = np.where(diagonal > 0, diagonal, 1.0) ** -0.5
            schur *= row_scale[:, None]
            schur *= row_scale
            y, delta = multiplier_step(
                schur, row_scale * (g + rows @ unconstrained), z / row_scale, check_time
            )
        except np.linalg.LinAlgError:
            break
        trial = x.copy()
        trial[free] += unconstrained - responses @ (row_scale * delta)
        x = np.clip(trial, lower, upper)
        z = row_scale * y
        regularization *= 0.25


def solve(case: dict, time_limit_s: float, seed: int, config: dict, report_checkpoint) -> np.ndarray:
    """Use the supplied remaining wall time, including all backend setup."""
    started = time.perf_counter()
    margin = max(0.0, float(config.get("time_margin_s", 4.0)))
    deadline = started + float(time_limit_s) - margin
    progress = Progress(case, report_checkpoint)

    def check_time():
        if time.perf_counter() >= deadline:
            raise BudgetExpired

    try:
        check_time()
        # Square or tall factors can be replaced by Grams without expanding
        # storage. Keep short factors implicit and import PyTorch only there.
        if case["rank"] >= case["dimension"]:
            solve_dense(case, progress, check_time)
        else:
            from gpu_backend import solve_structured

            check_time()
            solve_structured(case, config, progress, check_time)
    except BudgetExpired:
        pass
    return progress.best

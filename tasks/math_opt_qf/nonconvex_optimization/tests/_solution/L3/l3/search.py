"""A per-call query ledger, diagonal probes and projected L-BFGS."""

from __future__ import annotations

import time

import numpy as np


class BudgetStop(Exception):
    """The query allowance or the soft wall clock limit has been reached."""


class Search:
    def __init__(self, oracle, bounds, budget, seed, config):
        seconds = {640: 60, 2560: 120, 10240: 210}.get(len(bounds), 60)
        self.deadline = time.monotonic() + seconds * 0.95
        self.lower, self.upper = np.asarray(bounds, dtype=np.float64).T
        self.origin = 0.5 * self.lower + 0.5 * self.upper
        self.best_x = self.origin.copy()
        self.best = np.inf
        self.axis = np.ones_like(self.origin)
        self.rng = np.random.default_rng(seed)
        self.config = dict(config)
        self.oracle = oracle
        self.budget = int(budget)
        self.calls = 0
        self.settled = False
        self.cache = {}
        self.cache_size = max(0, int(config.get("cache_points", 420)))

    def check_budget(self):
        if self.calls >= self.budget or time.monotonic() >= self.deadline:
            raise BudgetStop

    def value_grad(self, point):
        """Centralize clipping, accounting and exact reuse of observations."""
        self.check_budget()
        point = np.asarray(point, dtype=np.float64)
        if point.shape != self.origin.shape or not np.all(np.isfinite(point)):
            raise FloatingPointError("invalid proposed point")
        point = np.clip(point, self.lower, self.upper)
        if self.cache_size:
            key = point.tobytes()
            if key in self.cache:
                value, gradient = self.cache[key]
                return value, gradient.copy()

        self.calls += 1
        value, gradient = self.oracle.query(point)
        value = float(value)
        gradient = np.asarray(gradient, dtype=np.float64)
        if (
            not np.isfinite(value)
            or gradient.shape != point.shape
            or not np.isfinite(gradient).all()
        ):
            raise RuntimeError("oracle returned an invalid observation")
        if value < self.best:
            self.best = value
            self.best_x = point.copy()
        # No further model fit can improve a paid result once all queries
        # are spent. Record the final observation before terminating.
        self.check_budget()
        if self.cache_size:
            if len(self.cache) >= self.cache_size:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = (value, gradient.copy())
        return value, gradient

    def grad(self, point):
        return self.value_grad(point)[1]


def initial_scale(problem, count=9):
    """Typical gradient magnitudes provide a robust first scaling estimate."""
    gradients = [problem.initial_grad]
    for _ in range(count - 1):
        delta = problem.rng.uniform(-1.7, 1.7, len(problem.origin))
        gradients.append(problem.grad(problem.origin + delta))
    axes = np.median(np.abs(np.stack(gradients)), axis=0)
    axes = np.maximum(axes, 1e-10 * np.max(axes) + 1e-100)
    return axes / np.median(axes)


def hessian_scale(problem, point, axes, count=9):
    """Estimate diagonal curvature from random signed gradient differences."""
    gradient = problem.grad(point)
    weights = 0.0003 * np.min(axes) / axes
    samples = []
    for _ in range(count):
        direction = weights * problem.rng.choice([-1.0, 1.0], len(weights))
        outside = (point + direction < problem.lower) | (point + direction > problem.upper)
        direction = np.where(outside, -direction, direction)
        samples.append((problem.grad(point + direction) - gradient) / direction)
    diagonal = np.median(np.abs(samples), axis=0)
    return np.maximum(diagonal, 1e-14 * np.max(diagonal) + 1e-100)


def descent(problem, point, diagonal, iterations, memory=14):
    """L-BFGS in scaled variables with a projected backtracking line search."""
    point = np.clip(point, problem.lower, problem.upper)
    value, gradient = problem.value_grad(point)
    scale = 1 / np.sqrt(diagonal)
    gradient = gradient * scale
    history = []
    factor = 1.0
    for _ in range(iterations):
        direction = gradient.copy()
        alphas = []
        for step, change, rho in reversed(history):
            alpha = rho * (step @ direction)
            alphas.append(alpha)
            direction -= alpha * change
        direction *= factor
        for (step, change, rho), alpha in zip(history, reversed(alphas)):
            direction += (alpha - rho * (change @ direction)) * step
        direction *= -scale
        direction[(point <= problem.lower) & (direction < 0)] = 0.0
        direction[(point >= problem.upper) & (direction > 0)] = 0.0
        if gradient @ (direction / scale) >= 0:
            history.clear()
            direction = -gradient * scale * factor
        size = min(1.0, 4.0 / (np.max(abs(direction)) + 1e-100))
        for _ in range(16):
            trial = np.clip(point + size * direction, problem.lower, problem.upper)
            step = (trial - point) / scale
            if np.max(abs(step)) < 1e-14:
                return point
            new_value, new_grad = problem.value_grad(trial)
            new_grad = new_grad * scale
            slope = gradient @ step
            if new_value <= value + min(0.0, 1e-4 * slope):
                break
            size *= max(0.15, min(0.5, -0.5 * slope / max(1e-100, new_value - value - slope)))
        else:
            return point
        change = new_grad - gradient
        sy = step @ change
        if sy > 1e-12 * np.linalg.norm(step) * np.linalg.norm(change) and sy > 1e-100:
            if len(history) >= memory:
                history.pop(0)
            history.append((step, change, 1.0 / sy))
            factor = sy / max(1e-100, change @ change)
        point, value, gradient = trial, new_value, new_grad
        if np.max(abs(size * direction)) < 2e-12:
            return point
    return point

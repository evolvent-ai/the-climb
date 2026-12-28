"""Fit the public asymmetric coordinate transform to a local gradient trace."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def transform(t, alpha):
    pos = np.maximum(1e-60, t)
    sq = alpha * np.sqrt(pos)
    log = np.log(pos)
    fac = np.exp(sq * log)
    return (t * fac, fac * (1.0 + sq * (1.0 + 0.5 * log)))


def fit_strength(force, steps, span, n, rhs):
    """Fit a scalar warp and compare the two public grids of possible exponents."""
    force = np.array(force)
    scale = np.max(abs(force)) + 1e-80
    force /= scale

    def loss(coeff, off=0.0):
        val, der = transform(steps - off, coeff)
        table = np.polynomial.polynomial.polyvander(val / span, 5) * der[:, None]
        err = table @ np.linalg.lstsq(table, force, rcond=1e-12)[0] - force
        return err @ err

    result = minimize_scalar(
        loss, method="bounded", bounds=(0.0, 0.50001), options=dict(xatol=3e-13)
    )
    pool = [round(result.x * (n - 1) / beta) * beta / (n - 1) for beta in (0.2, 0.5)]
    pool = [value for value in pool if 0.0 < value <= 0.500001]
    coeff = min(pool, key=loss) if pool else result.x
    return (coeff, rhs, np.sqrt(loss(coeff)))


def calibration_grid():
    return np.array(
        [
            -1.0,
            -0.85,
            -0.66,
            -0.48,
            -0.33,
            -0.17,
            -0.075,
            -0.031,
            0.035,
            0.07,
            0.13,
            0.23,
            0.36,
            0.54,
            0.71,
            0.87,
            1.0,
        ]
    )


def calibrate_rows(problem, groups, rows, rhs):
    center = problem.origin.copy()
    direct = np.zeros_like(center)
    span = problem.config.get("calibration_span", 0.0012)
    for idx, row, cut in zip(groups, rows, rhs):
        base = row * cut
        if max(abs(base)) > 4.45:
            for _ in range(30):
                base = np.clip(base, -4.4, 4.4)
                base += row * (cut - row @ base)
        center[idx] = base
        direct[idx] = row
    grid = span * calibration_grid()
    grad = np.stack([problem.grad(center + width * direct) for width in grid])
    return [
        fit_strength(grad[:, idx] @ row, grid, span, len(center), cut)
        for idx, row, cut in zip(groups, rows, rhs)
    ]


class ImpulseField:
    def __init__(self, problem, groups, rows, rhs, sources, parameters, span=3.6):
        self.problem = problem
        self.groups = groups
        self.rows = [list(part) for part in rows]
        self.rhs = [list(part) for part in rhs]
        self.center = problem.origin.copy()
        self.radius = 0.5 * (problem.upper - problem.lower) - 0.015
        self.stencil = np.zeros((4, len(self.center)))
        self.activity = []
        for pos, par in zip(sources, parameters):
            coeff, cut, error = par
            idx = groups[pos]
            row = rows[pos][0]
            self.rhs[pos][0] = cut
            most = span / max(abs(row))
            hi = most
            lo = -most
            bias = problem.config.get("source_bias", 0.0)
            peak = span * ((1.0 - bias) * row / max(abs(row)) + bias * np.sign(row))
            perp = peak - row * (row @ peak)
            if bias:
                hi = row @ peak
                lo = hi - np.min((span + np.sign(row) * peak) / np.maximum(abs(row), 1e-99))
                self.center[idx] = perp
            v0 = transform(lo - cut, coeff)[0]
            v1 = transform(hi - cut, coeff)[0]
            target = np.linspace(v0, v1, 4)
            left = np.full(4, lo - cut)
            right = np.full(4, hi - cut)
            for _ in range(53):
                mid = 0.5 * (left + right)
                high = transform(mid, coeff)[0] > target
                left = np.where(high, left, mid)
                right = np.where(high, mid, right)
            depths = (left + right) * 0.5 + cut
            sign = problem.rng.choice([-1.0, 1.0])
            depths = depths[:: int(sign)]
            self.stencil[:, idx] = depths[:, None] * row
            self.radius[idx] -= np.max(abs(self.center[idx] + self.stencil[:, idx]), axis=0)
            self.activity.append((v1 - v0) * np.linalg.norm(problem.axis[idx] * row))

    def query(self, x):
        p = self.problem
        v = self.stencil
        return p.grad(x + v[3]) - p.grad(x + v[0]) - 3 * (p.grad(x + v[2]) - p.grad(x + v[1]))

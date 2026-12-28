"""Two-fidelity Gaussian processes and three-objective expected hypervolume gain.

The module name is retained for compatibility with the task's L3 installer.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import ndtr

from .task_domain import distance, nondominated


def _matern(left, right):
    """Matérn 5/2 with unit length in lattice RMS coordinates."""
    radius = np.sqrt(5 * distance(left, right) / left.shape[1])
    return (1 + radius + radius**2 / 3) * np.exp(-radius)


def _basis(left, right, left_post, right_post):
    """Share categorical, stage and joint effects, then add a post-route discrepancy."""
    same = (left.categories[:, None] == right.categories).all(axis=2).astype(float)
    joint = _matern(left.values, right.values)
    stages = [_matern(x, y) for x, y in zip(left.groups, right.groups)]
    post = left_post[:, None] * right_post
    return np.stack([same, *stages, joint, post * same, post * joint])


def _diagonal(geometry, post):
    diagonal = np.ones((len(geometry.groups) + 4, len(post)))
    diagonal[-2:] = post
    return diagonal


# Work in log percentage points and use the same numerical noise floor on all axes.
JITTER = 1e-4


def _fit(basis, residual):
    """Learn a variance per component from this objective's log marginal likelihood."""
    size = len(residual)
    identity = np.eye(size)
    # Start all components on equal footing, with total variance estimated
    # from the run. A one-percent scale keeps a constant early sample usable.
    prior = max(float(np.mean(residual**2)), 1.0) / len(basis)

    def solve(shifts):
        weights = prior * np.exp(2 * shifts)
        matrix = np.einsum("i,ijk->jk", weights, basis) + JITTER * identity
        chol = cho_factor(matrix, lower=True, check_finite=False)
        alpha = cho_solve(chol, residual, check_finite=False)
        return weights, chol, alpha

    def objective(shifts):
        weights, chol, alpha = solve(shifts)
        # Unit Gaussian regularization on the log amplitude of each component.
        loss = np.log(chol[0].diagonal()).sum() + 0.5 * (residual @ alpha + shifts @ shifts)
        diff = cho_solve(chol, identity, check_finite=False) - np.outer(alpha, alpha)
        grad = weights * np.einsum("ij,kij->k", diff, basis) + shifts
        return loss, grad

    shifts = np.zeros(len(basis))
    if size >= len(basis):
        fit = minimize(objective, shifts, jac=True, bounds=[(-3, 3)] * len(basis),
                       method="L-BFGS-B", options={"maxiter": 32, "ftol": 1e-7})
        if np.isfinite(fit.x).all():
            shifts = fit.x
    weights, chol, alpha = solve(shifts)
    return weights, chol[0], alpha


class Surrogate:
    """Fit shared log-costs plus a learned discrepancy for extracted measurements."""

    def __init__(self, space, observations):
        self.geometry = space.geometry([point for point, _, _ in observations])
        self.post = np.array([kind == "post_route" for _, kind, _ in observations], dtype=float)
        self.fits = []
        if observations:
            targets = 100 * np.log(np.array([values for _, _, values in observations]) / 100)
            basis = _basis(self.geometry, self.geometry, self.post, self.post)
            self.fits = [_fit(basis, y) for y in targets.T]

    def predict(self, geometry, post=True, with_screen=False):
        """Optionally return the post-route uncertainty resolvable by global routing."""
        indicators = np.full(len(geometry.values), post, dtype=float)
        diag = _diagonal(geometry, indicators)
        means = np.zeros((len(indicators), 3))
        deviations = np.ones_like(means)
        resolvable = np.zeros_like(means)
        if not self.fits and with_screen:
            resolvable[:] = np.sqrt(diag[:-2].sum(0) / diag.sum(0))[:, None]
        if self.fits:
            cross = _basis(self.geometry, geometry, self.post, indicators)
            for index, (variance, chol, alpha) in enumerate(self.fits):
                kernel = np.einsum("i,ijk->jk", variance, cross)
                means[:, index] = alpha @ kernel
                solved = solve_triangular(chol, kernel, lower=True, check_finite=False)
                high_var = variance @ diag - (solved**2).sum(0)
                deviations[:, index] = np.sqrt(np.maximum(high_var, JITTER))
                if with_screen:
                    # The last two components vanish at global-route fidelity.
                    low_kernel = np.einsum("i,ijk->jk", variance[:-2], cross[:-2])
                    low_solved = solve_triangular(chol, low_kernel, lower=True, check_finite=False)
                    shared = variance[:-2] @ diag[:-2]
                    low_var = np.maximum(JITTER, shared - (low_solved**2).sum(0))
                    cross_cov = shared - (solved * low_solved).sum(0)
                    resolvable[:, index] = np.minimum(deviations[:, index],
                                                      np.abs(cross_cov) / np.sqrt(low_var + JITTER))
        # Map log predictions to normalized medians and use the delta method
        # to approximate uncertainty on the original percentage scale.
        normalized = 100 * np.exp(np.clip(means / 100, -3.0, 3.0))
        if with_screen:
            return normalized, normalized * deviations / 100, normalized * resolvable / 100
        return normalized, normalized * deviations / 100


class Improvement:
    """Integrate independent Gaussian CDFs over undominated boxes below the reference.

    Sweep sorted delay cuts. For each slab the power/area staircase describes
    the gain available to a proposal, including when the current front is empty.
    """

    def __init__(self, front, reference=(150.0, 150.0, 150.0)):
        reference = np.asarray(reference)
        points = np.asarray(front, dtype=float).reshape(-1, 3)
        points = np.unique(points[(points < reference).all(1)], axis=0)
        points = points[nondominated(points)]
        self.cuts = [np.unique(np.r_[-np.inf, points[:, col], reference[col]]) for col in range(3)]
        self.boxes = []
        staircase = {}
        for xindex, edge in enumerate(self.cuts[0][:-1]):
            for _, power, area in points[points[:, 0] == edge]:
                yindex = np.searchsorted(self.cuts[1], power)
                zindex = np.searchsorted(self.cuts[2], area)
                staircase[yindex] = min(staircase.get(yindex, zindex), zindex)
            last_y, ceiling = 0, len(self.cuts[2]) - 1
            for next_y in sorted(staircase):
                if staircase[next_y] < ceiling:
                    self.boxes.append((xindex, last_y, next_y, ceiling))
                    last_y, ceiling = next_y, staircase[next_y]
            self.boxes.append((xindex, last_y, len(self.cuts[1]) - 1, ceiling))

    def __call__(self, means, deviations):
        primitive = []
        for cuts, mean, deviation in zip(self.cuts, means.T, np.maximum(1e-7, deviations.T)):
            diff = cuts[1:, None] - mean
            standard = diff / deviation
            values = diff * ndtr(standard) + 0.3989422804014327 * deviation * np.exp(-0.5 * standard ** 2)
            primitive.append(np.vstack((np.zeros_like(mean), np.maximum(0.0, values))))
        delay, power, area = primitive
        slabs = np.diff(delay, axis=0)
        gain = np.zeros(len(means))
        for xindex, start, stop, ceiling in self.boxes:
            gain += slabs[xindex] * (power[stop] - power[start]) * area[ceiling]
        return np.maximum(gain, 0.0)

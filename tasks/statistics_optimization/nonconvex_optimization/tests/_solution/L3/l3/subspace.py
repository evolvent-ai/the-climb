"""Minimize over the free directions left by fitted linear constraints."""

from __future__ import annotations

import numpy as np


class AffineSearch:
    def __init__(self, problem, groups, rows, rhs, center, axes):
        self.origin = center.copy()
        self.blocks = []
        self.metric = np.zeros_like(center)
        total = 0
        empirical = isinstance(axes, list)
        for block, (idx, normal, values) in enumerate(zip(groups, rows, rhs)):
            mat = np.array(normal).reshape(-1, len(idx))
            if len(mat):
                self.origin[idx] += np.linalg.lstsq(
                    mat, np.array(values) - mat @ self.origin[idx], rcond=0.01
                )[0]
            frame = np.linalg.qr(mat.T, mode="complete")[0][:, len(mat) :]
            if frame.shape[1] == 0:
                continue
            if empirical:
                metric = frame.T @ axes[block] @ frame
                values, vectors = np.linalg.eigh(metric)
                basis = (
                    frame @ vectors / np.sqrt(np.maximum(values, max(1e-16, 1e-11 * values[-1])))
                )
            else:
                ortho, triangular = np.linalg.qr(axes[idx, None] * frame, mode="reduced")
                basis = ortho / axes[idx, None]
            self.blocks.append((idx, slice(total, total + basis.shape[1]), basis.copy(), frame))
            total += basis.shape[1]
            local = self.origin[idx].copy()
            for _ in range(60):
                excess = local - np.clip(local, -2.98, 2.98)
                if np.max(abs(excess)) < 0.0002:
                    break
                local -= frame @ (frame.T @ excess)
            self.origin[idx] = local
        self.size = total
        self.problem = problem
        if empirical:
            self.axes = np.ones_like(center)
            for idx, mat in zip(groups, axes):
                self.axes[idx] = np.sqrt(np.diag(mat))
        else:
            self.axes = axes

    def raw(self, vec):
        out = self.origin.copy()
        for idx, cols, basis, _ in self.blocks:
            out[idx] += basis @ vec[cols]
        return out

    def pull(self, grad):
        out = np.zeros(self.size)
        for idx, cols, basis, _ in self.blocks:
            out[cols] = grad[idx] @ basis
        return out

    def minimize(self, max_steps):
        from scipy.optimize import minimize

        if not self.size:
            return self.origin
        problem = self.problem
        offset = problem.value_grad(self.origin)[0]
        grad = problem.grad(self.origin)
        typical = max(1e-20, np.sqrt(np.mean((grad / self.axes) ** 2)))
        penalty = typical * 0.3 * self.axes**1.5

        def reduced(vec):
            raw = self.raw(vec)
            point = np.clip(raw, problem.lower, problem.upper)
            value, grad = problem.value_grad(point)
            extra = raw - np.clip(raw, -3.15, 3.15)
            return (
                (value - offset + 0.5 * (penalty * extra @ extra)) / typical,
                self.pull(grad * (point == raw) + penalty * extra) / typical,
            )

        result = minimize(
            reduced,
            np.zeros(self.size),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=max_steps, ftol=1e-16, gtol=1e-13, maxcor=18, maxls=25),
        )
        return np.clip(self.raw(result.x), problem.lower, problem.upper)

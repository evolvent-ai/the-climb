"""Transform points and gradients and minimize on a partially recovered warp chart."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


class Chart:
    def __init__(self, problem, groups, rows, rhs, alphas, errors):
        self.problem = problem
        self.groups = groups
        self.rhs = np.zeros_like(problem.origin)
        self.alpha = self.rhs.copy()
        self.error = np.full_like(self.rhs, 10000000000.0)
        mats = []
        for idx, mat, val, coeff, quality in zip(groups, rows, rhs, alphas, errors):
            mat = np.array(mat).reshape(-1, len(idx))
            val = np.array(val)
            quality = np.array(quality)
            coeff = np.array(coeff)
            keep = np.flatnonzero((quality < 0.15) & (abs(val) < 9.0))
            keep = keep[np.argsort(quality[keep], kind="stable")[: len(idx)]]
            mat = mat[keep]
            val = val[keep]
            if len(mat):
                frame, tri = np.linalg.qr(mat.T, mode="complete")
                sign = np.sign(np.diag(tri))
                sign[sign == 0] = 1.0
                frame[:, : len(sign)] *= sign
                raw = frame.T
                anchor = np.linalg.lstsq(mat, val, rcond=0.06)[0]
                places = idx[: len(mat)]
                self.rhs[places] = raw[: len(mat)] @ anchor
                self.alpha[places] = np.clip(coeff[keep], 0.0, 0.51)
                self.error[places] = quality[keep]
            else:
                raw = np.eye(len(idx))
            mats.append(raw)
        self.matrices = mats
        self.tables = []
        for size in sorted(set(map(len, groups))):
            selected = [pos for pos, idx in enumerate(groups) if len(idx) == size]
            self.tables.append(
                (
                    np.stack([groups[pos] for pos in selected]),
                    np.stack([mats[pos] for pos in selected]),
                )
            )

    def rotate(self, x, back=False):
        out = np.zeros_like(x)
        for idx, mat in self.tables:
            out[idx] = np.einsum("bji,bj->bi" if back else "bij,bj->bi", mat, x[idx])
        return out

    def forward(self, x):
        arg = self.rotate(x) - self.rhs
        pos = np.maximum(arg, 1e-60)
        root = self.alpha * np.sqrt(pos)
        log = np.log(pos)
        exp = np.exp(np.minimum(60.0, root * log))
        return (self.rotate(arg * exp + self.rhs, True), exp * (1.0 + root * (1.0 + 0.5 * log)))

    def inverse(self, y):
        val = self.rotate(y) - self.rhs
        log = np.log(np.maximum(val, 1e-60))
        coord = log / (1.0 + self.alpha * np.exp(0.5 * np.minimum(log, 3.0)))
        for _ in range(5):
            sq = self.alpha * np.exp(np.minimum(20.0, 0.5 * coord))
            coord -= (coord * (1.0 + sq) - log) / np.maximum(0.2, 1.0 + sq * (1.0 + 0.5 * coord))
            coord = np.clip(coord, -162.0, 50.0)
        sq = self.alpha * np.exp(0.5 * coord)
        inv = np.exp(np.minimum(40.0, -sq * coord)) / (1.0 + sq * (1.0 + 0.5 * coord))
        arg = np.where(val > 0.0, np.exp(coord), val)
        return (self.rotate(arg + self.rhs, True), np.where(val > 0.0, inv, 1.0))

    def adjoint(self, grad, inv):
        return self.rotate(self.rotate(grad) * inv, True)


class Reduced:
    def __init__(self, chart, base, axes, fixed):
        self.chart = chart
        self.problem = chart.problem
        self.blocks = []
        self.size = 0
        self.base = base.copy()
        self.axes = axes
        for idx, mat in zip(chart.groups, chart.matrices):
            lock = fixed[idx]
            local = mat @ self.base[idx]
            local[lock] = chart.rhs[idx][lock]
            self.base[idx] = local @ mat
            null = mat[~lock].T
            if not null.shape[1]:
                continue
            start = self.size
            self.size += null.shape[1]
            cols = slice(start, self.size)
            q, r = np.linalg.qr(axes[idx, None] * null, mode="reduced")
            basis = q / axes[idx, None]
            self.blocks.append((idx, cols, basis))
        self.penalty = np.ones_like(base)

    def raw(self, var):
        y = self.base.copy()
        for idx, cols, basis in self.blocks:
            y[idx] += basis @ var[cols]
        return y

    def pull(self, grad):
        out = np.zeros(self.size)
        for idx, cols, basis in self.blocks:
            out[cols] = grad[idx] @ basis
        return out

    def fg(self, var):
        y = self.raw(var)
        point, jinv = self.chart.inverse(y)
        p = self.problem
        bound = np.clip(point, p.lower, p.upper)
        value, g = p.value_grad(bound)
        extra = point - np.clip(point, -3.055, 3.055)
        value += 0.5 * (self.penalty * extra) @ extra
        return (
            value,
            self.pull(self.chart.adjoint(g * (point == bound) + self.penalty * extra, jinv)),
        )

    def adjust(self, count, full=False):
        if not self.size or count < 2:
            return
        rng = self.problem.rng
        f, g = self.fg(np.zeros(self.size))
        samples = []
        for _ in range(count):
            direction = rng.choice([-1.0, 1.0], self.size)
            peak = np.max(abs(self.raw(direction) - self.base))
            epsilon = 0.00019 / max(1e-30, peak)
            s = (self.fg(epsilon * direction)[1] - g) / epsilon
            samples.append(s)
        array = np.stack(samples)
        blocks = []
        normalizer = max(1e-60, np.median(np.sqrt(np.mean(array**2, axis=0))))
        for idx, cols, basis in self.blocks:
            data = array[:, cols] / normalizer
            scale = np.sqrt(np.mean(data**2, axis=0))
            scale = np.maximum(scale, 1e-06 * np.max(scale) + 1e-25)
            if min(len(scale) + 4, 40) <= count and len(scale) > 1:
                cov = data.T @ data / len(data)
                diag = np.arange(len(scale))
                ridge = 0.016 if len(scale) < count * 0.67 else 0.07
                cov[diag, diag] += ridge * scale**2 + 1e-11 * np.max(scale) ** 2
                vals, vec = np.linalg.eigh(cov)
                new = basis @ vec / np.maximum(vals, 1e-10 * vals[-1] + 1e-35) ** 0.25
            else:
                new = basis / np.sqrt(scale)
            blocks.append((idx, cols, new))
        self.blocks = blocks

    def minimize(self, steps, count=0):
        if not self.size:
            return self.base
        center, jinv = self.chart.inverse(self.base)
        p = self.problem
        value, g = p.value_grad(np.clip(center, p.lower, p.upper))
        gy = self.chart.adjoint(g, jinv)
        typical = max(1e-25, np.linalg.norm(gy / self.axes) / np.sqrt(len(gy)))
        self.penalty = 0.16 * typical * self.axes
        self.adjust(count)
        var = np.zeros(self.size)
        v, g = self.fg(var)
        normal = max(1e-35, np.linalg.norm(g) / np.sqrt(len(g)))

        def fun(vec):
            value, gradient = self.fg(vec)
            return (value / normal, gradient / normal)

        result = minimize(
            fun,
            var,
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=steps, maxcor=22, ftol=1.5e-15, gtol=2e-13, maxls=22),
        )
        return self.raw(result.x)


def estimate_axes(chart, guess, count=24):
    p = chart.problem
    rng = p.rng
    bank = []
    for _ in range(count):
        sample = np.clip(guess + rng.uniform(-1.2, 1.2, len(guess)), -3.95, 3.95)
        _, der = chart.forward(sample)
        grad = chart.adjoint(p.grad(sample), 1.0 / der)
        bank.append(abs(grad) / (np.mean(abs(grad)) + 1e-70))
    scale = np.median(np.array(bank), axis=0)
    scale = np.maximum(scale, 2e-07 * np.median(scale) + 1e-70)
    return scale / np.median(scale)


def finish(problem, groups, rows, rhs, alphas, errors, callback=None, start=None):
    cfg = problem.config
    chart = Chart(problem, groups, rows, rhs, alphas, errors)
    y = chart.rotate(np.where(chart.error < 0.015, chart.rhs, 0.0), True)
    guess = np.clip(chart.inverse(y)[0], -3.0, 3.0)
    chart.alpha[chart.error > cfg.get("transform_cut", 0.00015)] = 0.0
    if start is not None:
        guess = start
        y = chart.forward(start)[0]
    axes = estimate_axes(chart, guess, cfg.get("chart_samples", 22))
    stages = cfg.get(
        "chart_stages", [(0.003, 160, 16), (4e-05, 105, 22), (0.0, 180, 20), (0.0, 300, 48)]
    )
    if start is not None:
        stages = cfg.get("release_stages", [(3.5e-05, 95, 12), (0.0, 180, 12), (0.0, 270, 50)])
    for pos, (cut, steps, probes) in enumerate(stages):
        reduced = Reduced(chart, y, axes, chart.error < cut)
        y = reduced.minimize(steps, probes)
        x = chart.inverse(y)[0]
        problem.value_grad(np.clip(x, problem.lower, problem.upper))
        if callback:
            callback(pos, x)
    return np.clip(chart.inverse(y)[0], problem.lower, problem.upper)

"""Remove low-degree trends to expose linear constraints on the Levy center."""

from __future__ import annotations

import numpy as np

from .structured import bounded_solution


def solve(problem, groups):
    """Project line traces off a quadratic basis and solve for the translation.

    Each fold perturbs one set of blocks. Holding those perturbations fixed
    while changing the other blocks gives linear constraints on the center.
    """
    cfg = problem.config
    rng = problem.rng
    origin = problem.origin
    n = len(origin)
    ng = len(groups)
    labels = np.zeros(n, int)
    points = []
    values = []
    best = origin.copy()
    for k, idx in enumerate(groups):
        labels[idx] = k
        points.append([])
        values.append([])
    parts = cfg.get("levy_parts", 4)
    nt = cfg.get("levy_strobes", 10)
    grid = np.cos((0.5 + np.arange(nt)) * np.pi / nt)
    poly = np.polynomial.polynomial.polyvander(grid, 2)
    proj = np.linalg.qr(poly, mode="complete")[0][:, 3:].T
    axes = problem.axis
    fold = rng.permutation(ng) % parts
    for epoch in range(cfg.get("levy_epochs", 6)):
        if epoch:
            fold = rng.permutation(ng) % parts
        for col in range(parts):
            active = fold[labels] == col
            changed = np.flatnonzero(fold != col)
            src = np.zeros(n)
            src[active] = rng.choice([-1.0, 1.0], active.sum()) * rng.uniform(
                2.35, 4.85, active.sum()
            )
            base = rng.uniform(-0.05, 0.05, n) * active
            first = np.stack([problem.grad(base + t * src) for t in grid])
            fixed = proj @ first
            for rep in range(
                cfg.get("levy_views", 2) if epoch == 0 else cfg.get("levy_late_views", 1)
            ):
                shift = np.zeros(n)
                shift[~active] = rng.uniform(-3.8, 3.8, n - active.sum())
                wave = np.stack([problem.grad(base + shift + t * src) for t in grid])
                second = proj @ wave
                diff = second - fixed
                for k in changed:
                    idx = groups[k]
                    raw = diff[:, idx]
                    mat = raw / axes[idx]
                    rhs = -fixed[:, idx] @ shift[idx]
                    scale = max(
                        1e-90,
                        np.linalg.norm(np.r_[first[:, idx] / axes[idx], wave[:, idx] / axes[idx]])
                        / np.sqrt(nt),
                    )
                    u, s, v = np.linalg.svd(mat, full_matrices=False)
                    keep = s > max(scale * cfg.get("levy_floor", 2e-09), s[0] * 1e-08)
                    w = (u[:, keep] / s[keep]).T
                    points[k].extend(v[keep] * axes[idx])
                    values[k].extend(w @ rhs)
        ranks = []
        for k, idx in enumerate(groups):
            if not points[k]:
                ranks.append(0)
                continue
            mat = np.array(points[k]) / axes[idx]
            u, s, v = np.linalg.svd(mat, full_matrices=True)
            rank = sum(s > s[0] * 2e-07)
            ranks.append(rank)
            H = v[:rank] * axes[idx]
            b = np.array(values[k]) @ u[:, :rank] / s[:rank]
            best[idx] = bounded_solution(H, b)
        problem.value_grad(np.clip(best, problem.lower, problem.upper))
        if n - sum(ranks) < max(3, n * cfg.get("levy_finish_frac", 0.12)) or epoch >= 3:
            from .levy_trend import solve as harmonic

            center, done = harmonic(problem, groups, points, values, best, max(2, epoch))
            if done:
                return center
            if epoch >= 2:
                from .span_center import solve as span

                center, done = span(problem, groups, points, values, best, max(2, epoch))
                if done:
                    return center
        if sum(ranks) >= n - cfg.get("levy_missing", max(1, n // 1000)) and epoch >= 1:
            break
    return np.clip(best, problem.lower, problem.upper)

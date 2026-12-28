"""Test fit residuals and retry polynomial recovery with additional moments."""

from __future__ import annotations

import numpy as np


def check(problem, family, point):
    p = problem
    axes = p.axis
    g = p.grad(point)
    normal = max(1e-85, np.linalg.norm(p.initial_grad / axes))
    relative = np.linalg.norm(g / axes) / normal
    if relative > 1.5e-11:
        return False
    if family != "quartic":
        return True
    d = p.rng.uniform(-0.43, 0.43, len(g)) / np.maximum(0.08, axes)
    d = np.clip(d, -0.74, 0.74) * np.minimum(
        1.0, np.minimum(p.upper - point, point - p.lower) / 1.5
    )
    w = []
    for mult in (-2.0, -1.0, 1.0, 2.0):
        w.append(p.grad(point + mult * d))
    diff = w[0] + w[3] - 2 * g - 4.0 * (w[1] + w[2] - 2 * g)
    signal = np.linalg.norm(np.stack(w) / axes)
    return np.linalg.norm(diff / axes) < max(1e-85, signal) * 1.8e-09


def rescue(p, family, groups):
    from .demix import graph_edges, recover_basis, solve_quartic, solve_rosen
    from .search import descent, hessian_scale

    point = p.best_x.copy()
    if check(p, family, point):
        return point
    p.settled = False
    descent(p, point, hessian_scale(p, point, p.axis), 42)
    if check(p, family, p.best_x):
        p.settled = True
        return p.best_x
    old = p.config
    p.config = dict(old, moments=3)
    try:
        if family == "quartic" and len(point) < 1200:
            from .moments import compressed

            p.config["short_forward"] = True
            transform = compressed(p, groups, family)
        else:
            transform = recover_basis(p, groups, family)
        succ, cross = graph_edges(p, transform, family)
        (solve_rosen if family == "rosen" else solve_quartic)(p, transform, succ, cross)
    finally:
        p.config = old
    return p.best_x

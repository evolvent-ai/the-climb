"""Apply quasi-Newton corrections in fitted Rosenbrock or quartic coordinates."""

from __future__ import annotations

import numpy as np


def polish(p, trans, magnitudes, src, dst, family, point, gain):
    factor = np.asarray(magnitudes)
    n = len(factor)
    if (
        np.any(abs(factor) < 1e-40)
        or not np.isfinite(factor).all()
        or (not np.isfinite(gain))
        or (gain < 1e-40)
    ):
        return point
    if family == "rosen":
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import factorized

        idx = np.arange(len(src))
        jac = coo_matrix(
            (
                np.r_[np.full(len(src), 2.0), np.full(len(src), -1.0)],
                (np.r_[idx, idx], np.r_[src, dst]),
            ),
            shape=(len(src), n),
        ).tocsc()
        diag = np.zeros(n)
        diag[src] = 2.0
        diag += 1e-05
        from scipy.sparse import diags

        system = factorized((200 * (jac.T @ jac) + diags(diag)).tocsc())

        def base(g):
            return system(g)
    else:

        def base(g):
            d = g.copy() * 0.5
            d[src] = (2.6 * g[src] + 4.0 * g[dst]) / 5.32
            d[dst] = (4.0 * g[src] + 8.2 * g[dst]) / 5.32
            return d

    lower, upper = (p.lower, p.upper)
    point = np.clip(point, lower, upper)
    f, g = p.value_grad(point)
    g = trans.gradient(g) / (factor * gain)
    history = []
    weight = 1.0
    for rep in range(p.config.get("chart_steps", 110)):
        if np.linalg.norm(g) < 2e-10 * np.sqrt(n):
            p.settled = True
            break
        d = g.copy()
        alpha = []
        for step, change, inv in reversed(history):
            a = inv * (step @ d)
            alpha.append(a)
            d -= a * change
        d = weight * base(d)
        for (step, change, inv), a in zip(history, reversed(alpha)):
            d += step * (a - inv * (change @ d))
        if not np.isfinite(d).all():
            break
        if g @ d <= 0:
            history = []
            weight = 1.0
            d = base(g)
        dx = -trans.inverse(d / factor)
        scale = min(1.0, 4.0 / (1e-85 + np.max(abs(dx))))
        accepted = False
        for _ in range(13):
            trial = np.clip(point + scale * dx, lower, upper)
            step = trans.forward(trial - point) * factor
            slope = g @ step
            if np.max(abs(step)) < 1e-13:
                break
            fn, gn = p.value_grad(trial)
            gn = trans.gradient(gn) / (gain * factor)
            if fn <= f + min(0.0, 0.0001 * gain * slope) or (
                fn <= f + abs(np.spacing(f)) * 2 and np.linalg.norm(gn) < 0.65 * np.linalg.norm(g)
            ):
                accepted = True
                break
            scale *= max(0.12, min(0.5, -0.5 * gain * slope / max(1e-90, fn - f - gain * slope)))
        if not accepted:
            break
        change = gn - g
        curv = step @ change
        if curv > max(1e-85, 1e-12 * np.linalg.norm(step) * np.linalg.norm(change)):
            if len(history) >= 10:
                history.pop(0)
            history.append((step, change, 1.0 / curv))
            weight = np.clip(curv / max(1e-85, change @ base(change)), 0.01, 8.0)
        point, f, g = (trial, fn, gn)
    return point

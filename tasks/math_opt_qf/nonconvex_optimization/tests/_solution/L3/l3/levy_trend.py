"""Estimate the remaining Levy center coordinates through symmetry and line trends."""

from __future__ import annotations

import numpy as np


def trend(y, grid):
    nt, d = y.shape
    norm = np.maximum(np.std(y, axis=0), 1e-09 * np.max(abs(y)) + 1e-85)
    raw = y / norm
    best = np.inf
    model = None
    for degree in range(min((nt - 7) // 2, 10) + 1):
        t = grid[degree : nt - degree]
        z = raw[degree : nt - degree]
        t2 = t @ t
        dd = (
            np.stack(
                [
                    raw[degree - k : nt - degree - k] + raw[degree + k : nt - degree + k] - 2 * z
                    for k in range(1, degree + 1)
                ],
                axis=-1,
            )
            if degree
            else np.zeros((len(t), d, 0))
        )
        a = dd - dd.mean(axis=0) - t[:, None, None] / t2 * np.einsum("i,ijk->jk", t, dd)
        b = z - z.mean(axis=0) - t[:, None] / t2 * (t @ z)
        w = (
            np.linalg.lstsq(a.reshape(len(t) * d, degree), -b.ravel(), rcond=7e-10)[0]
            if degree
            else np.array([])
        )
        out = z + dd @ w
        offset = np.mean(out, axis=0)
        slope = t @ out / t2
        err = np.sqrt(np.mean((out - offset - t[:, None] * slope) ** 2))
        risk = (
            (err + (1.0 + np.linalg.norm(w)) * 8e-13)
            * (1.0 + degree * 0.08)
            * (len(grid) / max(2.0, len(t) - 2.0 - degree / d)) ** 1.5
        )
        if risk < best:
            best = risk
            model = (offset * norm, slope * norm, risk)
        if risk < 2e-11:
            break
    return model


def frame(p, g, mat, rhs, prior):
    d = len(g)
    ax = p.axis[g]
    center = prior.copy()
    if not mat:
        return (center, np.eye(d), d)
    m = np.asarray(mat) / ax
    u, s, v = np.linalg.svd(m, full_matrices=len(m) < d)
    rank = sum(s > s[0] * p.config.get("trend_cut", 4e-08))
    rows = v[:rank] * ax
    rr = np.asarray(rhs) @ u[:, :rank] / s[:rank]
    sv = np.linalg.norm(rows, axis=1)
    rows /= sv[:, None]
    rr /= sv
    q, _triangular = np.linalg.qr(rows.T, mode="complete")
    free = q[:, rank:].T
    center += np.linalg.lstsq(rows, rr - rows @ center, rcond=2e-11)[0]
    for j in range(30):
        delta = np.clip(center, -3.02, 3.02) - center
        if max(abs(delta)) < 0.001:
            break
        center += delta @ free.T @ free
    return (np.clip(center, -4.25, 4.25), free, d - rank)


def check(p, x):
    w = p.rng.uniform(-1.0, 1.0, len(x)) * np.minimum(0.88, 4.985 - abs(x))
    gp = p.grad(x + w)
    gm = p.grad(x - w)
    ax = p.axis
    return np.linalg.norm((gp + gm) / ax) / max(1e-85, np.linalg.norm((gp - gm) / ax))


def solve(p, groups, arrays, targets, best, epoch):
    from .search import descent, hessian_scale

    cfg = p.config
    data = []
    base = p.origin.copy()
    rng = p.rng
    n = len(base)
    for g, mat, y in zip(groups, arrays, targets):
        c, f, d = frame(p, g, mat, y, best[g])
        base[g] = c
        directions = np.linalg.qr(rng.normal(size=(d, d)))[0] @ f if d else f
        directions = (
            directions
            / np.maximum(1e-80, np.max(abs(directions) / (4.94 - abs(c)), axis=1, keepdims=True))
            if d
            else f
        )
        data.append((f, d, directions))
    p.value_grad(base)
    free = np.array([ent[1] for ent in data])
    maxdim = int(max(free, default=0))
    ratio = free.sum() / n
    threshold = cfg.get("trend_ratio", 0.105)
    if maxdim and ratio > threshold and (epoch < 3):
        return (base, False)
    ns = cfg.get("trend_size", 19)
    grid = np.linspace(-1.0, 1.0, ns)
    slopes = [[] for g in groups]
    offsets = [[] for g in groups]
    risks = [[] for g in groups]
    point = base.copy()
    maxr = min(maxdim, cfg.get("trend_rays", 5 if epoch >= 2 else 3))
    room = np.clip(cfg.get("trend_span", 0.995), 0.02, 1.0)
    for h in range(maxr):
        v = p.origin.copy()
        for g, (f, d, dirs) in zip(groups, data):
            if d:
                v[g] = dirs[h % d] * room
        obs = np.stack([p.grad(base + t * v) for t in grid])
        for j, (g, (f, d, dirs)) in enumerate(zip(groups, data)):
            if not d or h >= d:
                continue
            off, slope, er = trend(obs[:, g] @ f.T, grid)
            slopes[j].append(slope)
            offsets[j].append(off)
            risks[j].append(er)
            if h + 1 == d:
                ss = np.stack(slopes[j])
                u0 = np.mean(offsets[j], axis=0)
                v0 = dirs[:d] * room
                coef = np.linalg.lstsq(ss.T, -u0, rcond=2e-08)[0]
                step = coef @ v0
                trial = base[g] + step
                if np.all(abs(trial) < 3.46) and max(risks[j]) < cfg.get("trend_err", 0.03):
                    point[g] = trial
        p.value_grad(point)
        if h >= 1 and h + 1 < maxr and (sum((free > h + 1) & (free <= maxr)) == 0):
            break
    dist = check(p, point)
    if dist < 0.14 or ratio < 0.09:
        diag = hessian_scale(p, point, p.axis, 5)
        point = descent(p, point, diag, cfg.get("trend_polish", 17))
        dist = check(p, point)
    return (point, dist < cfg.get("sym_stop", 8e-06))

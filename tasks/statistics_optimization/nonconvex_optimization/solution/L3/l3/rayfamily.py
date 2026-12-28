"""Distinguish polynomial and oscillatory warped responses along fitted rays."""

from __future__ import annotations

import numpy as np

from .impulses import transform


def readings(p, field, pars):
    t = np.cos(np.pi * (np.arange(9) + 0.25) / 8.5)
    shape = np.polynomial.polynomial.polyvander(t, 4)
    x = np.repeat(field.center[None, :], len(t), axis=0)
    v = np.zeros_like(x)
    for k, ((a, b, err), idx, rows) in enumerate(zip(pars, field.groups, field.rows)):
        row = rows[0]
        steps = field.stencil[:, idx] @ row - b
        lo = steps.min()
        hi = steps.max()
        v0 = transform(lo, a)[0]
        v1 = transform(hi, a)[0]
        targets = (v1 + v0 + (v1 - v0) * t) * 0.5
        low_bound = np.full(len(t), lo)
        h = np.full(len(t), hi)
        for _ in range(50):
            mid = (low_bound + h) * 0.5
            up = transform(mid, a)[0] > targets
            h = np.where(up, mid, h)
            low_bound = np.where(up, low_bound, mid)
        u = 0.5 * (low_bound + h)
        x[:, idx] += (u + b)[:, None] * row
        v[:, idx] = row * ((v1 - v0) * 0.5 / transform(u, a)[1])[:, None]
    f = []
    dg = []
    for xi, vi in zip(x, v):
        value, g = p.value_grad(xi)
        f.append(value)
        dg.append(g @ vi)
    f = np.array(f)
    f -= np.mean(f)
    dg = np.array(dg)
    cf = np.linalg.lstsq(shape, f, rcond=None)[0]
    cd = np.linalg.lstsq(shape[:, :4], dg, rcond=None)[0]
    fm = np.maximum(1e-80, np.linalg.norm(f))
    gm = np.maximum(1e-80, np.linalg.norm(dg))
    rd = np.linalg.norm(shape[:, :4] @ cd - dg) / gm
    rf = np.linalg.norm(shape @ cf - f) / fm
    de = np.linalg.norm(shape[:, :4] @ (cf[1:] * np.arange(1, 5)) - dg) / gm
    sign = cf[-1] / fm
    return np.array([rd, rf, de, sign])

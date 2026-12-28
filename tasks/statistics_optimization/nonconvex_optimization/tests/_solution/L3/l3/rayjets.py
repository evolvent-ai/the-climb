"""Combine line measurements with small directional gradient differences."""

from __future__ import annotations

import numpy as np

from .impulses import transform
from .levy_model import sample_on_plane


def space(sys, k, count, steps, background):
    p = sys.problem
    rng = p.rng
    cfg = p.config
    g = sys.groups[k]
    r, b, a = (sys.rows[k][0], sys.rhs[k][0], sys.alphas[k][0])
    lo, hi = (p.lower[g] + 0.008, p.upper[g] - 0.008)
    leak = []
    curves = []
    levels = []
    slopes = []
    pt = background.copy()
    ids = np.setdiff1d(np.arange(len(pt)), g)
    extra = cfg.get("jet_extra", 0.2)
    gain = cfg.get("jet_gain", 0.52)
    epsilon = cfg.get("jet_eps", 0.00038)
    for h in range(count):
        mode = rng.random() >= extra
        center = (
            sample_on_plane(rng, [r], len(g), 1)[0]
            if h % 3 != 0
            else rng.uniform(-1.0, 1.0, len(g)) * rng.uniform(1.0, 4.0)
        )
        center -= r * (center @ r)
        center /= max(1.0, max(abs(center) / (4.89 - 1.6 * abs(r))))
        v = rng.normal(size=len(g))
        v -= r * (v @ r)
        v /= max(1e-80, np.linalg.norm(v) / np.sqrt(len(g)))
        eps = epsilon * rng.uniform(0.75, 1.3)
        margin = eps * abs(v)
        left = np.max(np.minimum((lo + margin - center) / r, (hi - margin - center) / r))
        right = np.min(np.maximum((lo + margin - center) / r, (hi - margin - center) / r))
        if right <= left + 0.24:
            continue
        ns = max(5, steps // 2) if mode else steps
        t = left + (right - left) * (np.arange(ns) + rng.uniform(0.015, 0.985, ns)) / ns
        z = transform(t - b, a)[0]
        mid = z.mean()
        sd = max(1e-40, z.std())
        d = np.polynomial.polynomial.polyvander((z - mid) / sd, 2)
        ortho = np.linalg.qr(d, mode="complete")[0]
        iv = np.linalg.pinv(d)
        raw = []
        diff = []
        for val in t:
            pt[g] = center + val * r
            raw.append(p.grad(pt)[ids])
            if mode:
                pt[g] += eps * v
                diff.append((p.grad(pt)[ids] - raw[-1]) / eps)
        raw = np.stack(raw)
        raw -= raw.mean(axis=0)
        s = iv @ raw
        curves.append(s[2] / sd**2)
        levels.append(s[1] / sd - 2 * s[2] * mid / sd**2)
        leak.append(ortho[:, 3:].T @ raw)
        if mode:
            y = np.stack(diff)
            y -= y.mean(axis=0)
            leak.append(ortho[:, 2:].T @ y * gain)
            slopes.append(iv[1] @ y / sd - 2 * mid * (iv[2] @ y) / sd**2)
    curves = np.stack(curves)
    leak.append((curves - curves.mean(axis=0)) * 14.0)
    levels = np.stack(levels)
    sig = (
        levels
        if not slopes
        else np.vstack(
            (
                levels - levels.mean(axis=0),
                (np.stack(slopes) - np.mean(slopes, axis=0)) * gain * 1.5,
            )
        )
    )
    return (np.vstack(leak), sig, curves, ids)

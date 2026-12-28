"""Jointly diagonalize compressed moment matrices estimated from gradient differences."""

from __future__ import annotations

import numpy as np

from .demix import Coordinates


def compressed(problem, groups, family):
    """Estimate two moments together, sketching columns of the second moment.

    Scaled block moments should commute. A small singular vector gives the
    diagonal rescaling, then eigendecompositions estimate the orthogonal rows.
    """
    rng = problem.rng
    cfg = problem.config
    n = len(problem.origin)
    sizes = list(map(len, groups))
    width = max(sizes)
    part = min(width, cfg.get("moment_sketch", 18))
    axis = problem.axis
    dirs = rng.uniform(-1.8, 1.8, (2, n))
    centers = np.stack([problem.origin, dirs[0], -dirs[0], dirs[1], -dirs[1]])
    forward = family == "rosen" or cfg.get("short_forward", False)
    fixed = np.stack([problem.grad(x) for x in centers]) if forward else None
    arrays = [np.zeros((2, len(idx), len(idx))) for idx in groups]
    order = [rng.permutation(len(idx)) for idx in groups]
    for j in range(width):
        sel = [idx[perm[j]] for idx, perm in zip(groups, order) if len(idx) > j]
        v = np.zeros(n)
        cnt = 5 if j < part else 3
        if family == "rosen":
            v[sel] = 0.9
        else:
            v[sel] = cfg.get("short_eps", 7e-06 if forward else 0.00046) / np.maximum(
                0.035, axis[sel]
            )
        obs = np.stack([problem.grad(x + v) for x in centers[:cnt]])
        if forward:
            obs -= fixed[:cnt]
        else:
            obs = (obs - np.stack([problem.grad(x - v) for x in centers[:cnt]])) * 0.5
        data = obs[1::2] + obs[2::2] - 2.0 * obs[0]
        for idx, perm, arr in zip(groups, order, arrays):
            if j < len(idx):
                arr[: len(data), :, perm[j]] = data[:, idx] / v[idx[perm[j]]]
    gains = np.zeros(n)
    mats = []
    for idx, perm, arr in zip(groups, order, arrays):
        d = len(idx)
        probes = perm[:part]
        a, b = arr / (axis[idx, None] * axis[idx][None, :])
        a = 0.5 * (a + a.T)
        a /= max(1e-80, np.max(abs(a)))
        b /= max(1e-80, np.max(abs(b)))
        aa = a[:, probes].T
        bb = b[:, probes].T
        left_index, r = np.triu_indices(len(probes), 1)
        eq = aa[left_index] * bb[r] - bb[left_index] * aa[r]
        scale = 1.0 / np.maximum(1e-65, np.linalg.norm(eq, axis=0))
        _, s, v = np.linalg.svd(eq * scale, full_matrices=False)
        inv = np.sqrt(np.maximum(1e-40, abs(v[-1] * scale)))
        inv /= np.median(inv)
        gains[idx] = axis[idx] / inv
        a *= inv[:, None] * inv
        b = b[:, probes] * inv[:, None] * inv[probes]
        base = max(1e-80, np.linalg.norm(a))
        base_b = max(1e-80, np.linalg.norm(b))
        a /= base
        b /= base_b
        ev, u = np.linalg.eigh(a)
        work = np.zeros_like(a)
        for stage in range(2):
            y = u.T @ b
            z = u[probes, :].T
            sub = min(len(probes) - 2, cfg.get("moment_near", 6))
            work.fill(0.0)
            for j in range(d):
                close = np.argsort(abs(ev - ev[j]))[:sub]
                work[j, close] = np.linalg.lstsq(z[close].T, y[j], rcond=1e-09)[0]
            approx = u @ ((work + work.T) * 0.5) @ u.T
            ev, u = np.linalg.eigh(a + (0.251 if stage == 0 else 0.563) * approx)
        mats.append(u.T)
    return Coordinates(groups, mats, gains)

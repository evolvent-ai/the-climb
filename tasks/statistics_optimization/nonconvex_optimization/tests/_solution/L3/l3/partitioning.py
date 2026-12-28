"""Identify blocks by grouping equal support patterns from sparse gradient probes."""

from __future__ import annotations

import numpy as np


def classify_bits(bits, finish=False):
    words = np.packbits(bits, axis=0).T.copy()
    sig, ids, cnt = np.unique(words, axis=0, return_inverse=True, return_counts=True)
    widths = (24, 32, 40, 48)
    if np.isin(cnt, widths).all() and np.all(sig.any(axis=1)):
        return [np.flatnonzero(ids == i) for i in range(len(cnt))]
    if not finish:
        return None
    major = np.flatnonzero(cnt >= 18)
    if not len(major):
        return None
    dist = np.unpackbits(sig[:, None, :] ^ sig[major][None, :, :], axis=2).sum(axis=2)
    near = major[dist.argmin(axis=1)]
    groups = [np.flatnonzero(near[ids] == j) for j in major]
    if max(np.min(dist, axis=1)) <= 2 and all((len(g) in widths for g in groups)):
        return groups
    return None


def fast(problem, family):
    from .structured import partition

    p = problem
    rng = p.rng
    n = len(p.origin)
    grad = p.initial_grad
    axis = p.axis
    bits = []
    options = np.argsort(axis)[int(0.48 * n) :]
    size = max(1, round(n / (2200 if family != "quartic" else 1450)))
    num = 26 if n < 1000 else 36
    stored = []
    if n >= 1200:
        for i in range(num + 16):
            loc = rng.choice(options, max(1, round(size * rng.uniform(0.64, 1.4))), replace=False)
            v = np.zeros(n)
            v[loc] = rng.choice([-1.0, 1.0], len(loc)) * rng.uniform(2.1, 4.7, len(loc))
            g = p.grad(v)
            stored.append((v, g))
            bits.append(g != grad)
            if i < 16 or i % 3:
                continue
            found = classify_bits(bits, i >= 30)
            if found is not None:
                return found
    if n < 1500 or not bits:
        size = max(1, round(np.sqrt(n / 190)))
        pool = []
    else:
        size = max(2, round(np.sqrt(n / 36) * 0.7))
        pool = stored[:3]
    baseline = 0.003 * axis * np.median(abs(grad) / axis)
    for rep in range(14):
        loc = rng.choice(options, max(2, round(size * rng.uniform(0.72, 1.5))), replace=False)
        v = np.zeros(n)
        v[loc] = rng.choice([-1.0, 1.0], len(loc)) * rng.uniform(1.35, 2.35, len(loc))
        g = p.grad(v)
        for v0, g0 in pool[-6:]:
            current = p.grad(v0 + v)
            diff = current - g0 - (g - grad)
            level = abs(current) + abs(g0) + abs(g) + abs(grad) + baseline
            bits.append(abs(diff) > level * 1.2e-12)
        pool.append((v, g))
        if len(bits) >= 16:
            answer = classify_bits(bits, len(bits) > 21)
            if answer is not None:
                return answer
    return partition(problem, family)

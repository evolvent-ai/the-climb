"""Identify small-problem blocks one pivot at a time using gradient differences."""

from __future__ import annotations

import numpy as np

from .structured import difference3, partition


def identify(problem, family):
    p = problem
    rng = p.rng
    origin = p.origin
    grad = p.initial_grad
    n = len(origin)
    remaining = np.ones(n, bool)
    widths = (24, 32, 40, 48)
    groups = []
    known = []
    start = p.calls
    floor = np.median(abs(grad) / p.axis) * p.axis * 0.008

    def verify(change, scale, pivot):
        level = abs(change) / np.maximum(1e-85, scale + floor)
        support = remaining & (level > 1.8e-11)
        if (
            not support[pivot]
            or support.sum() not in widths
            or np.any(remaining & (level > 1.5e-12) & ~support)
        ):
            return None
        return np.flatnonzero(support)

    for attempt in range(2 * n // 24 + 4):
        idx = np.flatnonzero(remaining)
        if not len(idx):
            return groups
        if len(idx) <= 48 and len(idx) in widths:
            groups.append(idx)
            return groups
        weight = p.axis[idx] ** 0.65
        pivot = rng.choice(idx, p=weight / weight.sum())
        v = np.zeros(n)
        v[pivot] = rng.choice([-1.0, 1.0]) * rng.uniform(1.75, 2.33)
        found = None
        if family != "levy":
            change, scale = difference3(p, origin, v, grad)
            found = verify(change, scale, pivot)
        else:
            solo = p.grad(v)
            order = rng.permutation(len(known))[:5]
            for h in order:
                move, old = known[h]
                both = p.grad(v + move)
                change = both - old - (solo - grad)
                found = verify(change, abs(both) + abs(old) + abs(solo) + abs(grad), pivot)
                if found is not None:
                    break
            if found is None:
                change, scale = difference3(p, origin, v, grad)
                pool = np.flatnonzero((abs(change) > scale * 2e-11) & (np.arange(n) != pivot))
                rng.shuffle(pool)
                for other in pool[:5]:
                    move = np.zeros(n)
                    move[other] = rng.choice([-1.0, 1.0]) * rng.uniform(1.3, 2.4)
                    left_change, sl = difference3(p, -move, v)
                    r, sr = difference3(p, move, v)
                    found = verify(r + left_change - 2.0 * change, sr + sl + 2.0 * scale, pivot)
                    if found is not None:
                        break
        if found is not None:
            remaining[found] = False
            groups.append(found)
            if family == "levy":
                known.append((v, solo))
        if p.calls - start > max(170, n // 3):
            break
    return partition(p, family)

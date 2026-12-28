"""Test whether two adjacent 24-coordinate groups were merged into one 48-block."""

from __future__ import annotations

import numpy as np

from .structured import difference3


def repair(p, groups):
    pending = [j for j, g in enumerate(groups) if len(g) == 48]
    fixed = {}
    floor = np.median(abs(p.initial_grad) / p.axis) * p.axis * 0.003
    if not pending:
        return groups

    def probe(subsets):
        d = np.zeros(len(p.origin))
        for block in subsets:
            col = block[np.argmax(p.axis[block])]
            d[col] = 2.27
        ch, lev = difference3(p, p.origin, d, p.initial_grad)
        return abs(ch) / (lev + floor + 1e-90)

    first = probe([groups[j] for j in pending])
    halves = []
    for j in pending:
        g = groups[j]
        level = first[g]
        ix = np.argsort(-level)
        lo, hi = (level[ix[24]], level[ix[23]])
        if lo > 3e-12 or hi < 3e-11 or hi < 200 * lo:
            continue
        halves.append((j, np.sort(g[ix[:24]]), np.sort(g[ix[24:]])))
    if halves:
        second = probe([b for _, a, b in halves])
        fixed = {
            j: (a, b)
            for j, a, b in halves
            if np.min(second[b]) > max(1e-11, 120 * np.max(second[a]))
        }
    return [sub for j, g in enumerate(groups) for sub in fixed.get(j, (g,))]

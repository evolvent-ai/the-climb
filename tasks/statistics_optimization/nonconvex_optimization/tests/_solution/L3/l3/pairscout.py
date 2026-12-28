"""Search for a pair of weakly interacting groups with a limited probe budget."""

from __future__ import annotations

import numpy as np


def locate(system, limit):
    from .disjoint import test

    problem = system.problem
    cfg = problem.config
    rng = problem.rng
    groups = system.groups
    pool = sorted(system.valid, key=lambda k: len(groups[k]) * rng.uniform(0.94, 1.07))[
        : cfg.get("scout_groups", 13)
    ]
    if len(pool) < 2:
        return None
    point = problem.origin.copy()
    directions = {}
    for k in pool:
        row = np.asarray(system.rows[k][0])
        low = -4.83 / max(abs(row))
        high = min(system.rhs[k][0] - 0.06, -low)
        point[groups[k]] = low * row
        directions[k] = (high - low) * row
    value, grad = problem.value_grad(point)
    singles = {}
    rank = []

    def read(first, second=None, level=1.0):
        trial = point.copy()
        trial[groups[first]] += directions[first] * level
        if second is not None:
            trial[groups[second]] += directions[second]
        return problem.value_grad(trial)

    for k in pool:
        singles[k] = [(value, grad)] + [read(k, level=j / 3.0) for j in (1, 2, 3)]
    order = [
        (len(groups[a]) * len(groups[b]) * rng.uniform(0.77, 1.3), a, b)
        for h, a in enumerate(pool)
        for b in pool[:h]
    ]
    order.sort()
    step = cfg.get("scout_batch", 12)
    scouted = set()
    best = None
    for pos, (_, a, b) in enumerate(order[: cfg.get("scout_pairs", 38)]):
        orient = directions[a]
        observed = []
        mag = 0.0
        for j, (v0, g0) in enumerate(singles[b]):
            v1, g1 = singles[a][-1] if not j else read(b, a, j / 3.0)
            observed.append(v1 - v0 - 0.5 * (orient @ (g1[groups[a]] + g0[groups[a]])))
            mag = max(
                mag, abs(v0) + abs(v1) + abs(orient @ g0[groups[a]]) + abs(orient @ g1[groups[a]])
            )
        z = np.array(observed)
        cross = abs(z[3] - z[0] - 3 * (z[2] - z[1]))
        signal = np.ptp(z)
        risk = cross / max(mag * 2e-10, signal, 1e-80)
        rank.append((risk, a, b, cross / max(mag, 1e-80)))
        if (
            rank[-1][3] > cfg.get("scout_floor", 2.5e-13)
            and (pos + 1) % step != 0
            and (pos + 1 < min(len(order), cfg.get("scout_pairs", 38)))
        ):
            continue
        for _, i, j, rel in sorted(rank)[: cfg.get("scout_checks", 4)]:
            if (i, j) in scouted or rel > cfg.get("scout_max", 2e-09):
                continue
            scouted.add((i, j))
            err, sa, sb = test(system, i, j)
            if min(sa, sb) > 4e-08 and err < cfg.get("disjoint_accept", 0.00012):
                if len(groups[i]) < len(groups[j]) or (
                    len(groups[i]) == len(groups[j]) and sb > sa
                ):
                    return (j, i, err)
                return (i, j, err)
    return best

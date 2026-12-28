"""Find weakly interacting blocks for independent warp probes."""

from __future__ import annotations

import numpy as np

from .spectral_field import nullspace


def path(sys, k, num):
    r = np.asarray(sys.rows[k][0])
    b = sys.rhs[k][0]
    lo = -4.78 / max(abs(r))
    hi = min(b - 0.1, 4.75 / max(abs(r)))
    return np.linspace(lo, hi, num)[:, None] * r


def test(sys, a, b):
    p = sys.problem
    ga = sys.groups[a]
    gb = sys.groups[b]
    pt = p.origin.copy()
    raw = []
    for bv in path(sys, b, 4):
        pt[gb] = bv
        part = []
        for av in path(sys, a, 4):
            pt[ga] = av
            part.append(p.grad(pt))
        raw.append(part)
    raw = np.stack(raw)
    ea = np.diff(raw, n=3, axis=1)[:, 0]
    eb = np.diff(raw, n=3, axis=0)[0]
    ab = np.diff(ea, n=3, axis=0)[0]
    base = np.sqrt(np.mean(raw**2, axis=(0, 1)))
    sc = np.maximum(1e-80, base + np.median(base) * 0.02)
    cross = ab / sc
    ea2 = np.diff(ea, n=2, axis=0)
    eb2 = np.diff(eb, n=2, axis=0)
    ra = np.linalg.norm(cross) / max(1e-80, np.linalg.norm(ea2 / sc))
    rb = np.linalg.norm(cross) / max(1e-80, np.linalg.norm(eb2 / sc))
    sa = np.linalg.norm(np.diff(ea, axis=0)[:, gb] / sc[gb])
    sb = np.linalg.norm(np.diff(eb, axis=0)[:, ga] / sc[ga])
    return (max(ra, rb), sa, sb)


def candidates(sys):
    rng = sys.problem.rng
    gs = sys.groups
    valid = sys.valid
    pool = []
    for i, k in enumerate(valid):
        for h in valid[:i]:
            pool.append((len(gs[k]) * len(gs[h]) * rng.uniform(0.86, 1.19), k, h))
    return sorted(pool)


def locate(sys, limit):
    cfg = sys.problem.config
    rank = candidates(sys)
    best = None
    quality = np.inf
    for _, a, b in rank[:limit]:
        err, sa, sb = test(sys, a, b)
        signal = min(sa, sb)
        if err < quality and signal > 4e-08:
            quality = err
            best = (a, b, sa, sb)
        if quality < cfg.get("disjoint_stop", 4e-07):
            break
    if best is None or quality > cfg.get("disjoint_accept", 0.00012):
        return None
    a, b, sa, sb = best
    if len(sys.groups[a]) < len(sys.groups[b]) or (
        len(sys.groups[a]) == len(sys.groups[b]) and sb > sa
    ):
        return (b, a, quality)
    return (a, b, quality)


def learn(sys, a, b):
    return active_learn(sys, a, b)


def capture(sys, a, b):
    from .axis_fit import filter_basis
    from .levy_model import sample_on_plane

    p = sys.problem
    rng = p.rng
    cfg = p.config
    ia = sys.groups[a]
    ib = sys.groups[b]
    r = np.asarray(sys.rows[b][0])
    width = len(r)
    frame = nullspace([r], width)
    ns = cfg.get("disjoint_points", width + 10)
    s = cfg.get("disjoint_times", 5)
    proj = filter_basis(s)
    v = cfg.get("disjoint_span", 2.45) * r
    xs = sample_on_plane(rng, [r], width, ns)
    xs /= np.maximum(1.0, np.max(abs(xs) / (4.98 - abs(v)), axis=1))[:, None]
    pt = p.origin.copy()
    av = path(sys, a, s)
    hs = []
    pools = cfg.get("disjoint_pools", 2)
    for epoch in range(pools):
        if epoch:
            pt = rng.uniform(-1.75, 1.75, len(pt))
        raw = []
        for xx in xs:
            pair = []
            for sign in (-1.0, 1.0):
                pt[ib] = xx + sign * v
                part = []
                for val in av:
                    pt[ia] = val
                    part.append(p.grad(pt)[ib])
                pair.append(part)
            raw.append(proj @ (np.array(pair[1]) - pair[0]))
        hs.append(raw)
    return (xs, np.concatenate(hs, axis=1), frame)


def active_learn(sys, a, b):
    from .axis_fit import solve_axes
    from .levy_model import initial_rows, merge

    x, y, frame = capture(sys, a, b)
    rows = solve_axes(x, y, frame, sys.problem.rng, sys.problem.config)
    return merge(initial_rows(sys)[b], rows)

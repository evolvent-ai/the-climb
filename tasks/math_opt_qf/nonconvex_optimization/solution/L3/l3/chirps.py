"""Generate line probes along fitted axes and collect their gradient responses."""

from __future__ import annotations

import numpy as np

from .impulses import transform


class Controls:
    def __init__(self, problem, groups, rows, rhs, alphas):
        self.problem = problem
        self.groups = groups
        self.rows = rows
        self.rhs = rhs
        self.alphas = alphas
        self.valid = [pos for pos, r in enumerate(rows) if len(r)]
        self.labels = np.zeros(len(problem.origin), int)
        self.modes = {}
        for pos, idx in enumerate(groups):
            self.labels[idx] = pos
            if pos not in self.valid:
                continue
            row = np.array(rows[pos][0])
            cut = rhs[pos][0]
            alpha = alphas[pos][0]
            peak = 4.82 * (0.94 * np.sign(row) + 0.06 * row / max(abs(row)))
            hi = row @ peak - cut
            lo = hi - np.min((4.94 + np.sign(row) * peak) / np.maximum(abs(row), 1e-80))
            lower = transform(lo, alpha)[0]
            upper = transform(hi, alpha)[0]
            self.modes[pos] = (row, cut, alpha, peak, lower, upper, lo, hi)

    def strength(self, k):
        r, b, a, pk, lo, hi, _, _ = self.modes[k]
        idx = self.groups[k]
        return (hi - lo) * np.linalg.norm(r * self.problem.axis[idx])

    def paths(self, k, vals):
        r, b, a, peak, v0, v1, t0, t1 = self.modes[k]
        vals = np.clip(np.asarray(vals), v0, v1)
        lo = np.full(vals.shape, t0)
        hi = np.full(vals.shape, t1)
        for _ in range(48):
            mid = (lo + hi) * 0.5
            above = transform(mid, a)[0] > vals
            hi = np.where(above, mid, hi)
            lo = np.where(above, lo, mid)
        return peak + ((lo + hi) * 0.5 + b - r @ peak)[:, None] * r


class Chirp:
    def __init__(self, system, source, pump, delta):
        self.system = system
        self.source = source
        self.pump = pump
        self.delta = delta

    def measure(self, x, count, offset=0.62):
        sys = self.system
        grp = sys.groups
        lo, hi = sys.modes[self.source][4:6]
        dt = min(self.delta, (hi - lo) * 0.97 / max(1, count - 1))
        times = (np.arange(count) - 0.5 * (count - 1)) * dt
        mid = np.clip(lo + (hi - lo) * offset, lo - min(times), hi - max(times))
        steps = sys.paths(self.source, mid + times)
        p = x.copy()
        p[grp[self.pump]] = sys.modes[self.pump][3]
        out = []
        for step in steps:
            p[grp[self.source]] = step
            out.append(sys.problem.grad(p))
        return np.stack(out)


class LocalChirp:
    def __init__(self, system, source, pump, column, anchor, delta):
        self.system = system
        self.source = source
        self.pump = pump
        self.column = column
        self.anchor = anchor
        self.delta = delta

    def measure(self, x, count, offset=0.62):
        sys = self.system
        grp = sys.groups
        idx = grp[self.source]
        center = self.anchor[self.column]
        radius = 4.96 - abs(center)
        dt = min(self.delta, radius * 1.84 / max(1, count - 1))
        times = (np.arange(count) - 0.5 * (count - 1) + 0.4 * (offset - 0.62)) * dt
        point = x.copy()
        point[grp[self.pump]] = sys.modes[self.pump][3]
        point[idx] = self.anchor
        out = []
        for t in times:
            point[idx[self.column]] = center + t
            out.append(sys.problem.grad(point))
        return np.stack(out)


def physical_chirps(sys, number):
    p = sys.problem
    cfg = p.config
    rng = p.rng
    rank = sorted(sys.valid, key=sys.strength, reverse=True)
    ng = len(sys.groups)
    pool = []
    for j, idx in enumerate(sys.groups):
        column = np.argmax(p.axis[idx])
        ratio = p.axis[idx][column] / np.maximum(np.quantile(p.axis[idx], 0.72), 1e-80)
        score = ratio**0.6 * (p.axis[idx][column] / np.max(p.axis)) ** 0.86
        pool.append((score * rng.uniform(0.8, 1.3), j, column))
    pairs = []
    limit = min(ng, cfg.get("ray_trials", 7))
    candidates = sorted(pool, reverse=True)[: max(2, limit)]
    for i, (_, k, col) in enumerate(candidates):
        options = [j for j in rank if j != k]
        if not options:
            continue
        pump = options[i % min(3, len(options))]
        idx = sys.groups[k]
        base = rng.uniform(-0.65, 0.65, len(idx))
        if len(sys.rows[k]):
            mat = np.array(sys.rows[k])
            goal = np.minimum(mat @ base, np.array(sys.rhs[k]) - 0.4)
            base += (goal - mat @ base) @ mat
        line = LocalChirp(sys, k, pump, col, base, 0.038)
        test = line.measure(p.origin, 13)
        valid = [j for j in range(ng) if j not in (k, pump)]
        ratio = []
        for j in valid:
            y = test[:, sys.groups[j]]
            s = np.linalg.norm(np.diff(y, n=3, axis=0))
            t = np.linalg.norm(np.diff(y, n=5, axis=0))
            ref = np.linalg.norm(y)
            if s > max(1e-80, 2e-12 * ref) and t > 2e-13 * ref:
                ratio.append(np.sqrt(t / max(s, 1e-90)))
        guess = np.quantile(ratio, 0.83) if ratio else 0.32
        omega = 2 * np.arcsin(np.clip(guess * 0.52, 0.002, 0.98)) / 0.038
        line.delta = min(cfg.get("ray_phase", 1.85) / omega, (4.9 - abs(base[col])) * 0.081)
        test = line.measure(p.origin, 17)
        scores = []
        for j in valid:
            y = test[:, sys.groups[j]]
            s = np.linalg.svd(np.diff(y, n=5, axis=0), compute_uv=False)
            rel = s[0] / max(1e-85, np.linalg.norm(y))
            scores.append(
                np.log10(max(1e-08, s[1] / max(s[0], 1e-85)))
                + max(0.0, -np.log10(max(1e-20, rel)) - 7.0) * 0.8
            )
        pairs.append((np.quantile(scores, 0.65), line))
    picks = []
    for _, line in sorted(pairs, key=lambda ent: ent[0]):
        if picks and line.pump == picks[0].pump:
            opts = [j for j in rank if j not in (line.source, line.pump)]
            if opts:
                line.pump = opts[0]
        picks.append(line)
        if len(picks) >= number:
            break
    return picks


def plan_chirps(sys, number):
    p = sys.problem
    cfg = p.config
    rng = p.rng
    rank = sorted(sys.valid, key=sys.strength, reverse=True)
    count = len(rank)
    limit = min(count, cfg.get("ray_trials", 8))
    pool = rank[: min(count, 2 * limit)]
    rng.shuffle(pool)
    pool = pool[:limit]
    pairs = []
    if count < 2:
        return []
    for k in pool:
        pump = next((it for it in rank if it != k))
        line = Chirp(sys, k, pump, 0.065)
        test = line.measure(p.origin, 13)
        valid = [j for j in range(len(sys.groups)) if j not in (k, pump)]
        ratio = []
        for j in valid:
            y = test[:, sys.groups[j]]
            a = np.linalg.norm(np.diff(y, n=3, axis=0))
            b = np.linalg.norm(np.diff(y, n=5, axis=0))
            ref = np.linalg.norm(y)
            if a > 2e-12 * ref and b > 2e-13 * ref:
                ratio.append(np.sqrt(b / max(a, 1e-90)))
        guess = np.quantile(ratio, 0.85) if ratio else 0.21
        omega = 2 * np.arcsin(np.clip(guess * 0.52, 0.004, 0.98)) / 0.065
        span = np.diff(sys.modes[k][4:6])[0]
        line.delta = min(cfg.get("ray_phase", 1.85) / omega, span / 30.0)
        test = line.measure(p.origin, 17)
        scores = []
        for j in valid:
            y = test[:, sys.groups[j]]
            arr = np.diff(y, n=5, axis=0)
            s = np.linalg.svd(arr, compute_uv=False)
            rel = s[0] / max(1e-85, np.linalg.norm(y))
            score = s[1] / max(1e-85, s[0]) if len(s) > 1 else 0.1
            scores.append(
                np.log10(max(1e-08, score)) + max(0.0, -np.log10(max(1e-30, rel)) - 7.0) * 0.4
            )
        rankval = np.quantile(scores, 0.65) if scores else 0.0
        pairs.append((rankval, line))
    picks = []
    for _, line in sorted(pairs, key=lambda z: z[0]):
        if len(picks) and line.pump == picks[0].pump and (count >= 3):
            line.pump = next((k for k in rank if k != line.source and k != picks[0].pump))
        picks.append(line)
        if len(picks) >= number:
            break
    return picks


def acquisitions(sys, line, X, labels, fold, ntrain, steps, degree):
    rng = sys.problem.rng
    n = len(sys.problem.origin)
    idxs = sys.groups
    nt = len(X)
    inputs = np.zeros((ntrain + nt, n))
    inputs[ntrain:] = X
    Y = []
    active = {line.source, line.pump}
    fixed = {}
    for pos in sys.valid:
        if pos in active:
            continue
        idx = idxs[pos]
        r = np.array(sys.rows[pos])
        b = np.array(sys.rhs[pos])
        a = np.array(sys.alphas[pos])
        fixed[pos] = transform(-b, a)[1]
        base = rng.uniform(-1.0, 1.0, (ntrain, len(r))) * np.minimum(
            12.0, 4.7 / np.max(abs(r), axis=1)
        )
        dith = base @ r
        dith /= np.maximum(1.0, np.max(abs(dith), axis=1) / 4.86)[:, None]
        inputs[:ntrain, idx] = dith
    for i, xx in enumerate(inputs):
        offset = rng.uniform(0.38, 0.84) if i < ntrain else 0.62
        signal = np.diff(line.measure(xx, steps, offset), n=degree, axis=0)
        if i < ntrain:
            for pos, base in fixed.items():
                idx = idxs[pos]
                r = np.array(sys.rows[pos])
                der = transform(r @ xx[idx] - sys.rhs[pos], np.array(sys.alphas[pos]))[1]
                g = signal[:, idx]
                signal[:, idx] = g + g @ r.T * (base / der - 1.0) @ r
        Y.append(signal)
    return np.stack(Y)

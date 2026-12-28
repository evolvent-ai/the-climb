"""Probe a fitted block and estimate its effect on the remaining groups."""

from __future__ import annotations

import time

import numpy as np

from .axis_fit import filter_basis, solve_axes
from .spectral_field import nullspace


def tap(sys, index, at, col, weight, background, records=(), shrink=1.0):
    p = sys.problem
    rng = p.rng
    cfg = p.config
    g = sys.groups[index]
    width = len(at)
    room = 4.99 - abs(at)
    rem = np.flatnonzero((np.arange(width) != col) & (room > 0.3))
    sz = min(len(rem), cfg.get("tap_bundle", max(3, min(12, round(len(p.origin) / 520)))))
    opts = rem[np.argsort(-((weight[rem] + 1e-50) ** 0.52) * rng.uniform(0.33, 1.55, len(rem)))]
    cols = opts[:sz]
    dv = np.zeros(width)
    dv[cols] = (
        rng.choice([-1.0, 1.0], sz)
        * rng.uniform(0.65, 1.0, sz)
        * np.minimum(room[cols], min(0.95, 2.3 / np.sqrt(max(1, sz))))
    )
    delta = min(cfg.get("tap_width", 1.07), room[col])
    point = background.copy()
    raw = []
    nodes = np.linspace(-1.0, 1.0, 4)
    if cfg.get("safe_tap", False):
        dv *= shrink
        delta *= shrink
        if records:
            axes = np.stack([e[0] for e in records])
            cuts = np.array([e[1] for e in records])
            slack = cuts - axes @ at
            used = abs(axes @ dv) + abs(axes[:, col] * delta)
            trusted = (slack > 0.055) & (np.array([e[3] for e in records]) < 0.065)
            if trusted.any():
                rate = min(1.0, np.min(0.94 * slack[trusted] / np.maximum(used[trusted], 1e-80)))
                dv *= rate
                delta *= rate
    for scale in nodes:
        section = []
        center = at + scale * dv
        for val in nodes:
            point[g] = center
            point[g[col]] += val * delta
            section.append(p.grad(point))
        raw.append(section)
    raw = np.stack(raw)
    wave = np.diff(raw, n=3, axis=1)[:, 0]
    second = np.diff(wave, n=2, axis=0)
    res = second[0] - second[1]
    mag = np.max(abs(raw), axis=(0, 1)) + np.median(abs(raw)) * 0.003 + 1e-80
    noise = 1e-13 * mag
    sn = abs(second.mean(axis=0)) / noise
    mask = sn > cfg.get("tap_mask", 3.2)
    quality = np.linalg.norm(res / mag) / max(1e-85, np.linalg.norm(second / mag))
    strength = np.quantile(sn[mask], 0.45) if mask.any() else 0.0
    return (mask, quality, strength, delta)


def modes(sys, k, at, bank, limit):
    p = sys.problem
    cfg = p.config
    rng = p.rng
    groups = sys.groups
    idx = groups[k]
    weights = []
    for rep in range(cfg.get("tap_pilot", 6)):
        bg = rng.uniform(-1.7, 1.7, len(p.origin))
        bg[idx] = at
        weights.append(abs(p.grad(bg)[idx]))
    w = np.median(weights, axis=0)
    bg = p.origin.copy()
    eligible = np.flatnonzero(abs(at) < 4.4)
    cols = eligible[np.argsort(-(w[eligible] ** 0.7) * rng.uniform(0.76, 1.3, len(eligible)))]
    best = []
    n = len(bg)
    for iteration in range(min(limit, 2 * len(cols))):
        col = cols[iteration % len(cols)]
        mask, err, level, delta = tap(
            sys, k, at, col, w, bg, bank[k], 0.65 if iteration >= 5 and (not best) else 1.0
        )
        active = np.array([mask[g].mean() > cfg.get("tap_expand", 0.13) for g in groups])
        active[k] = True
        coverage = active.mean()
        score = (
            np.log10(max(1.0, level)) - 0.8 * max(0.0, np.log10(max(err, 1e-18)) + 8.0)
        ) * np.sqrt(max(0.01, 1.0 - coverage))
        frac = np.mean(mask)
        if (
            level < 60
            or coverage > 0.98
            or err > cfg.get("tap_accept", 1.2e-05)
            or (frac < 0.013)
            or (np.count_nonzero(mask) < min(69, n * 0.12))
        ):
            continue
        active_mask = np.zeros(n, bool)
        for g, yes in zip(groups, active):
            if yes:
                active_mask[g] = True
        active_mask |= mask
        if any((np.mean(active_mask != prior[2]) < max(0.003, 0.07 * frac) for prior in best)):
            continue
        best.append((score, col, active_mask, delta))
        best.sort(key=lambda z: -z[0])
        if len(best) >= cfg.get("tap_options", 3):
            break
    return best


class Pump:
    def __init__(self, sys, k, at, mode, bank):
        self.sys = sys
        self.k = k
        self.at = at
        self.mode = mode
        p = sys.problem
        cfg = p.config
        rng = p.rng
        ng = len(sys.groups)
        score, col, mask, delta = mode
        self.mask = mask
        available = [j for j, g in enumerate(sys.groups) if not mask[g].any()]
        m = len(available)
        count = max(1, min(max(1, m // 3), round(m * cfg.get("tap_pump_rate", 0.086))))
        self.pool = rng.choice(available, count, replace=False)
        self.pump = p.origin.copy()
        self.baseline = p.origin.copy()
        self.use = np.zeros(ng, bool)
        self.use[available] = True
        self.use[self.pool] = False
        for j in self.pool:
            g = sys.groups[j]
            self.pump[g] = rng.choice([-1.0, 1.0], len(g)) * rng.uniform(2.9, 4.85, len(g))
            self.baseline[g] = rng.uniform(-1.6, 1.6, len(g))
        self.ctrl = np.concatenate([sys.groups[j] for j in self.pool])
        self.signed = False
        known = [j for j in sys.valid if j in available]
        if len(known) >= 2:
            self.use[available] = True
            self.signed = True
            self.pool = np.array(known)
            self.pump.fill(0.0)
            self.baseline.fill(0.0)
            self.ctrl = np.concatenate([sys.groups[j] for j in known])
            for j in known:
                g = sys.groups[j]
                r = np.asarray(sys.rows[j][0])
                self.pump[g] = r * rng.uniform(1.6, 3.7) * rng.choice([-1.0, 1.0])
                self.baseline[g] = -self.pump[g] * 0.81
        self.count = cfg.get("tap_times", 6)
        self.filter = filter_basis(self.count)
        t = np.linspace(-1.0, 1.0, self.count)
        self.levels = t * delta if np.ndim(delta) == 0 else t[:, None] * delta

    def clamp(self, x):
        x[:, self.mask] = 0.0
        if self.signed:
            for k in self.pool:
                g = self.sys.groups[k]
                room = 4.985 - np.maximum(abs(self.pump[g]), abs(self.baseline[g]))
                v = x[:, g]
                x[:, g] = v / np.maximum(1.0, np.max(abs(v) / room, axis=1))[:, None]
        return x

    def observe(self, x):
        sys = self.sys
        p = sys.problem
        idx = sys.groups[self.k]
        col = self.mode[1]
        pt = x.copy()
        pt[self.mask] = 0.0
        pt[idx] = self.at
        raw = []
        for setting in (self.baseline, self.pump):
            pt[self.ctrl] = setting[self.ctrl] + (x[self.ctrl] if self.signed else 0.0)
            part = []
            for val in self.levels:
                pt[idx[col]] = self.at[col] + val
                part.append(p.grad(pt))
            raw.append(part)
        return self.filter @ (np.stack(raw[1]) - raw[0])


def samples(sys, bank, count):
    from .levy_model import sample_on_plane

    p = sys.problem
    cfg = p.config
    rng = p.rng
    n = len(p.origin)
    xs = np.zeros((count, n))
    frames = []
    for k, g in enumerate(sys.groups):
        known = [v[0] for v in bank[k] if v[3] < cfg.get("tap_frozen", 8e-06)]
        fr = nullspace(known, len(g))
        frames.append(fr)
        xs[:, g] = sample_on_plane(rng, known, len(g), count) if len(fr) else 0.0
    return (xs, frames)


def train(sys, bank, x, y, frames, active):
    from .levy_model import merge

    p = sys.problem
    cfg = p.config
    for k in p.rng.permutation(np.flatnonzero(active)):
        if time.monotonic() > p.deadline - 0.8:
            break
        if not len(frames[k]):
            continue
        g = sys.groups[k]
        raw = y[:, :, g]
        scale = np.max(abs(raw))
        base = np.linalg.norm(p.initial_grad[g])
        if scale < max(1e-85, base * 1e-13):
            continue
        entries = solve_axes(x[:, g], raw, frames[k], p.rng, cfg)
        bank[k] = merge(bank[k], entries)


def solve(sys, bank, source):
    from .levy_model import find_anchor, vectors
    from .manifold import finish
    from .warp_opt import polished

    p = sys.problem
    cfg = p.config
    n = len(p.origin)
    point = p.best_x.copy()
    used = []
    gs = sys.groups
    src, at = source
    options = modes(sys, src, at, bank, cfg.get("tap_tries", 10))
    tried = []
    for turn in range(cfg.get("tap_epochs", 5)):
        if not options and cfg.get("safe_tap", False) and (p.budget - p.calls > 440):
            from .cone_search import sparse_test
            from .levy_model import anchor

            for again in range(2):
                if not again and bank[src]:
                    deep = anchor(bank[src], p.rng, 0.3, radius=1.55)
                    if sparse_test(sys, src, deep)[0]:
                        at = deep
                else:
                    alt = find_anchor(sys, bank, 58, list(set(used + [src])))
                    if alt is None:
                        break
                    src, at = alt
                options = modes(sys, src, at, bank, max(3, cfg.get("tap_tries", 10) - 2))
                if options:
                    break
        if not options:
            break
        rr, bb, aa, ee = vectors(bank)
        need = np.zeros(n)
        for g, e in zip(gs, ee):
            need[g] = 1.0 - np.sum(np.array(e) < 6e-05) / len(g)
        scores = [
            np.mean(need[~z[2]]) * np.mean(~z[2]) ** 0.7 * np.sqrt(max(0.1, z[0])) for z in options
        ]
        mode = options.pop(int(np.argmax(scores)))
        pump = Pump(sys, src, at, mode, bank)
        cost = pump.count * 2
        left = p.budget - p.calls
        count = min(
            cfg.get("tap_next", cfg.get("tap_count", 54)) if turn else cfg.get("tap_count", 54),
            max(0, (left - cfg.get("tap_reserve", 135)) // cost),
        )
        tried.append(mode[1])
        used.append(src)
        if count < cfg.get("tap_min", 26):
            break
        x, frames = samples(sys, bank, count)
        pump.clamp(x)
        if not (cfg.get("map_groups", False) and n >= cfg.get("map_min", 5000)):
            from .block_reuse import prepare, regroup

            masks = prepare(sys, bank, pump, x)
            y = np.stack([pump.observe(v) for v in x])
            old = gs[src]
            sys, bank, frames, active = regroup(sys, bank, pump, x, y, masks)
            gs = sys.groups
            src = int(sys.labels[old[0]])
            used = [src]
            train(sys, bank, x, y, frames, active)
        else:
            y = np.stack([pump.observe(v) for v in x])
            train(sys, bank, x, y, frames, pump.use)
        from .block_reuse import extend_controls

        sys = extend_controls(sys, bank)
        rr, bb, aa, ee = vectors(bank)
        point = polished(p, gs, rr, bb, ee, 0.00055, point, cfg.get("tap_polish", 45))
        left = p.budget - p.calls
        if left < cost * (cfg.get("tap_min", 26) + 2) + 120:
            break
        if not options or turn % 2 == 1:
            alt = find_anchor(sys, bank, 96, used)
            if alt is not None:
                src, at = alt
                options = modes(sys, src, at, bank, cfg.get("tap_tries", 10))
                tried = []
    rr, bb, aa, ee = vectors(bank)
    point = polished(p, gs, rr, bb, ee, 0.0009, point, 75)
    return finish(p, gs, rr, bb, aa, ee, start=point)

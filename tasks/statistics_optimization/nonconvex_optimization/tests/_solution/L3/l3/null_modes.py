"""Find low-noise linear combinations of observations along controlled rays."""

from __future__ import annotations

import numpy as np

from .levy_model import merge, sample_on_plane
from .spectral_field import nullspace


def decoder(noise, signal, ids, options, cfg):
    """Use a fixed permutation for a reproducible split of the measured noise rows."""
    frac = cfg.get("rn_train", 0.87)
    n0 = round(len(noise) * frac)
    ns = max(3, round(len(signal) * frac))
    sets = []
    rng = np.random.default_rng(1559)
    perm = rng.permutation(len(noise))
    noise = noise[perm]
    scale = (
        np.linalg.norm(noise[:n0], axis=0) / np.sqrt(n0)
        + np.linalg.norm(signal, axis=0) / np.sqrt(len(signal)) * 0.002
    )
    scale += np.median(scale) * 5e-05 + 1e-75
    noise = noise / scale
    signal = signal / scale
    signal -= signal.mean(axis=0)
    for index in options:
        if len(index) >= n0 - 5:
            continue
        y = noise[:n0, index]
        train = signal[:ns, index]
        u, s, v = np.linalg.svd(y, full_matrices=False)
        floor = max(np.sqrt(n0) * cfg.get("rn_floor", 8e-12), s[0] * 1e-14)
        mat = v / np.hypot(s, floor)[:, None]
        z = train @ mat.T
        vv, ss, q = np.linalg.svd(z, full_matrices=False)
        weights = q[: min(5, len(q))] @ mat
        mag = np.linalg.norm(weights, axis=1)
        weights /= mag[:, None]
        strength = np.linalg.norm(signal[:, index] @ weights.T, axis=0) / np.sqrt(len(signal))
        res = np.linalg.norm(noise[n0:, index] @ weights.T, axis=0) / np.sqrt(len(noise) - n0)
        risk = (res + floor / np.sqrt(n0)) / np.maximum(1e-85, strength)
        for w, err, amp in zip(weights, risk, strength):
            full = np.zeros(len(ids))
            full[index] = w / scale[index]
            full /= np.max(abs(full)) + 1e-85
            sets.append((err, full, signal[:, index] @ w, amp))
    if not sets:
        return []
    chosen = []
    patterns = []
    for risk, vec, pattern, amp in sorted(
        sets, key=lambda item: item[0] / max(1e-80, item[3]) ** cfg.get("rn_amp_power", 0.0)
    ):
        pr = pattern / np.maximum(1e-85, np.linalg.norm(pattern))
        qual = np.linalg.norm(
            pr - (np.stack(patterns).T @ (np.stack(patterns) @ pr) if patterns else 0.0)
        )
        if qual < 0.2:
            continue
        if patterns:
            pr = pr - np.stack(patterns).T @ (np.stack(patterns) @ pr)
        patterns.append(pr / np.maximum(1e-85, np.linalg.norm(pr)))
        chosen.append((vec, risk, amp))
        if len(chosen) >= cfg.get("rn_sensors", 4):
            break
    return chosen


def acquire(sys, k, count, background, ids, decode):
    from .axis_fit import solve_axes

    p = sys.problem
    cfg = p.config
    rng = p.rng
    g = sys.groups[k]
    r = sys.rows[k][0]
    span = cfg.get("rn_span", 2.25)
    v = span * r
    xs = sample_on_plane(rng, [r], len(g), count)
    xs /= np.maximum(1.0, np.max(abs(xs) / (4.985 - abs(v)), axis=1))[:, None]
    frame = nullspace([r], len(g))
    pt = background.copy()
    eps = cfg.get("rn_eps", 1.1e-05)
    raw = []
    for x in xs:
        pair = []
        for off in (-1.0, 1.0):
            pt[g] = x + off * v
            part = []
            for vec, _, _ in decode:
                pt[ids] = background[ids] + eps * vec
                vp = p.grad(pt)[g]
                pt[ids] = background[ids] - eps * vec
                vm = p.grad(pt)[g]
                part.append((vp - vm) / (2 * eps))
            pair.append(part)
        raw.append(np.array(pair[1]) - pair[0])
    obs = np.stack(raw)
    rows = solve_axes(xs, obs, frame, rng, cfg)
    return (xs, obs, rows)


def make_options(sys, k, ids, cfg):
    rng = sys.problem.rng
    gs = [g for j, g in enumerate(sys.groups) if j != k]
    allinds = [np.searchsorted(ids, g) for g in gs]
    options = list(allinds)
    for num in cfg.get("rn_pack", [3, 8, 15]):
        order = rng.permutation(len(gs))
        options.extend(
            (
                np.concatenate([allinds[j] for j in order[q : q + num]])
                for q in range(0, len(gs), num)
                if len(order[q : q + num]) >= min(2, num)
            )
        )
    options.append(np.arange(len(ids)))
    return options


def bootstrap(sys):
    from .levy_model import find_anchor, initial_rows

    p = sys.problem
    cfg = p.config
    n = len(p.origin)
    gs = sys.groups
    rng = p.rng
    bank = initial_rows(sys)
    if not sys.valid:
        return (bank, None)
    k = min(sys.valid, key=lambda j: len(gs[j]) + rng.uniform(-2.0, 2.0))
    bg = rng.uniform(-1.2, 1.2, n)
    cfg.setdefault("rn_sensors", 3)
    from .rayjets import space as method

    frames = cfg.get("rn_frames", 78 if n < 1200 else 23)
    steps = cfg.get("rn_steps", 12 if n < 1200 else 15)
    noise, sig, curve, ids = method(sys, k, frames, steps, bg)
    options = make_options(sys, k, ids, cfg)
    chosen = decoder(noise, sig, ids, options, cfg)
    if len(chosen) < 2:
        return (bank, None)
    state = rng.bit_generator.state
    count = cfg.get("rn_count", len(gs[k]) + 10)
    x, y, rows = acquire(sys, k, count, bg, ids, chosen)
    bank[k] = merge(bank[k], rows)
    source = find_anchor(sys, bank, 125)
    if source is None and n < 1200 and (p.budget - p.calls > 1950):
        from .mode_selection import select

        other = select(noise, sig, ids, options, cfg, decoder)
        after = rng.bit_generator.state
        if len(other) >= 2:
            rng.bit_generator.state = state
            _, _, rows = acquire(sys, k, count, bg, ids, other)
            trial = initial_rows(sys)
            trial[k] = merge(trial[k], rows)
            source = find_anchor(sys, trial, 125)
            if source is not None:
                bank = trial
            else:
                rng.bit_generator.state = after
    return (bank, source)

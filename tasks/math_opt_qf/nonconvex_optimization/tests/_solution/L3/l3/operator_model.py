"""Fit warp rows to differences between observed and predicted responses."""

from __future__ import annotations

import numpy as np

from .harmonics import phase_axes
from .ridge import log_curves, terms
from .spectral_field import nullspace


def spectrum(arg, alpha):
    first, second = terms(arg)
    sl = 1.0 + alpha * second
    shape = np.exp(alpha * first) * sl
    at = np.maximum(1e-25, arg)
    log = np.log(at)
    rate = np.where(
        arg > 0.0, alpha / np.sqrt(at) * (1.0 + 0.5 * log + (1.0 + 0.25 * log) / sl), 0.0
    )
    return (shape, rate, first + second / sl)


def measurements(rows, x, y, p):
    observed = rows @ y.transpose(0, 2, 1)
    loaded = rows @ p.transpose(0, 2, 1)
    strength = np.sum(loaded**2, axis=2).T
    cross = np.sum(loaded * observed, axis=2).T
    values = cross / np.maximum(1e-100, strength)
    power = np.sum(observed**2, axis=2).T
    unexplained = np.maximum(0.0, power - values * cross)
    baseline = np.sum((observed - loaded) ** 2, axis=2).T
    idx = np.argsort(strength, axis=1)[:, len(x) // 6 :]

    def select(a):
        return np.take_along_axis(a, idx, axis=1)

    return (
        select(rows @ x.T),
        select(values),
        select(strength),
        select(unexplained),
        select(baseline),
    )


def rank_candidates(rows, x, y, p):
    coord, ratio, energy, err, signal = measurements(rows, x, y, p)
    weighted = 1.0 / np.maximum(np.median(energy, axis=1)[:, None] * 0.15 + 1e-80, energy)
    shape = np.argsort(coord, axis=1)
    ordered = np.take_along_axis(ratio, shape, axis=1)
    count = max(4, round(0.3 * ratio.shape[1]))
    scale = np.maximum(5e-05, np.quantile(ratio, 0.85, axis=1) - np.quantile(ratio, 0.15, axis=1))
    low = ordered[:, :count]
    high = ordered[:, -count:]

    def spread(a):
        return np.median(abs(a - np.median(a, axis=1)[:, None]), axis=1)

    angle = np.sqrt(
        np.sum(err * weighted, axis=1) / np.maximum(1e-80, np.sum(signal * weighted, axis=1))
    )
    return angle + np.minimum(spread(low), spread(high)) / scale


def fit_rows(rows, x, y, p, iterations):
    coord, ratio, energy, err, base = measurements(rows, x, y, p)
    sign, b, a, g, h = log_curves(coord, ratio)
    r = rows * sign[:, None]
    nr, n = r.shape
    t = len(x)
    view_count = y.shape[1]
    scale = np.maximum(1e-75, np.sqrt(np.mean((r @ (y - p).reshape(-1, n).T) ** 2, axis=1)))
    damp = np.full(nr, 5e-05)

    def evaluate(r, b, a, need):
        arg = r @ x.T - b[:, None]
        level, rho, da = spectrum(arg, a[:, None])
        zero, dr, ddl = spectrum(-b, a)
        lam = level / zero[:, None]
        pr = (r @ p.reshape(-1, n).T).reshape(nr, t, view_count)
        obs = (r @ y.reshape(-1, n).T).reshape(nr, t, view_count)
        res = obs - pr * lam[:, :, None]
        w = 1.0 / (scale[:, None, None] * np.maximum(1.0, np.sqrt(lam))[:, :, None])
        res *= w
        if not need:
            return np.mean(res**2, axis=(1, 2))
        dt = lam * rho
        dz = pr * dt[:, :, None]
        vec = (
            y[None, :, :, :]
            - lam[:, :, None, None] * p[None, :, :, :]
            - dz[:, :, :, None] * x[None, :, None, :]
        )
        vec -= np.einsum("rtld,rd->rtl", vec, r)[:, :, :, None] * r[:, None, None, :]
        db = pr * (dt - lam * dr[:, None])[:, :, None]
        dc = -pr * (lam * (da - ddl[:, None]))[:, :, None]
        jac = np.concatenate((vec, db[:, :, :, None], dc[:, :, :, None]), axis=3) * w[:, :, :, None]
        return (res.reshape(nr, -1), jac.reshape(nr, -1, n + 2))

    for _ in range(iterations):
        res, jac = evaluate(r, b, a, True)
        jt = jac.transpose(0, 2, 1)
        gram = jt @ jac
        ids = np.arange(n + 2)
        gram[:, ids, ids] += np.maximum(1e-08, gram[:, ids, ids]) * (damp[:, None] + 1e-11) + 1e-12
        step = np.linalg.solve(gram, -jt @ res[:, :, None])[:, :, 0]
        step /= np.maximum(
            1.0, abs(step[:, n, None]) / 0.59 + np.linalg.norm(step[:, :n], axis=1)[:, None] / 0.18
        )
        candidate = r + step[:, :n]
        candidate /= np.maximum(1e-60, np.linalg.norm(candidate, axis=1))[:, None]
        bb = np.clip(b + step[:, n], -10.0, 10.0)
        aa = np.clip(a + step[:, n + 1], 4e-07, 0.508)
        take = evaluate(candidate, bb, aa, False) < np.mean(res**2, axis=1)
        r = np.where(take[:, None], candidate, r)
        b = np.where(take, bb, b)
        a = np.where(take, aa, a)
        damp = np.where(take, np.maximum(1e-09, damp * 0.23), np.minimum(10000000.0, damp * 6.0))
    loss = np.sqrt(evaluate(r, b, a, False))
    activity = np.sum(r @ x.T > b[:, None] + 0.07, axis=1)
    loss = np.maximum(loss, np.where(activity <= 2, 1.0, np.where(activity == 3, 0.005, 0.0)))
    return list(zip(r, b, a, loss))


def image_axes(x, y, p, rng, cfg):
    count, views, size = y.shape
    _, s, vr = np.linalg.svd(p.reshape(-1, size), full_matrices=False)
    rank = max(1, int(sum(s > s[0] * cfg.get("inv_rank", 4e-08))))
    cap = min(rank, views, size)
    candidates = []
    fields = []
    for d in sorted(set((min(cap, depth) for depth in (1, 2, 3, 4, 6, 8, cap)))):
        h = vr[:d]
        strength = np.maximum(s[:d], s[0] * 1e-11 + 1e-78)
        z = p @ h.T / strength
        u, sv, v = np.linalg.svd(z, full_matrices=False)
        inv = (
            v.transpose(0, 2, 1)
            / np.maximum(sv, sv[:, :1] * 2e-08 + 1e-80)[:, None, :]
            @ u.transpose(0, 2, 1)
        )
        weights = inv / strength[None, :, None]
        load = weights @ y
        des = weights @ p
        err = np.linalg.norm(des - h, axis=2)
        cond = np.linalg.norm(weights, axis=2)
        noise = cfg.get("op_noise", 2e-07)
        unc = err + noise * cond * np.sqrt(np.mean(np.sum(p**2, axis=2)))
        for j in range(min(d, 4)):
            fields.append((load[:, j], h[j], unc[:, j]))
    pairs = []
    for i, (v, h, err) in enumerate(fields):
        for j, (v2, h2, err2) in enumerate(fields[:i]):
            cosine = abs(h @ h2)
            merr = np.maximum(err, err2)
            risk = np.quantile(merr, 0.58) / max(1e-06, 1.0 - cosine)
            pairs.append((risk, i, j))
    for loss, i, j in sorted(pairs)[: cfg.get("op_pairs", 4)]:
        v, h, e = fields[i]
        v2, h2, e2 = fields[j]
        weight = np.maximum(e, e2)
        floor = max(np.quantile(weight, 0.39), np.quantile(weight, 0.65) * 0.08, 1e-10)
        xy = v - h + 1j * (v2 - h2)
        candidates.extend(
            phase_axes(xy * np.minimum(1.0, floor / np.maximum(1e-80, weight))[:, None], False)
        )
    return candidates


def samples_axes(y, p, rng):
    t, m, n = y.shape
    delta = y - p
    u, s, v = np.linalg.svd(delta, full_matrices=False)
    ranks = min(m, 3)
    rows = list(v[:, :ranks, :].reshape(-1, n))
    op = delta @ p.transpose(0, 2, 1)
    val, ev = np.linalg.eigh(0.5 * (op + op.transpose(0, 2, 1)))
    keep = abs(val) > np.max(abs(val), axis=1)[:, None] * 0.00013 + 1e-70
    inv = np.divide(1.0, val, where=keep, out=np.zeros_like(val))
    mat = ev.transpose(0, 2, 1) @ delta
    cov = mat.transpose(0, 2, 1) @ (mat * inv[:, :, None])
    v2, u2 = np.linalg.eigh(0.5 * (cov + cov.transpose(0, 2, 1)))
    top = np.argsort(-abs(v2), axis=1)[:, :ranks]
    rows.extend(np.take_along_axis(u2, top[:, None, :], axis=2).transpose(0, 2, 1).reshape(-1, n))
    norm = np.linalg.norm(cov, axis=(1, 2))
    cov /= np.maximum(np.median(norm) * 0.06 + 1e-75, norm)[:, None, None]
    for _ in range(2):
        rows.extend(np.linalg.eigh(np.einsum("t,tij->ij", rng.uniform(-0.45, 1.2, t), cov))[1].T)
    return rows


def learn_block(x, batches, frame, rng, cfg, prior=()):
    found = []
    extra = list(prior)
    allfits = []
    for stage in range(cfg.get("op_rounds", 3)):
        if not len(frame):
            break
        xx = x @ frame.T
        ys = []
        ps = []
        initial = []
        for ay, ap in batches:
            y = ay @ frame.T
            p = ap @ frame.T
            sz = np.sqrt(np.mean(np.sum(p**2, axis=2), axis=1))
            weights = 1.0 / np.maximum(np.median(sz) * 0.12 + 1e-75, sz)[:, None, None]
            ys.append(y * weights)
            ps.append(p * weights)
        if not ys:
            break
        y = np.concatenate(ys, axis=1)
        p = np.concatenate(ps, axis=1)
        n0 = len(frame)
        initial.extend(image_axes(xx, y, p, rng, cfg))
        initial.extend(samples_axes(y, p, rng))
        if len(ys) > 1:
            for yy, pp in zip(ys, ps):
                initial.extend(image_axes(xx, yy, pp, rng, cfg))
        if extra:
            initial.extend(np.stack(extra) @ frame.T)
        if n0 == 1:
            initial = [np.ones(1)]
        arr = np.array(initial)
        norm = np.linalg.norm(arr, axis=1)
        arr = arr[norm > 0.85] / norm[norm > 0.85, None]
        score = rank_candidates(arr, xx, y, p)
        picks = []
        for j in np.argsort(score):
            if not picks or np.max(abs(arr[picks] @ arr[j])) < cfg.get("op_merge", 0.995):
                picks.append(j)
            if len(picks) >= max(n0 + 3, round(cfg.get("op_factor", 1.65) * n0)):
                break
        trials = []
        for j in range(0, len(picks), 8):
            trials.extend(fit_rows(arr[picks[j : j + 8]], xx, y, p, cfg.get("op_iters", 10)))
        kept = []
        extras = []
        for rr, b, a, fit_loss in sorted(trials, key=lambda a: a[-1]):
            v = rr @ frame
            if abs(b) > 9.0:
                continue
            if kept and np.max(abs(np.array(kept) @ rr)) > 0.11:
                continue
            if fit_loss < cfg.get("op_lock", 0.0025):
                found.append((v, b, a, fit_loss))
                kept.append(rr)
            else:
                extras.append((v, b, a, fit_loss))
        allfits = extras
        if not kept:
            break
        frame = nullspace(kept, len(frame)) @ frame
        extra = [v for v, b, a, fit_loss in extras if fit_loss < 0.48]
    for v, b, a, fit_loss in sorted(allfits, key=lambda a: a[-1]):
        if fit_loss > 0.32:
            break
        if not found or np.max(abs(np.array([e[0] for e in found]) @ v)) < 0.14:
            found.append((v, b, a, fit_loss))
    return found

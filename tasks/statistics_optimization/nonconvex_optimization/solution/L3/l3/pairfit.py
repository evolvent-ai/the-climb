"""Estimate orientation, shift and strength of the quartic coordinate pairs."""

from __future__ import annotations

import numpy as np


def inputs(problem, trans, budget, initial):
    rng = problem.rng
    n = len(initial)
    groups = [idx for ids, mat in trans.widths for idx in ids]
    owner = np.zeros(n, int)
    ys = []
    even = []
    odd = []
    mask = []
    base = trans.gradient(problem.initial_grad)
    for k, idx in enumerate(groups):
        owner[idx] = k
    if hasattr(problem, "pair_cache"):
        v, e, o = problem.pair_cache
        m = np.stack([np.any(v[:, idx] != 0, axis=1) for idx in groups], axis=1)
        return (
            np.stack([trans.forward(x) for x in v]),
            np.stack([trans.gradient(x) for x in e]),
            np.stack([trans.gradient(x) for x in o]),
            m,
            groups,
            owner,
        )
    for rep in range(budget):
        on = rng.random(len(groups)) < (0.44 if rep % 2 else 0.58)
        direction = on[owner] * rng.choice([-1.0, 1.0], n) * rng.uniform(0.37, 4.88, n)
        d = trans.forward(direction)
        plus = trans.gradient(problem.grad(direction)) - base
        minus = trans.gradient(problem.grad(-direction)) - base
        ys.append(d)
        even.append(0.5 * (plus + minus))
        odd.append(0.5 * (plus - minus))
        mask.append(on)
    return (np.array(ys), np.array(even), np.array(odd), np.array(mask), groups, owner)


def decode(problem, trans, initial, data):
    Y, E, odd_terms, act, groups, owner = data
    n = len(initial)
    records = []
    base = trans.gradient(problem.initial_grad)
    threshold = problem.config.get("pair_match", 0.9975)
    seeds = np.flatnonzero(initial >= 0)
    rev = [[] for _ in range(n)]
    for i in seeds:
        rev[initial[i]].append(i)
    for k, idx in enumerate(groups):
        stat = ~act[:, k]
        X = Y[stat]
        sq = X**2
        sn = np.maximum(1e-80, np.linalg.norm(sq, axis=0))
        xn = np.maximum(1e-80, np.linalg.norm(X, axis=0))
        noise = np.maximum(
            1e-100,
            (abs(base[idx]) + np.max(abs(odd_terms[:, idx]) + abs(E[:, idx]), axis=0)) * 8e-11,
        )
        e = E[stat][:, idx]
        o = odd_terms[stat][:, idx]
        en = np.linalg.norm(e, axis=0)
        on = np.linalg.norm(o, axis=0)
        ra = (e / np.maximum(1e-80, en)).T @ (sq / sn)
        rb = (o / np.maximum(1e-80, on)).T @ (X / xn)
        joint = abs(ra) * np.where((on > noise)[:, None], 0.6 + 0.4 * abs(rb), 1.0)
        pick = joint.argmax(axis=1)
        for j, dst in enumerate(idx):
            if en[j] < noise[j]:
                continue
            src = pick[j]
            score = joint[j, src]
            if score > threshold:
                yi = X[:, src]
                a2 = e[:, j] @ (yi * yi) / max(1e-100, np.sum(yi**4))
                a1 = o[:, j] @ yi / max(1e-100, yi @ yi)
                quality = 1.0 - score + 1.5e-07 * noise[j] / (en[j] + 1e-100)
                records.append((quality, src, dst, a1 / (2 * a2 + 1e-100), a2))
    sources = []
    targets = []
    b = []
    coeff = []
    risk = []
    used = np.zeros(n, bool)
    for er, src, dst, bias, a2 in sorted(records):
        if used[src] or used[dst] or src == dst:
            continue
        used[[src, dst]] = True
        sources.append(src)
        targets.append(dst)
        b.append(bias)
        coeff.append(a2)
        risk.append(er)
    for src in seeds:
        dst = initial[src]
        if src == dst or used[src] or used[dst]:
            continue
        used[[src, dst]] = True
        sources.append(src)
        targets.append(dst)
        b.append(0.0)
        coeff.append(0.0)
        risk.append(1.0)
    return (
        np.array(sources, int),
        np.array(targets, int),
        np.array(b),
        np.array(coeff),
        np.array(risk),
    )


def calibrate(problem, trans, data, src, dst, bias, coeff, risk):
    y, E, odd_terms, act, groups, owner = data
    rng = problem.rng
    n = len(owner)
    missing = np.flatnonzero((abs(coeff) < 1e-100) | (risk > 0.0007))
    base = trans.gradient(problem.initial_grad)
    even = np.zeros(n, bool)
    even[src] = True
    if not len(missing):
        return
    nulls = []
    for ids, mat in trans.widths:
        for idx, r in zip(ids, mat):
            subset = np.isin(idx, dst[missing])
            rows = r[subset] * trans.diagonal[idx][None, :]
            frame = np.linalg.qr(rows.T, mode="complete")[0][:, len(rows) :]
            nulls.append((idx, frame))
    xs = []
    ee = []
    oo = []
    for i in range(problem.config.get("pair_extra", 9)):
        d = np.zeros(n)
        for idx, frame in nulls:
            if frame.size:
                v = frame @ rng.normal(size=frame.shape[1])
                d[idx] = v * 4.7 / np.max(abs(v))
        gp = trans.gradient(problem.grad(d)) - base
        gm = trans.gradient(problem.grad(-d)) - base
        xs.append(trans.forward(d)[src[missing]])
        ee.append(0.5 * (gp[dst[missing]] + gm[dst[missing]]))
        oo.append(0.5 * (gp[dst[missing]] - gm[dst[missing]]))
    x = np.array(xs)
    e = np.array(ee)
    o = np.array(oo)
    a2 = np.sum(e * x * x, axis=0) / np.maximum(1e-100, np.sum(x**4, axis=0))
    a1 = np.sum(o * x, axis=0) / np.maximum(1e-100, np.sum(x * x, axis=0))
    err = np.linalg.norm(e - a2 * x * x, axis=0) / np.maximum(1e-100, np.linalg.norm(e, axis=0))
    keep = err < 0.15
    pos = missing[keep]
    bias[pos] = a1[keep] / (2 * a2[keep] + 1e-100)
    coeff[pos] = a2[keep]
    risk[pos] = err[keep]


def remaining(p, trans, src, dst, b, c, risk):
    n = len(p.origin)
    used = np.zeros(n, bool)
    used[src] = True
    used[dst] = True
    missing = np.flatnonzero(~used)
    if not len(missing):
        return (src, dst, b, c, risk)
    rng = p.rng
    Y = []
    E = []
    odd_terms = []
    M = []
    base = trans.gradient(p.initial_grad)
    groups = [
        (idx, ma * trans.diagonal[idx])
        for ids, mats in trans.widths
        for idx, ma in zip(ids, mats)
        if (~used[idx]).any()
    ]
    for rep in range(p.config.get("rem_codes", 29)):
        mask = rng.random(n) < 0.46
        v = np.zeros(n)
        for idx, rows in groups:
            non = ~mask[idx] & ~used[idx]
            mat = rows[non]
            v0 = rng.uniform(-1.0, 1.0, len(idx))
            fr = np.linalg.qr(mat.T, mode="reduced")[0]
            v0 -= fr @ (fr.T @ v0)
            v[idx] = v0 * (4.6 / max(1e-75, np.max(abs(v0))))
        y = trans.forward(v)
        gp = trans.gradient(p.grad(v)) - base
        gm = trans.gradient(p.grad(-v)) - base
        Y.append(y[missing])
        E.append(0.5 * (gp + gm)[missing])
        odd_terms.append(0.5 * (gp - gm)[missing])
        M.append(mask[missing])
    Y = np.array(Y)
    E = np.array(E)
    odd_terms = np.array(odd_terms)
    M = np.array(M)
    records = []
    for j, target in enumerate(missing):
        use = ~M[:, j]
        x = Y[use]
        e = E[use, j]
        o = odd_terms[use, j]
        x = np.where(M[use], x, 0.0)
        x2 = x * x
        corr = abs(x2.T @ e) / np.maximum(1e-80, np.linalg.norm(x2, axis=0) * np.linalg.norm(e))
        cor1 = abs(x.T @ o) / np.maximum(1e-80, np.linalg.norm(x, axis=0) * np.linalg.norm(o))
        score = corr * (0.72 + 0.28 * cor1)
        a = int(np.argmax(score))
        y = x[:, a]
        aa = y @ y
        power = y * y @ (y * y)
        if missing[a] != target and score[a] > 0.9991 and (power > 1e-30):
            c2 = e @ (y * y) / power
            b0 = o @ y / (2 * c2 * aa + 1e-100)
            records.append((1.0 - score[a], missing[a], target, b0, c2))
    entries = []
    for er, i, j, b0, c2 in sorted(records):
        if not used[i] and (not used[j]):
            entries.append((i, j, b0, c2, er))
            used[[i, j]] = True
    if entries:
        return tuple(
            (
                np.r_[old, np.asarray(val, dtype=old.dtype)]
                for old, val in zip((src, dst, b, c, risk), zip(*entries))
            )
        )
    return (src, dst, b, c, risk)


def factors(diagonal, groups, owner, src, dst, coeff, risk):
    ng = len(groups)
    take = (risk < 0.025) & (abs(coeff) > 1e-160) & np.isfinite(coeff)
    left = owner[src[take]]
    right = owner[dst[take]]
    obs = np.log(abs(coeff[take]) * 0.5)
    d = np.zeros((len(obs), ng))
    ind = np.arange(len(obs))
    d[ind, left] += 2.0
    d[ind, right] += 1.0
    w = np.ones(len(obs))
    sol = np.zeros(ng)
    for _ in range(5):
        gram = d.T @ (d * w[:, None])
        vec = w * obs @ d
        sol = np.linalg.solve(gram + np.eye(ng) * 1e-13, vec)
        res = abs(d @ sol - obs)
        w = 1.0 / np.maximum(1.0, res / max(np.median(res) * 1.85, 2e-11))
    gauge = np.mean(sol[owner] + np.log(diagonal))
    mag = np.exp(np.clip(sol[owner] - gauge, -25.0, 25.0))
    gain = np.exp(np.clip(3 * gauge, -55.0, 55.0))
    return (mag, gain)


def inverse_odd(val):
    z = 0.5 * val
    for _ in range(4):
        z -= (2 * z + 0.3 * np.sin(2 * z - 2.0) - val) / (2.0 + 0.6 * np.cos(2 * z - 2.0))
    return z


def point_from(problem, trans, y, conf, reference):
    out = reference.copy()
    for ids, mats in trans.widths:
        for idx, mat in zip(ids, mats):
            rhs = y[idx]
            weights = conf[idx]
            d = trans.diagonal[idx]
            target = rhs.copy()
            center = reference[idx] * d
            valid = (weights > 0.03) & np.isfinite(rhs) & (abs(rhs) < 3.09 * (abs(mat) @ d))
            rho = np.where(valid, weights, 0.0)
            local = np.clip(rho * (target - mat @ center) @ mat + center, -3.001 * d, 3.001 * d)
            if not np.all(valid) or np.max(abs(mat @ local - rhs) * rho) > 0.01 * np.median(d):
                for _ in range(34):
                    res = target - mat @ local
                    ww = (
                        rho
                        / np.maximum(
                            1.0,
                            abs(res)
                            / (np.median(abs(res[valid])) * 3.0 + 0.075 * np.median(d) + 1e-70),
                        )
                        if valid.any()
                        else rho
                    )
                    local = np.clip(local + res * ww @ mat, -3.001 * d, 3.001 * d)
            out[idx] = local / d
    return out


def probe_centers(p, trans, point, src, dst, ke, ko, gain, conf):
    rng = p.rng
    obs = trans.forward(point)
    gp = trans.gradient(p.grad(point))
    n = len(obs)
    delta = np.zeros(n)
    delta[src] = rng.choice([-1.0, 1.0], len(src)) * rng.uniform(0.5, 1.0, len(src)) / ke
    ds = trans.inverse(delta)
    extent = np.minimum(p.upper - point, point - p.lower)
    for ids, mats in trans.widths:
        local = ds[ids]
        step = np.min(extent[ids] / np.maximum(abs(local), 1e-75), axis=1)
        ds[ids] *= np.minimum(1.0, step * 0.89)[:, None]
    dy = trans.forward(ds)[src] * ke
    good = (abs(dy) > 1e-07) & (conf[src] > 0.03)
    bad = np.where(good, dy, 1.0)
    minus = trans.gradient(p.grad(point - ds))
    plus = trans.gradient(p.grad(point + ds))
    ze = (minus[dst] - plus[dst]) / (8.0 * gain * ko * bad)
    zo = inverse_odd(gp[dst] / (gain * ko) + 2.0 * ze**2)
    force = gp[src] / (gain * ke) - 4.0 * ze * (ze * ze - zo)
    u = ze - 1.0
    v = -ze - 1.0
    right = 0.2 * (u + u**3 / (1.0 + u**4))
    left = -0.2 * (v + v**3 / (1.0 + v**4))
    s = np.where(abs(force - right) < abs(force - left), 1.0, -1.0)
    y = obs.copy()
    y[src] += (s - ze) / ke
    y[dst] += (1.0 - zo) / ko
    weights = np.zeros(n)
    weights[src] = good * conf[src]
    weights[dst] = weights[src]
    return (point_from(p, trans, y, weights, point), s)


def solve(problem, trans, initial, cross):
    from .demix import calibrated_points

    p = problem
    cfg = p.config
    n = len(initial)
    data = inputs(p, trans, cfg.get("pair_samples", 38), initial)
    ys, evens, odds, act, groups, owner = data
    src, dst, b, c, risk = decode(p, trans, initial, data)
    src, dst, b, c, risk = remaining(p, trans, src, dst, b, c, risk)
    calibrate(p, trans, data, src, dst, b, c, risk)
    mag, gain = factors(trans.diagonal, groups, owner, src, dst, c, risk)
    ke = mag[src]
    ko = -np.sign(c) * mag[dst]
    ko = np.where(ko == 0.0, mag[dst], ko)
    yopt = np.zeros(n)
    conf = np.zeros(n)
    conf[src] = np.where(risk < 0.006, 1.0, np.where(risk < 0.08, 0.42, 0.0))
    conf[dst] = conf[src]
    point = p.origin.copy()
    trueb = np.zeros(n)
    trueb[src] = b
    signe = np.ones(len(src))
    y0 = np.zeros(n)
    rev = np.zeros(n, int)
    rev[src] = np.arange(len(src))
    for stage in range(4):
        for active, trial in calibrated_points(trans, src, trueb, np.clip(point, -3.0, 3.0)):
            ids = rev[active]
            g = trans.gradient(p.grad(trial))
            obs = trans.forward(trial)
            ue = ke[ids] * (b[ids] + obs[active])
            z = inverse_odd(g[dst[ids]] / (gain * ko[ids]) + 2.0 * ue**2)
            y0[dst[ids]] = obs[dst[ids]] + (1.0 - z) / ko[ids]
            force = g[active] / (gain * ke[ids]) - 4.0 * ue * (ue**2 - z)
            v1 = ue - 1.0
            v2 = -ue - 1.0
            h1 = 0.2 * (v1 + v1**3 / (1 + v1**4))
            h2 = -0.2 * (v2 + v2**3 / (1 + v2**4))
            signe[ids] = np.where(abs(force - h1) < abs(force - h2), 1.0, -1.0)
        yopt[src] = signe / ke - b
        yopt[dst] = y0[dst]
        point = point_from(p, trans, yopt, conf, point)
        p.value_grad(point)
    for _ in range(4):
        trial, sign = probe_centers(p, trans, point, src, dst, ke, ko, gain, conf)
        f = p.best
        v, _ = p.value_grad(trial)
        if v <= f:
            point = trial
            signe = sign
            yopt = trans.forward(trial)
        else:
            break
    for stage in range(cfg.get("pair_newton", 12)):
        val, g = p.value_grad(point)
        obs = trans.forward(point)
        g = trans.gradient(g)
        se = ke * signe
        uu = se * (obs[src] - yopt[src]) + 1.0
        z = inverse_odd(g[dst] / (gain * ko) + 2.0 * uu**2)
        sig = uu - 1.0
        pred = 4.0 * uu * (uu**2 - z) + 0.2 * (sig + sig**3 / (1.0 + sig**4))
        slope = (
            12.0 * uu**2
            - 4.0 * z
            + 0.2
            + 0.2 * (3.0 * sig**2 - sig**6) / (1.0 + sig**4) ** 2
            - 16.0 * uu**2 / (2.0 + 0.6 * np.cos(2 * z - 2.0))
        )
        move = (g[src] / (gain * se) - pred) / np.maximum(0.31, slope)
        uu += np.clip(move, -0.45, 0.45)
        z = inverse_odd(g[dst] / (gain * ko) + 2.0 * uu**2)
        yopt[src] = obs[src] + (1.0 - uu) / se
        yopt[dst] = obs[dst] + (1.0 - z) / ko
        trial = point_from(p, trans, yopt, conf, point)
        f, _ = p.value_grad(trial)
        if f > val:
            half = point + 0.45 * (trial - point)
            v, _ = p.value_grad(half)
            if v >= val:
                break
            point = half
        else:
            point = trial
    from .chart_polish import polish

    factor = mag.copy()
    factor[src] = ke * signe
    factor[dst] = ko
    return polish(p, trans, factor, src, dst, "quartic", p.best_x, gain)

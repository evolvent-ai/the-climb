"""Constrain the Levy center by intersecting sampled response subspaces."""

from __future__ import annotations

import numpy as np

from .levy_trend import check, frame


def intersection(input_coords, features, cfg):
    count, d = input_coords.shape
    chart = np.column_stack([np.ones(count), input_coords])
    V, T = np.linalg.qr(chart, mode="reduced")
    norm = np.linalg.norm(features, axis=0)
    good = norm > max(np.max(norm) * 2e-11, 1e-80)
    if not good.any():
        return ([], [])
    arrays = []
    rhs = []
    z = features[:, good] / np.maximum(np.max(norm) * 1e-07, norm[good])
    U, s, _ = np.linalg.svd(z, full_matrices=False)
    for tol in (2.5e-07, 7e-09):
        rank = np.sum(s > s[0] * tol)
        rank = min(rank, count - d - 4)
        if rank < 1:
            continue
        sub = U[:, :rank]
        delta = V - sub @ (sub.T @ V)
        _, sv, vec = np.linalg.svd(delta, full_matrices=False)
        take = sv < cfg.get("span_fit", 8e-06)
        if not take.any():
            continue
        coeff = np.linalg.solve(T, vec[take].T).T
        for row in coeff:
            v = row[1:]
            scale = np.linalg.norm(v)
            if scale > 1e-15:
                arrays.append(v / scale)
                rhs.append(-row[0] / scale)
    return (arrays, rhs)


def collect(p, gs, state, index, count, backgrounds):
    n = len(p.origin)
    rng = p.rng
    cfg = p.config
    X = np.zeros((count, n))
    targets = []
    scale = cfg.get("span_excursion", 0.94)
    for k in index:
        g = gs[k]
        x, fr, d = state[k]
        raw = rng.uniform(-1.0, 1.0, (count, len(g)))
        v = raw @ fr.T @ fr
        v = (
            v
            / np.maximum(1e-70, np.max(abs(v) / (4.97 - abs(x)), axis=1))[:, None]
            * (rng.uniform(0.21, 1.0, count) * scale)[:, None]
        )
        X[:, g] = x + v
        targets.append(v @ fr.T)
    hold = np.zeros(n, bool)
    hold[np.concatenate([gs[k] for k in index])] = True
    outputs = []
    base = np.zeros(n)
    for g, ent in zip(gs, state):
        base[g] = ent[0]
    for h in range(backgrounds):
        x = base.copy()
        if h:
            x[~hold] = rng.uniform(-3.9, 3.9, n - hold.sum())
        raw = []
        for v in X:
            x[hold] = v[hold]
            raw.append(p.grad(x))
        outputs.append(np.stack(raw))
    obs = np.stack(outputs)
    new = []
    for m, k in enumerate(index):
        g = gs[k]
        x, fr, d = state[k]
        coords = targets[m]
        y = obs[:, :, g]
        yy = y @ fr.T
        W = y / p.axis[g]
        diff = (W[1:] - W[:1]).transpose(1, 0, 2).reshape(count, -1)
        z = yy.transpose(1, 0, 2).reshape(count, -1)
        z2 = W.transpose(1, 0, 2).reshape(count, -1)
        rows = []
        values = []
        for mode in (diff, z, z2):
            a, b = intersection(coords, mode, cfg)
            rows.extend(a)
            values.extend(b)
        if not rows:
            new.append((x, fr, d))
            continue
        arr = np.stack(rows)
        U, s, v = np.linalg.svd(arr, full_matrices=True)
        rank = np.count_nonzero(s > s[0] * 0.003)
        step = np.array(values) @ U[:, :rank] / s[:rank] @ v[:rank] @ fr
        pt = x + step
        newframe = v[rank:] @ fr
        for j in range(25):
            shift = np.clip(pt, -3.015, 3.015) - pt
            if max(abs(shift)) < 0.001:
                break
            pt += shift @ newframe.T @ newframe
        if np.max(abs(pt)) > 3.135 or np.max(abs(arr @ (fr @ step) - values)) > 0.025:
            new.append((x, fr, d))
            continue
        new.append((pt, newframe, d - rank))
    return new


def solve(p, groups, arrays, targets, best, epoch):
    from .search import descent, hessian_scale

    cfg = p.config
    rng = p.rng
    n = len(best)
    state = [frame(p, g, m, v, best[g]) for g, m, v in zip(groups, arrays, targets)]
    dims = np.array([z[2] for z in state])
    total = sum(dims)
    point = best.copy()
    for g, v in zip(groups, state):
        point[g] = v[0]
    p.value_grad(point)
    if total > cfg.get("span_fraction", 0.105) * n and epoch < 3:
        return (point, False)
    start = p.calls
    for turn in range(cfg.get("span_turns", 2 if epoch >= 2 else 1)):
        ids = np.array([k for k, g in enumerate(groups) if state[k][2] > 0], int)
        if not len(ids):
            break
        rng.shuffle(ids)
        folds = cfg.get("span_folds", 2 if len(ids) > len(groups) * 0.4 else 1)
        for batch in np.array_split(ids, folds):
            if not len(batch):
                continue
            d = max((state[k][2] for k in batch))
            nt = min(cfg.get("span_max", 37), max(12, 7 + d * 4))
            bg = cfg.get("span_bg", 3)
            records = collect(p, groups, state, batch, nt, bg)
            for k, z in zip(batch, records):
                state[k] = z
                point[groups[k]] = z[0]
            p.value_grad(point)
        if p.calls - start > cfg.get("span_budget", 160):
            break
    dist = check(p, point)
    if dist < 0.16 or total < 0.07 * n:
        diag = hessian_scale(p, point, p.axis, 5)
        point = descent(p, point, diag, cfg.get("span_polish", 16))
        dist = check(p, point)
    return (point, dist < cfg.get("sym_stop", 8e-06))

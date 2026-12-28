"""Estimate block scaling and orthogonal rows from paired quartic interactions."""

from __future__ import annotations

import numpy as np

from .demix import Coordinates


def normalize(rows):
    return rows / np.maximum(1e-85, np.linalg.norm(rows, axis=-1, keepdims=True))


def metric(raw, width):
    if len(raw) < 5:
        return (None, None)
    raw = normalize(raw)
    left, right = np.triu_indices(len(raw), 1)
    A = raw[left] * raw[right]
    sc = 1.0 / np.maximum(1e-80, np.linalg.norm(A, axis=0))
    A *= sc
    wt = np.ones(len(A))
    out = None
    for stage in range(7):
        _, s, v = np.linalg.svd(A * wt[:, None], full_matrices=False)
        ratio = v[-1] * sc
        err = abs(A @ v[-1])
        cut = max(2e-14, np.quantile(err, 0.55) * 2.3)
        wt = np.minimum(1.0, cut / np.maximum(err, 1e-85)) ** 0.8
        if ratio.min() * ratio.max() >= 0:
            dv = np.sqrt(abs(ratio))
            dv /= np.median(dv)
            rows = normalize(raw * dv)
            cos = abs(rows @ rows.T - np.eye(len(rows)))
            med = np.median(cos[np.triu_indices(len(rows), 1)])
            if out is None or med < out[0]:
                out = (med, dv.copy(), rows)
    if out is None or out[0] > 0.0001:
        return (None, None)
    _, dv, rows = out
    cos = abs(rows @ rows.T - np.eye(len(rows)))
    good = np.ones(len(rows), bool)
    for _ in range(len(rows)):
        loc = np.flatnonzero(good)
        co = cos[np.ix_(loc, loc)]
        cnt = (co > 0.00025).sum(axis=1)
        if not len(cnt) or cnt.max() == 0:
            break
        worst = np.argmax(
            cnt + np.minimum(0.88, np.sum(np.minimum(co, 0.5), axis=1) / max(1.0, len(loc) * 0.25))
        )
        good[loc[worst]] = False
    return (dv, rows[good][:width])


def build(problem, groups):
    from .coded_edges import recover_edges
    from .demix import recover_basis

    p = problem
    cfg = p.config
    bank = recover_edges(p, groups, "quartic")
    mats = []
    known = []
    bad = []
    diagonal = p.axis.copy()
    inc = [[] for _ in groups]
    out = [[] for _ in groups]
    for src, dst, code, odd, even in bank:
        inc[dst].append(odd)
        out[src].append(even)
    for k, idx in enumerate(groups):
        raw = np.array(inc[k] + out[k]).reshape(-1, len(idx)) / p.axis[idx]
        dv, rows = metric(raw, len(idx))
        if dv is None:
            bad.append(k)
            mats.append(np.eye(len(idx)))
            known.append(0)
            continue
        diagonal[idx] /= dv
        u, s, v = np.linalg.svd(rows, full_matrices=True)
        v[: len(rows)] = u @ v[: len(rows)]
        mats.append(v)
        known.append(len(rows))
    if bad:
        other = recover_basis(p, [groups[k] for k in bad], "quartic")
        lookup = {g[0]: k for k, g in enumerate(groups)}
        for ids, mm in other.widths:
            for idx, ma in zip(ids, mm):
                k = lookup[idx[0]]
                known[k] = len(idx)
                mats[k] = ma
                diagonal[idx] = other.diagonal[idx]
    missing = np.array(list(map(len, groups))) - known
    cen = [p.origin]
    vec = p.rng.uniform(-1.85, 1.85, len(diagonal))
    cen.extend([vec, -vec])
    hs = [np.zeros((d, d)) for d in missing]
    for j in range(max(missing, default=0)):
        d = np.zeros_like(diagonal)
        gains = np.ones(len(groups))
        for k, (idx, mat, free) in enumerate(zip(groups, mats, missing)):
            if free > 1 and j < free:
                v = mat[-free + j] / diagonal[idx]
                gains[k] = cfg.get("edge_eps", 0.0013) / max(0.05, np.max(abs(v)))
                d[idx] = v * gains[k]
        if not d.any():
            continue
        raw = np.stack([(p.grad(c + d) - p.grad(c - d)) * 0.5 for c in cen])
        h = (raw[1] + raw[2] - 2.0 * raw[0]) / diagonal
        for k, (idx, mat, free) in enumerate(zip(groups, mats, missing)):
            if free > 1 and j < free:
                hs[k][:, j] = mat[-free:] @ h[idx] / gains[k]
    for k, free in enumerate(missing):
        if free > 1:
            w, v = np.linalg.eigh((hs[k] + hs[k].T) * 0.5)
            mats[k][-free:] = v.T @ mats[k][-free:]
    trans = Coordinates(groups, mats, diagonal)
    succ = np.full(len(diagonal), -1, int)
    weights = np.zeros(len(diagonal))
    for src, dst, code, odd, even in bank:
        i = groups[src]
        j = groups[dst]
        left = mats[src] @ (even / diagonal[i])
        right = mats[dst] @ (odd / diagonal[j])
        a = np.argmax(abs(left))
        b = np.argmax(abs(right))
        if abs(left[a]) > 0.9995 * np.linalg.norm(left) and abs(right[b]) > 0.9995 * np.linalg.norm(
            right
        ):
            succ[i[a]] = j[b]
    return (trans, succ, weights)

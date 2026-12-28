"""Reuse measured perturbations when updating the rotation-block partition."""

from __future__ import annotations

import numpy as np

from .chirps import Controls
from .spectral_field import nullspace
from .warp_fit import cluster_signatures


def retained(sys, bank):
    return [
        k
        for k, g in enumerate(sys.groups)
        if len(sys.rows[k])
        or (
            len(bank[k]) >= len(g) * 0.4
            and sum((z[3] < 5e-05 for z in bank[k])) >= max(2, len(g) // 5)
        )
    ]


def prepare(sys, bank, pump, x):
    p = sys.problem
    cfg = p.config
    rng = p.rng
    g = sys.groups
    secured = retained(sys, bank)
    free = ~pump.mask.copy()
    free[np.concatenate([g[k] for k in secured])] = False
    if not pump.signed:
        free[pump.ctrl] = False
    pairs = min(len(x) // 2 - 2, cfg.get("replay_pairs", 20))
    nfree = sum(free)
    masks = rng.random((pairs, nfree)) < cfg.get("replay_rate", 0.019)
    cols = np.flatnonzero(free)
    for i, mask in enumerate(masks):
        changed = cols[mask]
        x[2 * i + 1, cols] = x[2 * i, cols]
        x[2 * i + 1, changed] = -np.sign(x[2 * i, changed]) * rng.uniform(2.65, 4.93, len(changed))
    return (cols, masks)


def decode(cols, mask, delta, cfg):
    dims = (24, 32, 40, 48)
    features = np.log(np.maximum(delta, 1e-80))
    low = np.quantile(features, 0.2, axis=0)
    high = np.quantile(features, 0.77, axis=0)
    bits = (features > low * 0.47 + high * 0.53).T
    reliable = high - low > cfg.get("replay_gap", 4.2)
    codes, ids, cnt = np.unique(
        np.packbits(bits, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    nr = np.bincount(ids, weights=reliable.astype(float), minlength=len(codes))
    centers = np.flatnonzero(nr >= cfg.get("replay_vote", 7))
    groups = []
    if not len(centers):
        return groups
    table = np.unpackbits(codes[centers], axis=1)[:, : len(delta)].astype(bool)
    prototypes = table.astype(float)
    oncount = prototypes.sum(axis=1)
    inputs = mask.T.astype(float)
    compat = inputs @ (1.0 - prototypes.T)
    z = np.clip(
        (features.T - (low * 0.47 + high * 0.53)[:, None])
        / np.maximum(0.9, (high - low) * 0.22)[:, None],
        -1.0,
        1.0,
    )
    dist = (len(delta) - z @ (2 * prototypes.T - 1.0)) * 0.5 + compat * 2.25
    best = dist.argmin(axis=1)
    mins = dist[np.arange(len(cols)), best]
    qual = (
        (compat[np.arange(len(cols)), best] < 0.1)
        & (mins < max(2.45, 0.31 * len(delta)))
        & (high - low > 2.1)
    )
    for k, pattern in enumerate(table):
        match = (best == k) & qual
        idx = np.flatnonzero(match)
        if len(idx) not in dims or oncount[k] < 3 or len(delta) - oncount[k] < 2:
            continue
        test = mask[:, idx].any(axis=1)
        nwrong = np.count_nonzero(test != pattern)
        if nwrong <= 1 and nr[centers[k]] >= len(idx) * 0.34:
            groups.append(cols[idx])
    return groups


def regroup(sys, bank, pump, x, y, masks):
    p = sys.problem
    cfg = p.config
    cols, mask = masks
    n = len(p.origin)
    old = sys.groups
    fixed = retained(sys, bank)
    groups = [old[k] for k in fixed]
    rr = [sys.rows[k] for k in fixed]
    bb = [sys.rhs[k] for k in fixed]
    aa = [sys.alphas[k] for k in fixed]
    save = [bank[k] for k in fixed]
    delta = np.linalg.norm(
        y[1 : 2 * len(mask) : 2, :, cols] - y[: 2 * len(mask) : 2, :, cols], axis=1
    )
    found = decode(cols, mask, delta, cfg) if len(cols) > 0 else []
    groups.extend(found)
    used = np.zeros(n, bool)
    used[np.concatenate(groups)] = True
    remaining = np.flatnonzero(~used)
    if len(remaining):
        if len(remaining) > 48 and hasattr(p, "warp_features"):
            rest = [remaining[t] for t in cluster_signatures(p.warp_features[remaining])]
        else:
            rest = [g[~used[g]] for g in old if (~used[g]).any()]
        groups.extend(rest)
    extra = len(groups) - len(rr)
    rr.extend(([] for _ in range(extra)))
    bb.extend(([] for _ in range(extra)))
    aa.extend(([] for _ in range(extra)))
    save.extend(([] for _ in range(extra)))
    new = Controls(p, groups, rr, bb, aa)
    frames = []
    active = []
    pump_mask = np.zeros(n, bool)
    if not pump.signed:
        pump_mask[pump.ctrl] = True
    for k, g in enumerate(groups):
        mat = [z[0] for z in save[k] if z[3] < cfg.get("tap_frozen", 8e-06)]
        frames.append(nullspace(mat, len(g)))
        active.append(np.mean(pump.mask[g]) < 0.2 and (not pump_mask[g].any()))
    return (new, save, frames, np.array(active))


def extend_controls(sys, bank):
    rr = list(sys.rows)
    bb = list(sys.rhs)
    aa = list(sys.alphas)
    changed = False
    for k, idx in enumerate(sys.groups):
        if len(rr[k]) or not bank[k]:
            continue
        best = min(bank[k], key=lambda z: (z[3] + 1e-11) / (z[2] + 0.015))
        if best[3] > sys.problem.config.get("promote_cut", 3e-08) or best[2] < 0.0007:
            continue
        row, b, a, _ = best
        rr[k] = [row]
        bb[k] = [b]
        aa[k] = [a]
        changed = True
    return Controls(sys.problem, sys.groups, rr, bb, aa) if changed else sys

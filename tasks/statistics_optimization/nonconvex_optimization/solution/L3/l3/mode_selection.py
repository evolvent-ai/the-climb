"""Rank projected gradient modes on a held-out subset of this call's probes."""

from __future__ import annotations

import numpy as np


def select(noise, signal, ids, options, cfg, original):
    """Use a second reproducible split of the current samples to compare noise floors."""
    sets = []
    base = cfg.get("rn_floor", 8e-12)
    ns = cfg.get("rn_sensors", 3)
    rng = np.random.default_rng(3751)
    perm = rng.permutation(len(noise))
    valid = perm[: max(15, len(noise) // 5)]
    train = perm[len(valid) :]
    sig = signal - signal.mean(axis=0)
    lev = np.sqrt(np.mean(noise**2, axis=0)) + np.sqrt(np.mean(sig**2, axis=0)) * 0.004 + 1e-75
    for mult in cfg.get("pool_floors", [0.05, 5.0, 190.0]):
        found = original(
            noise,
            signal,
            ids,
            options,
            dict(cfg, rn_floor=base * mult, rn_sensors=cfg.get("pool_modes", 8)),
        )
        sets.extend((z[0] for z in found))
    if len(sets) < 2:
        return original(noise, signal, ids, options, cfg)
    vec = np.stack(sets).T
    z = sig @ vec
    norm = np.sqrt(np.mean(z * z, axis=0))
    vec /= np.maximum(1e-80, norm)
    z /= np.maximum(1e-80, norm)
    u, s, v = np.linalg.svd(z, full_matrices=False)
    keep = s > s[0] * cfg.get("pool_cut", 0.012)
    W = vec @ (v[keep].T / s[keep]) * np.sqrt(len(z))
    V = noise @ W
    bias = cfg.get("pool_ridge", 1e-11)
    ridge = bias * (lev[:, None] * W)
    G = V[train].T @ V[train] / len(train) + ridge.T @ ridge
    ev, d = np.linalg.eigh(G)
    cand = np.column_stack((W @ d[:, : min(len(d), ns + 4)], vec))
    val = sig @ cand
    norm = np.linalg.norm(val, axis=0) / np.sqrt(len(val))
    val /= np.maximum(1e-80, norm)
    cand /= np.maximum(1e-80, norm)
    err = np.sqrt(
        np.mean((noise[valid] @ cand) ** 2, axis=0)
        + np.sum((bias * lev[:, None] * cand) ** 2, axis=0)
    )
    rs = []
    patterns = []
    for i in np.argsort(err):
        c = val[:, i].copy() / np.sqrt(len(val))
        if patterns:
            c -= np.stack(patterns).T @ (np.stack(patterns) @ c)
        sn = np.linalg.norm(c)
        if sn < 0.28:
            continue
        patterns.append(c / sn)
        w = cand[:, i] / max(1e-85, max(abs(cand[:, i])))
        rs.append((w, err[i], 1.0))
        if len(rs) >= ns:
            break
    return rs

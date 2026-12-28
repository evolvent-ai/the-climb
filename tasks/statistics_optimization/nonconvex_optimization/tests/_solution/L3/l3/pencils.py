"""Construct candidate orthogonal directions from matrix pencils."""

from __future__ import annotations

import numpy as np


def complete(upper, cross, rng, cfg):
    num, rank, dim = cross.shape
    left = []
    rhs = []
    for i in range(num):
        for j in range(i):
            a = np.zeros((rank, num * dim))
            a[:, j * dim : (j + 1) * dim] = cross[i]
            a[:, i * dim : (i + 1) * dim] = -cross[j]
            left.append(a)
            rhs.append(upper[j] @ cross[i] - upper[i] @ cross[j])
    a = np.vstack(left)
    b = np.vstack(rhs)
    weights = np.maximum(np.linalg.norm(a, axis=1), np.linalg.norm(a) * 2e-09 + 1e-85)
    u, s, v = np.linalg.svd(a / weights[:, None], full_matrices=a.shape[0] < a.shape[1])
    keep = np.sum(s > s[0] * cfg.get("pencil_rcond", 4e-08))
    z = v[:keep].T @ (u[:, :keep].T @ (b / weights[:, None]) / s[:keep, None])
    null = v[keep:].T
    mis = null.shape[1]
    if mis and dim > 1 and (mis * dim <= cfg.get("pencil_null", 230)):
        left_index, r = np.triu_indices(dim, 1)
        rows = []
        rhs = []
        for j in range(num):
            n = null[j * dim : (j + 1) * dim]
            c = z[j * dim : (j + 1) * dim]
            M = np.zeros((len(left_index), mis, dim))
            ind = np.arange(len(left_index))
            M[ind, :, r] = n[left_index]
            M[ind, :, left_index] -= n[r]
            rows.append(M.reshape(len(left_index), -1))
            rhs.append(c[r, left_index] - c[left_index, r])
        if len(left_index):
            z += null @ np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=5e-08)[
                0
            ].reshape(mis, dim)
    z = z.reshape(num, dim, dim)
    return 0.5 * (z + z.transpose(0, 2, 1))


def candidates(data, rng, cfg):
    t, k, d = data.shape
    if d <= 1:
        return [np.eye(d)]
    flat = data.transpose(1, 0, 2).reshape(k, -1)
    sc = np.maximum(1e-85, np.linalg.norm(flat, axis=1))
    u, s, _ = np.linalg.svd(flat / sc[:, None], full_matrices=False)
    floor = cfg.get("pencil_floor", 2e-06)
    n = min(6, np.count_nonzero(s > s[0] * floor))
    if n < 3:
        return []
    waves = np.einsum("ks,tsd->ktd", u[:, :n].T / (sc[None, :] * s[:n, None] ** 0.76), data)
    waves -= 0.98 * np.mean(waves, axis=1, keepdims=True)
    axes = []
    reps = cfg.get("pencil_tries", 3)
    options = [np.eye(n)] + [np.linalg.qr(rng.normal(size=(n, n)))[0] for _ in range(reps - 1)]
    for mix in options:
        y = np.einsum("ij,jtd->itd", mix, waves)
        u, s, v = np.linalg.svd(y[0], full_matrices=t < d)
        rank = int(np.sum(s > s[0] * floor))
        if rank < max(2, d / (n - 1)):
            continue
        obs = u[:, :rank].T @ y[1:] @ v.T / s[:rank, None]
        aa = obs[:, :, :rank]
        aa = 0.5 * (aa + aa.transpose(0, 2, 1))
        m = d - rank
        if m:
            b = obs[:, :, rank:]
            zz = complete(aa, b, rng, cfg)
            op = np.concatenate(
                [
                    np.concatenate([aa, b], axis=2),
                    np.concatenate([b.transpose(0, 2, 1), zz], axis=2),
                ],
                axis=1,
            )
        else:
            op = aa
        op /= np.maximum(1e-85, np.linalg.norm(op, axis=(1, 2)))[:, None, None]
        weights = rng.normal(size=n - 1)
        w, vec = np.linalg.eigh(np.einsum("k,kij->ij", weights, op))
        axes.append(vec.T @ v)
    return axes

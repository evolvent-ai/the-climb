"""Separate cross-block quartic couplings using randomized low-rank codes."""

from __future__ import annotations

import numpy as np


def collect(problem, groups, family):
    cfg = problem.config
    rng = problem.rng
    ng = len(groups)
    dim = len(problem.origin)
    channels = cfg.get("code_width", 6 if ng < 32 else 4)
    tests = cfg.get("code_length", 127 if ng < 32 else 112 if family == "rosen" else 90)
    fraction = cfg.get("code_rate", 0.36 if ng < 32 else 0.29)
    active = np.zeros((tests, ng), bool)
    for k in range(ng):
        active[rng.permutation(tests)[: round(fraction * tests)], k] = True
    code = rng.standard_normal((ng, tests, channels)) * active.T[:, :, None]
    sources = []
    directions = np.zeros((tests, dim))
    for k, idx in enumerate(groups):
        denom = np.maximum(
            0.012, problem.axis[idx] / max(1e-70, np.median(problem.axis[idx]))
        ) ** cfg.get("code_white", 0.39)
        src = rng.standard_normal((channels, len(idx))) / denom
        raw = code[k] @ src
        gain = 4.45 / np.maximum(1e-70, np.max(abs(raw), axis=1))
        gain[~active[:, k]] = 0.0
        code[k] *= gain[:, None]
        sources.append(src)
        directions[:, idx] = code[k] @ src
    base = problem.initial_grad
    even = []
    odd = []
    for d in directions:
        gp = problem.grad(d)
        gm = problem.grad(-d)
        even.append(gp - base + (gm - base))
        odd.append(gp - gm)
    problem.pair_cache = (directions, np.stack(even) * 0.5, np.stack(odd) * 0.5)
    return (code, sources, active, np.stack(even) / problem.axis, np.stack(odd) / problem.axis)


def signatures(basis, samples, coords, rng):
    channels = samples.shape[1]
    length = len(basis)
    up = np.triu_indices(channels)
    arr = np.zeros((length, channels, channels))
    arr[:, up[0], up[1]] = basis
    arr[:, up[1], up[0]] = basis
    arr[:, np.arange(channels), np.arange(channels)] *= 2.0
    vr = np.linalg.svd(arr.reshape(-1, channels), full_matrices=False)[2][:length]
    mats = vr @ arr @ vr.T
    results = []
    if length == 1:
        results = [vr[0]]
    else:
        best = -1.0
        main = None
        for _ in range(6):
            first = np.einsum("i,ijk->jk", rng.standard_normal(length), mats)
            second = np.einsum("i,ijk->jk", rng.standard_normal(length), mats)
            e, vec = np.linalg.eig(first @ np.linalg.pinv(second, rcond=1e-14))
            scale = abs(e)[:, None] + abs(e) + 0.2
            gap = abs(e[:, None] - e) / scale + np.eye(length)
            quality = np.min(gap) / max(1.0, np.linalg.cond(second)) ** 0.45
            if np.max(abs(e.imag)) < 0.0001 and quality > best:
                main = vec.real.T @ vr
                best = quality
        if main is None:
            return []
        results = list(main)
    for j, row in enumerate(results):
        row = row / max(1e-85, np.linalg.norm(row))
        for _ in range(2):
            t = samples @ row
            v = t * t
            res = v - coords @ (coords.T @ v)
            dv = 2 * t[:, None] * samples
            dv -= coords @ (coords.T @ dv)
            delta = -np.linalg.lstsq(np.vstack([dv, row]), np.r_[res, 0.0], rcond=1e-10)[0]
            row += delta
            row /= max(1e-80, np.linalg.norm(row))
        results[j] = row
    return results


def recover_edges(problem, groups, family):
    cfg = problem.config
    rng = problem.rng
    code, sources, active, even, odd = collect(problem, groups, family)
    ng, times, ch = code.shape
    up = np.triu_indices(ch)
    sq = code[:, :, up[0]] * code[:, :, up[1]]
    bank = []
    for k, idx in enumerate(groups):
        mask = ~active[:, k]
        y = even[mask][:, idx]
        u, s, v = np.linalg.svd(y, full_matrices=False)
        rank = sum(
            s
            > max(
                s[0] * cfg.get("code_floor", 2e-10),
                2e-13 * np.linalg.norm(problem.initial_grad[idx] / problem.axis[idx]) + 1e-90,
            )
        )
        U = u[:, :rank]
        z = sq[:, mask, :]
        left, ss, vr = np.linalg.svd(z, full_matrices=False)
        cross = left.transpose(0, 2, 1) @ U
        valid = ss > ss[:, 0, None] * 1e-11 + 1e-80
        cross *= valid[:, :, None]
        eig, vec = np.linalg.eigh(cross @ cross.transpose(0, 2, 1))
        co = np.sum(eig > 1.0 - cfg.get("intersection", 4e-11), axis=1)
        current = []
        for src in np.flatnonzero((co > 0) & (co <= ch) & (np.arange(ng) != k)):
            count = co[src]
            coef = (
                vec[src, :, -count:].T / np.maximum(ss[src], ss[src, 0] * 1e-11 + 1e-80) @ vr[src]
            )
            vv = signatures(coef, code[src, mask], U, rng)
            for row in vv:
                current.append([src, k, row, None, None])
        if current:
            X = np.stack([(code[i, mask] @ z) ** 2 for i, _, z, _, _ in current], axis=1)
            fit = np.linalg.lstsq(X, y, rcond=1e-11)[0] * problem.axis[idx]
            for ent, row in zip(current, fit):
                ent[3] = row / max(1e-80, np.linalg.norm(row))
        bank.extend(current)
    for k, idx in enumerate(groups):
        mask = ~active[:, k]
        ins = [e for e in bank if e[1] == k]
        outs = [e for e in bank if e[0] == k]
        if not outs:
            continue
        signals = [code[e[0], mask] @ e[2] for e in ins] + [
            code[e[1], mask] @ (sources[e[1]] @ e[3]) for e in outs
        ]
        X = np.stack(signals, axis=1)
        sc = np.linalg.norm(X, axis=0) + 1e-85
        fit = np.linalg.lstsq(X / sc, odd[mask][:, idx], rcond=1e-11)[0] * problem.axis[idx]
        for ent, row in zip(outs, fit[len(ins) :]):
            ent[4] = row / max(1e-80, np.linalg.norm(row))
    return bank

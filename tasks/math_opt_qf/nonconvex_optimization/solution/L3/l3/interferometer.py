"""Separate variation shared across gradient traces from local warp responses."""

from __future__ import annotations

import numpy as np

from .harmonics import fitting, phase_axes
from .sensorbank import windows
from .spectral_field import nullspace


def whiten_features(array, training, limit, power):
    x = array[training].reshape(-1, array.shape[-1])
    _, s, v = np.linalg.svd(x, full_matrices=False)
    rank = max(1, min(limit, np.sum(s > s[0] * 1.5e-05)))
    vec = v[:rank].T / (np.maximum(1e-75, s[:rank]) ** power * max(s[0], 1e-75) ** (1.0 - power))
    return array @ vec


def transmission(sys, line, Y, nt, labels, fold):
    cfg = sys.problem.config
    groups = sys.groups
    count = len(Y)
    extra = np.arange(len(fold)) + nt
    active = {line.source, line.pump}
    lag = min(cfg.get("bank_lag", 2), (Y.shape[1] - 3) // 2)
    times = np.arange(lag, Y.shape[1] - lag)
    views = len(times)
    train = np.arange(nt)
    whole = []
    known = []
    kx = []

    def delayed(arr):
        return np.concatenate([arr[:, times + j] for j in range(-lag, lag + 1)], axis=2)

    for k, idx in enumerate(groups):
        raw = Y[:, :, idx]
        rows = np.array(sys.rows[k]).reshape(-1, len(idx))
        base = raw
        if k in active:
            if len(rows):
                base = raw - raw @ rows.T @ rows
            if k == line.source:
                frame = nullspace(rows, len(idx))
                base = raw @ frame.T
        if len(rows) and k not in active:
            local = delayed(whiten_features(raw @ rows.T, train, 8, 0.71))
            known.append(local)
            kx.append(local)
        else:
            kx.append(None)
        feat = delayed(
            whiten_features(base, train, cfg.get("bank_rank", 15), cfg.get("bank_white", 0.74))
        )
        whole.append(feat)
        if k in active:
            known.append(feat)
    pred = np.zeros((count, views, Y.shape[2]))
    basefeat = np.concatenate(known, axis=2) if known else np.zeros((count, views, 0))
    hold = cfg.get("crossval", 5)
    valid = np.arange(min(hold, nt // 4))
    train0 = np.setdiff1d(train, valid)
    for j in np.unique(fold):
        ref = [k for k in range(len(groups)) if k not in active and labels[k] == j]
        Z = np.concatenate([basefeat] + [whole[k] for k in ref], axis=2)
        z = Z.reshape(count * views, -1)
        test = extra[fold == j]
        targ = np.r_[valid, test]
        outputs = Y[:, times]
        ids = (train0[:, None] * views + np.arange(views)).ravel()
        testids = (targ[:, None] * views + np.arange(views)).ravel()
        D = z[ids]
        Q = z[testids]
        gram = D @ D.T
        sv, u = np.linalg.eigh(gram)
        tol = cfg.get("bank_regular", 2e-07)
        K = Q @ D.T @ u / np.maximum(sv + sv[-1] * tol * tol, sv[-1] * 1.5e-15 + 1e-100) @ u.T
        for k, idx in enumerate(groups):
            if k in active or k in ref:
                continue
            target = outputs[train0][:, :, idx].reshape(len(ids), -1)
            local = kx[k]
            if local is None:
                est = K @ target
            else:
                fr = local.reshape(count * views, -1)
                coeff = np.linalg.lstsq(fr[ids], target, rcond=cfg.get("local_cut", 8e-06))[0]
                est = fr[testids] @ coeff + K @ (target - fr[ids] @ coeff)
            pred[np.ix_(targ, np.arange(views), idx)] = est.reshape(len(targ), views, -1)
    return (Y[:, times], pred, valid)


def temporal_axes(data, rng, cfg):
    count, taps, dim = data.shape
    sc = np.sqrt(np.mean(data**2, axis=(1, 2)))
    data = data / np.maximum(np.median(sc) * 0.2 + 1e-85, sc)[:, None, None] ** 0.7
    cov = np.einsum("sti,sui->tu", data, data)
    s, v = np.linalg.eigh(cov)
    keep = s > max(1e-90, s[-1] * cfg.get("beam_rcond", 2e-14))
    white = v[:, keep] / np.sqrt(s[keep])
    data = white.T @ data
    t = data.shape[1]
    if t < 1:
        return []
    seeds = []
    grid = np.arange(taps)
    for j in np.linspace(0.11, np.pi - 0.045, min(24, 2 * taps)):
        h = np.cos((grid - 0.5 * (taps - 1)) * j) * np.hanning(taps)
        p = np.linalg.lstsq(white, h, rcond=1e-13)[0] @ data
        _, _, vr = np.linalg.svd(p, full_matrices=False)
        seeds.append(vr[0])
    for j in range(t):
        _, _, vr = np.linalg.svd(data[:, j, :], full_matrices=False)
        seeds.append(vr[0])
    dirs = np.vstack(seeds + [np.eye(dim)])
    keepmax = cfg.get("beam_count", 6)
    for step in range(cfg.get("beam_steps", 6)):
        projected = np.einsum("stj,qj->qst", data, dirs, optimize=True)
        eig, vec = np.linalg.eigh(projected.transpose(0, 2, 1) @ projected)
        coef = vec[:, :, -1]
        out = np.einsum("stj,qt->qsj", data, coef, optimize=True)
        _, _, vr = np.linalg.svd(out, full_matrices=False)
        dirs = vr[:, 0]
        risk = np.sqrt(np.maximum(0, 1.0 - np.minimum(1.0, eig[:, -1])))
        if step == 2:
            pick = []
            for it in np.argsort(risk):
                if not pick or np.max(abs(dirs[pick] @ dirs[it])) < 0.995:
                    pick.append(it)
                if len(pick) >= max(6, keepmax * 2):
                    break
            dirs = dirs[pick]
    pick = []
    for it in np.argsort(risk):
        if not pick or np.max(abs(dirs[pick] @ dirs[it])) < 0.972:
            pick.append(it)
        if len(pick) >= keepmax:
            break
    return list(zip(coef[pick] @ white.T, dirs[pick], risk[pick]))


def filtered_fields(sys, line, Y, P, valid, nt, labels, fold):
    cfg = sys.problem.config
    groups = sys.groups
    rng = sys.problem.rng
    active = {line.source, line.pump}
    fields = []
    predsteps = P.shape[1]
    lag = (Y.shape[1] - predsteps) // 2
    steps = Y.shape[1]
    taps = max(3, steps - cfg.get("beam_tail", 3))
    for k, idx in enumerate(groups):
        pack = []
        fields.append(pack)
        if k in active or np.all(labels[k] == fold):
            continue
        mask = np.r_[np.ones(nt, bool), labels[k] == fold]
        raw = windows(Y[:, :, idx], taps)
        static = raw[mask].reshape(-1, taps, len(idx))
        mats = temporal_axes(static, rng, cfg)
        rows = np.array(sys.rows[k]).reshape(-1, len(idx))
        ref = Y[:, lag : lag + predsteps, idx]
        target = P[:, :, idx].copy()
        target[mask] = ref[mask]
        use = ~mask[nt:]
        for fil, vec, q in mats:
            data = np.einsum("t,mwtj->mwj", fil, raw, optimize=True)
            scalar = data @ vec
            load = data[nt:]
            weight = None
            if len(rows):
                ks = vec @ rows.T
                ss = ks @ ks
                if ss > 2e-07:
                    weight = load @ rows.T @ ks / ss
            if weight is not None:
                eng = np.sum(weight**2, axis=1)
                out = np.einsum("mw,mwj->mj", weight, load) / np.maximum(1e-90, eng[:, None])
                amp = np.sqrt(eng) / max(1e-80, np.sqrt(np.mean(scalar[mask] ** 2) * load.shape[1]))
                noise = np.sqrt(
                    np.sum((load - out[:, None, :] * weight[:, :, None]) ** 2, axis=(1, 2))
                    / np.maximum(1e-85, np.sum(load**2, axis=(1, 2)))
                )
                risk = np.quantile(noise[use], 0.65) + q / np.sqrt(ss + 1e-20)
                pack.append((out, vec, risk, amp / (1.0 + noise / max(0.0001, 4 * q))))
        xtrain = ref[mask].reshape(-1, len(idx))
        _, sv, vr = np.linalg.svd(xtrain, full_matrices=False)
        emp = vr[: min(len(vr), cfg.get("bank_components", 5))]
        trg = target[nt:]
        orig = ref[nt:]
        normal = np.linalg.norm(trg, axis=(1, 2))
        rel = np.median(normal[use]) + 1e-75
        tn = trg / np.maximum(0.04 * rel, normal)[:, None, None]
        tx = orig / np.maximum(0.04 * rel, normal)[:, None, None]
        for rank in cfg.get("transfer_ranks", [2, 4, 6]):
            rank = min(rank, len(emp), predsteps)
            basis = emp[:rank]
            sub = tn @ basis.T
            u, s, v = np.linalg.svd(sub, full_matrices=False)
            cond = s[:, -1] / np.maximum(s[:, 0], 1e-80)
            floor = cfg.get("transfer_floor", 0.0004)
            inv = v.transpose(0, 2, 1) @ (
                u.transpose(0, 2, 1) / np.maximum(s, s[:, 0, None] * floor + 1e-70)[:, :, None]
            )
            images = inv @ tx
            for j in range(min(2, rank)):
                load = images[:, j]
                h = basis[j]
                coeff = inv[:, j, :]
                noise = np.linalg.norm((coeff[:, None, :] @ tn)[:, 0] - h, axis=1)
                eng = 1.0 / np.maximum(1e-75, np.linalg.norm(coeff, axis=1))
                bend = np.quantile(noise[use], 0.55)
                risk = (
                    bend + 0.0003 + np.quantile(1.0 / np.maximum(1e-10, cond[use]), 0.6) * 0.00012
                )
                qual = eng / np.quantile(eng[use], 0.7) / (1.0 + noise / (0.008 + bend))
                pack.append((load, h, risk, qual))
    return fields


def estimate(sys, X, fieldsets, labels, fold):
    cfg = sys.problem.config
    result = []
    for k, idx in enumerate(sys.groups):
        parts = [item for pack in fieldsets for item in pack[k]]
        rows = np.array(sys.rows[k]).reshape(-1, len(idx))
        free = nullspace(rows, len(idx))
        var = labels[k] != fold
        pool = []
        pairs = []
        for j, (a, u, risk, quality) in enumerate(parts):
            for jj, (b, v, risk2, q2) in enumerate(parts[:j]):
                cos = abs(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-80)
                value = (risk + 2e-05) * (risk2 + 2e-05) / max(0.0001, 1 - cos) ** 2
                pairs.append((value, j, jj))
        for loss, j, jj in sorted(pairs)[: cfg.get("bank_pairs", 3)]:
            real_part, _, s, w = parts[j]
            v, _, t, q = parts[jj]
            amp = np.sqrt(np.maximum(1e-08, np.minimum(1.0, q[var]) * np.minimum(1.0, w[var])))
            order = np.argsort(amp)
            skip = max(0, min(sum(var) - len(free) - 4, round(0.18 * sum(var))))
            ids = order[skip:]
            x = X[var][:, idx] @ free.T
            z = real_part[var] @ free.T + 1j * (v[var] @ free.T)
            axes = phase_axes(z * np.maximum(0.001, amp)[:, None], False)
            vec, b, a, err = fitting(axes, x[ids], z[ids], cfg.get("bank_fit", 10))
            for rr, cc, aa, ee in zip(vec, b, a, err):
                if ee < 0.75 and abs(cc) < 9.0:
                    pool.append((rr @ free, cc, aa, ee))
        kept = []
        for item in sorted(pool, key=lambda z: z[-1]):
            if not kept or np.max(abs(np.stack([ent[0] for ent in kept]) @ item[0])) < 0.19:
                kept.append(item)
        result.append(kept)
    return result

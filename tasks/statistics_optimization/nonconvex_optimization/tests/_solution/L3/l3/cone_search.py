"""Check linearity in directions that remain on the negative side of a warp."""

from __future__ import annotations

import numpy as np


def sparse_test(sys, k, center, trials=3):
    p = sys.problem
    cfg = p.config
    rng = p.rng
    idx = sys.groups[k]
    pt = p.origin.copy()
    pt[idx] = center
    g0 = p.grad(pt)
    room = 4.98 - abs(center)
    eligible = np.flatnonzero(room > 0.19)
    if len(eligible) < 3:
        return (False, 1.0)
    strength = (abs(g0[idx]) + np.median(abs(g0[idx])) * 0.018 + 1e-75) ** 0.43
    order = eligible[np.argsort(-strength[eligible] * rng.uniform(0.16, 1.7, len(eligible)))]
    order = order[: min(6, len(order))]
    v = rng.choice([-1.0, 1.0], len(order)) * np.minimum(
        room[order], rng.uniform(0.48, 1.18, len(order))
    )
    known = {}
    scores = []
    rel = []
    for left_index, r in ((0, 1), (0, 2), (1, 2), (0, 3), (2, 3), (1, 4)):
        if max(left_index, r) >= len(order):
            continue
        for j in (left_index, r):
            if j not in known:
                trial = pt.copy()
                trial[idx[order[j]]] += v[j]
                known[j] = p.grad(trial) - g0
        trial = pt.copy()
        trial[idx[order[left_index]]] += v[left_index]
        trial[idx[order[r]]] += v[r]
        obs = p.grad(trial)
        mix = obs - g0 - (known[left_index] + known[r])
        amp = abs(obs) + abs(g0) + abs(known[left_index]) + abs(known[r])
        scale = amp[idx] + 0.004 * np.median(amp[idx]) + 1e-80
        ratio = np.sort(abs(mix[idx]) / scale)
        s = np.quantile(ratio, 0.6)
        scores.append(s)
        rel.append(
            np.linalg.norm(mix / np.maximum(amp, np.median(amp) * 0.002 + 1e-80)) / np.sqrt(len(pt))
        )
        tol = cfg.get("pure_sparse_tol", 2.8e-11)
        if len(scores) == 1 and s > cfg.get("pure_quick", 0.00022):
            return (False, s)
        if len(scores) >= 2 and np.sum(np.array(scores) < tol) >= 2:
            return (True, max(sorted(scores)[:2]))
        if len(scores) >= trials or (len(scores) >= 2 and min(scores) > tol * 250.0):
            break
    return (False, float(np.quantile(scores, 0.32)))


def seek(sys, bank, limit, avoid=()):
    from .levy_model import anchor
    from .spectral_field import nullspace

    p = sys.problem
    cfg = p.config
    rng = p.rng
    gs = sys.groups
    quality = [
        sum((max(0.0, 1.0 - 2.9 * e[3]) ** 1.5 for e in entries)) / len(g)
        if k not in avoid and entries
        else -1.0
        for k, (entries, g) in enumerate(zip(bank, gs))
    ]
    order = [
        k for k in np.argsort(-np.array(quality))[:5] if quality[k] > cfg.get("pure_min", 0.29)
    ]
    start = p.calls
    history = {k: [] for k in order}
    for turn in range(70):
        if not order:
            break
        if turn < len(order):
            k = order[turn]
        else:
            merit = np.array(
                [
                    quality[j] ** 3
                    / (1.0 + 0.21 * len(history[j]))
                    * (
                        1.0
                        + max(
                            0.0,
                            -np.log10(max(1e-15, min([q for q, _ in history[j]], default=0.08)))
                            - 3.0,
                        )
                        * 0.12
                    )
                    for j in order
                ]
            )
            k = rng.choice(order, p=merit / merit.sum())
        g = gs[k]
        entries = bank[k]
        age = len(history[k])
        radius = rng.uniform(0.64, 1.5) if age else 0.98
        pt = anchor(entries, rng, 0.0, radius)
        w = len(g)
        if age:
            mat = np.stack([z[0] for z in entries])
            q = np.array([z[3] for z in entries])
            cut = np.array([z[1] for z in entries])
            sel = q < np.quantile(q, rng.uniform(0.55, 1.0)) if age % 3 else np.ones(len(q), bool)
            fr = nullspace(mat[sel], w)
            direction = rng.normal(size=len(fr)) @ fr if len(fr) else np.zeros(w)
            if np.linalg.norm(direction) > 1e-07:
                direction *= rng.uniform(1.5, 4.5) / max(np.sqrt(np.mean(direction**2)), 1e-08)
                pt += direction
            if age >= 3 and age % 4 == 3:
                score, near = min(history[k], key=lambda v: v[0])
                pt = 0.56 * near + 0.44 * pt
            if np.any(sel):
                m = mat[sel]
                b = cut[sel] - radius
                for _ in range(44):
                    pt = np.clip(pt + np.minimum(0.0, b - m @ pt) @ m, -4.63, 4.63)
            else:
                pt = np.clip(pt, -4.63, 4.63)
        if p.calls - start + 5 > limit:
            break
        ok, score = sparse_test(sys, k, pt)
        history[k].append((score, pt))
        if ok:
            return (k, pt)
    return None

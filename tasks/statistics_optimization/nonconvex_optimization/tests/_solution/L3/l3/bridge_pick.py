"""Choose a pair of perturbations with strong mixed gradient differences."""

from __future__ import annotations

import numpy as np

from .levy_model import Bridge
from .spectral_field import nullspace


def pick(sys, source, bank, shape, tries, hard):
    p = sys.problem
    cfg = p.config
    rng = p.rng
    k, at = source
    gs = sys.groups
    idx = gs[k]
    w = len(idx)
    n = len(p.origin)
    trust = cfg.get("bp_trust", 1.5e-05)
    fr = [nullspace([e[0] for e in b if e[3] < trust], len(g)) for g, b in zip(gs, bank)]
    needs = np.array([len(r) / len(g) for r, g in zip(fr, gs)])
    needs = np.maximum(0.07, needs) ** 0.72 if hard else np.ones(len(gs))
    needs[k] = 0.0
    bg = p.origin.copy()
    room = 4.985 - abs(at)
    suggest = []
    for _ in range(cfg.get("bp_pilot", 4)):
        center = rng.uniform(-1.65, 1.65, n)
        center[idx] = at
        suggest.append(abs(p.grad(center)[idx]))
    wp = np.median(suggest, axis=0)
    avail = np.flatnonzero(room > 0.28)
    trusted = [e for e in bank[k] if e[3] < 0.04 and e[1] - e[0] @ at > 0.041]
    top = None
    used = set()
    nodes = np.array([-1.0, -0.22, 0.39, 1.0])
    proj = np.linalg.qr(np.polynomial.polynomial.polyvander(nodes, 2), mode="complete")[0][:, -1]
    for it in range(tries):
        if len(avail) < 2:
            break
        rank = avail[
            np.argsort(
                -((wp[avail] + np.median(wp) * 0.006) ** rng.uniform(0.15, 0.65))
                * rng.uniform(0.12, 1.5, len(avail))
                * np.minimum(1.0, room[avail])
            )
        ]
        pair = tuple(sorted(rank[:2]))
        if pair in used and len(rank) > 3:
            pair = tuple(sorted(rank[[0, 2]]))
        used.add(pair)
        moves = []
        for col in pair:
            d = np.zeros(w)
            d[col] = (
                min(room[col], cfg.get("bp_radius", 1.23))
                * rng.uniform(0.7, 1.0)
                * rng.choice([-1.0, 1.0])
            )
            moves.append(d)
        a, b = moves
        if trusted:
            rr = np.stack([e[0] for e in trusted])
            s = np.array([e[1] for e in trusted]) - rr @ at
            fac = min(1.0, np.min(0.94 * s / np.maximum(1e-85, abs(rr @ a) + abs(rr @ b))))
            a *= fac
            b *= fac
        model = Bridge(sys, k, at, nodes[:, None] * a, nodes[:, None] * b)
        raw, base = model.read(bg)
        cross = np.einsum("i,j,ijn->n", proj[1:], proj[1:], raw.reshape(3, 3, n))
        scale = base + np.median(base) * 0.01 + 1e-85
        err = np.linalg.norm(cross / scale) / np.sqrt(n)
        score = []
        for j, (g, R) in enumerate(zip(gs, fr)):
            if not len(R):
                score.append(0.0)
                continue
            y = raw[:, g] @ R.T
            ref = np.linalg.norm(scale[g])
            s = np.linalg.svd(y, compute_uv=False) / max(1e-85, ref)
            absq = np.clip((np.log10(np.maximum(1e-85, s)) + 11.0) * 0.17, 0.0, 1.1)
            rel = np.clip((np.log10(np.maximum(1e-85, s / (s[0] + 1e-85))) + 5.8) * 0.24, 0.0, 1.0)
            q = absq * rel
            score.append(
                q[0] if len(s) == 1 else 0.16 * q[0] + 0.65 * q[1] + 0.19 * q[min(2, len(q) - 1)]
            )
        value = needs @ score / needs.sum() - 1.6 * (err > 7e-10)
        grid = [
            np.array([0.0, -1.0, 1.0]) if m == 3 else np.r_[0.0, np.linspace(-1.0, 1.0, m - 1)]
            for m in shape
        ]
        chosen = Bridge(sys, k, at, grid[0][:, None] * a, grid[1][:, None] * b)
        if top is None or value > top[0]:
            top = (value, chosen)
    return top[1] if top and top[0] > 0.005 else None

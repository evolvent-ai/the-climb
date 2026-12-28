"""Infer warp groups by comparing local gradient traces across coordinates."""

from __future__ import annotations

import numpy as np

from .tomography import Zoom
from .warp_fit import cluster_signatures, random_trace, trace_peaks, trace_profiles


def select_events(data, pivot, step):
    raw = data
    energy = np.sqrt(np.mean(np.diff(raw, axis=0, n=2) ** 2, axis=0))
    weight = 1.0 / np.maximum(np.median(energy) * 0.003 + 1e-80, energy) ** 0.84
    obs = raw * weight
    diff = np.diff(obs, n=2, axis=0)
    _, sv, vec = np.linalg.svd(diff, full_matrices=False)
    soft = vec[max(1, round(len(vec) * 0.44)) :]
    channels = [raw[:, pivot, None], obs, raw]
    if len(soft):
        channels.append(obs @ soft.T)
    events = []
    for ci, block in enumerate(channels):
        for loc, vec, conf, power in trace_peaks(block, step, 8):
            if conf > 0.755:
                events.append((loc, conf, ci, power))
    out = []
    for loc, conf, ci, _ in sorted(events, key=lambda ent: -ent[1]):
        if any((abs(it[1] - loc) < 1.35 for it in out)):
            continue
        other = [evt[1] for evt in events if abs(evt[0] - loc) < 0.57 and evt[2] != ci]
        joint = conf * (0.94 + 0.06 * (max(other) if other else 0.0))
        out.append((joint, loc))
    return ([v for score, v in sorted(out, reverse=True)], weight, soft)


def refine(zoom, obs, pivot, step, weight, soft, stage):
    scalar = obs[:, pivot, None]
    items = [scalar, obs, obs * weight]
    if stage < 2 and len(soft):
        items.append(items[2] @ soft.T)
    fits = []
    for data in items:
        loc, row, conf, side = zoom.fit(data, max(1e-16, step))
        power = np.linalg.norm(np.diff(data, axis=0, n=4))
        amp = np.max(abs(data))
        if abs(loc) < 2.86 and power > max(1e-70, amp * 1.5e-12):
            fits.append((conf, loc))
    if not fits:
        return None
    chosen = max(fits)
    return (
        chosen[1] if chosen[0] > (0.94 if stage == 0 else 0.975 if stage == 1 else 0.988) else None
    )


def take_groups(p, provisional, anchor, center, other=None):
    cfg = p.config
    rng = p.rng
    size = len(provisional)
    dim = len(center)
    widths = (24, 32, 40, 48)
    zoom = Zoom()
    length = cfg.get("pivot_sweep", 119)
    times = np.linspace(-4.68, 4.68, length)
    step = times[1] - times[0]
    direct = np.zeros(dim)
    direct[anchor] = 1.0
    center = center.copy()
    center[anchor] = 0.0
    obs = np.stack([p.grad(center + t * direct) for t in times])
    pools = []
    whites = []
    lookup = []
    for idx, col in zip(provisional, anchor):
        pick = np.flatnonzero(idx == col)[0]
        pool, w, soft = select_events(obs[:, idx], pick, step / np.sqrt(len(idx)))
        pools.append([times[0] + loc * step for loc in pool])
        whites.append((w, soft))
        lookup.append(pick)
    found = {}
    at = center.copy()
    for trial in range(cfg.get("coarse_trials", 4)):
        pending = set()
        v = np.zeros(dim)
        for j, pool in enumerate(pools):
            if j in found or not pool:
                continue
            col = anchor[j]
            at[col] = pool.pop(0)
            v[col] = 0.21 * step
            pending.add(j)
        for stage in range(2):
            if not pending:
                break
            sample = np.stack([p.grad(at + k * v) for k in range(-4, 5)])
            for j in list(pending):
                idx = provisional[j]
                col = anchor[j]
                loc = refine(
                    zoom, sample[:, idx], lookup[j], v[col] / np.sqrt(len(idx)), *whites[j], stage
                )
                if loc is None:
                    pending.remove(j)
                    v[col] = 0.0
                    continue
                at[col] += loc * v[col]
                v[col] *= 0.155
        for j in pending:
            found[j] = at[anchor[j]]
        if len(found) == size:
            break
    pending = set(found)
    v = np.zeros(dim)
    for j in pending:
        at[anchor[j]] = found[j]
        v[anchor[j]] = step * 0.21 * 0.155**2
    for stage in range(3):
        if not pending:
            break
        sample = np.stack([p.grad(at + k * v) for k in range(-4, 5)])
        for j in list(pending):
            idx = provisional[j]
            col = anchor[j]
            loc = refine(
                zoom, sample[:, idx], lookup[j], v[col] / np.sqrt(len(idx)), *whites[j], stage + 2
            )
            if loc is None:
                pending.remove(j)
                v[col] = 0.0
                continue
            at[col] += loc * v[col]
            v[col] *= 0.13
    good = np.array(sorted(pending), int)
    if not len(good):
        return ([], [], [])
    cols = anchor[good]
    count = len(cols)
    bits = max(13, int(np.ceil(np.log2(count + 1))) + 8)
    code = rng.integers(0, 2, (bits, count)).astype(float)
    baseline = p.grad(at)
    eps = cfg.get("hash_eps", 1.9e-05)

    def test(mask, delta):
        vec = np.zeros(dim)
        vec[cols] = mask * delta
        return p.grad(at + vec) - baseline + (p.grad(at - vec) - baseline)

    all_on = test(np.ones(count), eps)
    fine = test(np.ones(count), eps * 0.27)
    raw = np.stack([test(m, eps) for m in code])
    raw -= np.mean(raw, axis=0)
    code -= np.mean(code, axis=0)
    norms = np.maximum(1e-85, np.linalg.norm(raw, axis=0))
    code /= np.maximum(1e-80, np.linalg.norm(code, axis=0))
    scores = abs(raw.T / norms[:, None] @ code)
    which = scores.argmax(axis=1)
    ratio = abs(fine) / np.maximum(1e-75, abs(all_on))
    isreal = (scores.max(axis=1) > 0.945) & (ratio > 0.23) & (ratio < 0.92)
    groups = []
    rows = []
    rhs = []
    if other is not None:
        isreal[other] = False
    for j, col in enumerate(cols):
        idx = np.flatnonzero(isreal & (which == j))
        if len(idx) not in widths or col not in idx:
            continue
        row = fine[idx] / max(1e-80, np.linalg.norm(fine[idx]))
        groups.append(idx)
        rows.append(row)
    if not groups:
        return ([], [], [])
    viable = np.ones(len(groups), bool)
    radius = 4.5e-06
    for stage in range(5):
        vec = np.zeros(dim)
        for j, (idx, row) in enumerate(zip(groups, rows)):
            if viable[j]:
                vec[idx] = row * radius
        sample = np.stack([p.grad(at + k * vec) for k in range(-4, 5)])
        for j, (idx, row) in enumerate(zip(groups, rows)):
            if not viable[j]:
                continue
            loc, direction, conf, side = zoom.fit(sample[:, idx], radius)
            if (
                conf < (0.95 if stage == 0 else 0.981)
                or abs(loc) > 2.86
                or abs(direction @ row) < (0.91 if stage == 0 else 0.95)
            ):
                viable[j] = False
                continue
            at[idx] += loc * vec[idx]
            rows[j] = direction * np.sign(direction @ row) * side
        radius *= 0.117
    vec = np.zeros(dim)
    for j, idx in enumerate(groups):
        if viable[j]:
            vec[idx] = rows[j] * 1.5e-05
    sample = np.stack([p.grad(at + k * vec) for k in (-3, -2, -1, 1, 2, 3)])
    rhs = []
    stored = []
    for j, (idx, row) in enumerate(zip(groups, rows)):
        if not viable[j]:
            stored.append([])
            rhs.append([])
            continue
        data = sample[:, idx] @ row
        left = abs(data[0] + data[2] - 2 * data[1])
        right = abs(data[3] + data[5] - 2 * data[4])
        if max(left, right) < 12 * min(left, right):
            stored.append([])
            rhs.append([])
            continue
        if left > right:
            row = -row
        stored.append([row])
        rhs.append([row @ at[idx]])
    return (groups, stored, rhs)


def detect(p, prior=None):
    """Cluster measured derivative profiles and verify tentative groups by probing."""
    cfg = p.config
    dim = len(p.origin)
    rng = p.rng
    ts = [
        random_trace(p, cfg.get("finder_length", 41), cfg.get("finder_step", 0.0027), p.axis)
        for it in range(cfg.get("finder_traces", 4))
    ]
    features = trace_profiles(ts)
    used = np.zeros(dim, bool)
    if cfg.get("map_groups", False) and dim >= cfg.get("map_min", 5000):
        from .block_maps import enhance

        features = enhance(p, features)
    p.warp_features = features
    groups, rows, rhs = (
        ([], [], [])
        if prior is None
        else (
            [i.copy() for i in prior[0]],
            [list(v) for v in prior[1]],
            [list(v) for v in prior[2]],
        )
    )
    for idx in groups:
        used[idx] = True
    for t in range(cfg.get("finder_passes", 2)):
        remain = np.flatnonzero(~used)
        if len(remain) <= 48:
            break
        parts = [remain[local_ids] for local_ids in cluster_signatures(features[remain])]
        pivots = []
        for idx in parts:
            ranked = idx[np.argsort(p.axis[idx])]
            pivots.append(rng.choice(ranked[: max(2, round(0.42 * len(idx)))]))
        new, rr, bb = take_groups(
            p, parts, np.array(pivots), rng.uniform(-0.3, 0.3, dim), np.flatnonzero(used)
        )
        groups += new
        rows += rr
        rhs += bb
        for idx in new:
            used[idx] = True
        if len(new) < 2 or not np.any(~used):
            break
    remain = np.flatnonzero(~used)
    if len(remain):
        parts = (
            [np.arange(len(remain))] if len(remain) <= 48 else cluster_signatures(features[remain])
        )
        groups.extend((remain[part] for part in parts))
        rows.extend(([] for part in parts))
        rhs.extend(([] for part in parts))
    return (groups, rows, rhs)

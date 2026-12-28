"""Locate initial warp planes by probing the one-sided curvature near a transition."""

from __future__ import annotations

import numpy as np

from .tomography import Zoom
from .warp_fit import cluster_signatures, trace_peaks


def sparse_sources(problem):
    """Find candidate normals by zooming in on asymmetric curvature changes.

    Parallel coordinate sweeps provide candidate crossings. Signed gradient
    differences isolate the affected block and small perturbations then verify
    both the normal and the side of each crossing.
    """
    rng = problem.rng
    dim = len(problem.origin)
    widths = (24, 32, 40, 48)
    length = problem.config.get("pilot_length", 99)
    step = 9.65 / (length - 1)
    count = problem.config.get("pilot_pivots", 7 if dim < 1000 else 10 if dim < 5000 else 14)
    ranked = np.argsort(problem.axis)
    pivots = rng.choice(ranked[int(0.27 * dim) : int(0.83 * dim)], count, replace=False)
    center = rng.uniform(-0.45, 0.45, dim)
    center[pivots] = 0.0
    direct = np.zeros(dim)
    direct[pivots] = 1.0
    times = np.linspace(-4.825, 4.825, length)
    obs = np.stack([problem.grad(center + tt * direct) for tt in times])
    pools = []
    for col in pivots:
        events = trace_peaks(obs[:, col, None], step * 0.16, 6)
        ordered = sorted(
            events,
            key=lambda ent: -ent[2]
            * min(1.0, ent[3] / (np.median(abs(obs[:, col])) * 0.0001 + 1e-75)) ** 0.08,
        )
        pools.append(
            [(times[0] + step * loc, conf) for loc, vec, conf, power in ordered if conf > 0.84]
        )
    zoom = Zoom()
    groups = []
    rows = []
    rhs = []
    used = set()
    locked = np.zeros(dim, bool)
    for attempt in range(problem.config.get("pilot_attempts", 3)):
        at = center.copy()
        move = np.zeros(dim)
        pending = set()
        for pos, col in enumerate(pivots):
            if pos in used or locked[col] or (not pools[pos]):
                continue
            at[col] = pools[pos].pop(0)[0]
            move[col] = step * 0.24
            pending.add(pos)
        for level in range(problem.config.get("pilot_levels", 5)):
            if not pending:
                break
            probes = np.stack([problem.grad(at + mult * move)[pivots] for mult in range(-4, 5)])
            for pos in list(pending):
                col = pivots[pos]
                loc, row, conf, side = zoom.fit(probes[:, pos, None], move[col] * 0.16)
                if conf < (0.88 if level == 0 else 0.963) or abs(loc) > 2.87:
                    pending.remove(pos)
                    move[col] = 0.0
                    continue
                at[col] += loc * move[col]
                move[col] *= 0.125
        if not pending:
            continue
        base = problem.grad(at)
        new = []
        coded = len(pending) >= 8
        if coded:
            active = np.array(sorted(pending))
            cols = pivots[active]
            bits = int(np.ceil(np.log2(len(cols) + 1))) + 9
            code = rng.integers(0, 2, (bits, len(cols))).astype(float)

            def test(mask, eps):
                vec = np.zeros(dim)
                vec[cols] = eps * mask
                return problem.grad(at + vec) - base + (problem.grad(at - vec) - base)

            coarse = test(1.0, 6.4e-06)
            fine = test(1.0, 1.6e-06)
            rat = abs(fine) / (abs(coarse) + 1e-100)
            data = np.stack([test(m, 6.4e-06) for m in code]).T
            data -= data.mean(axis=1)[:, None]
            code -= code.mean(axis=0)
            scores = abs(data @ code) / np.maximum(
                1e-80, np.linalg.norm(data, axis=1)[:, None] * np.linalg.norm(code, axis=0)
            )
            which = active[np.argmax(scores, axis=1)]
            confidence = np.max(scores, axis=1)
        for pos in pending:
            col = pivots[pos]
            if coded:
                idx = np.flatnonzero(
                    (rat > 0.29) & (rat < 0.9) & (which == pos) & (confidence > 0.958)
                )
            else:
                vec = np.zeros(dim)
                vec[col] = 6.4e-06
                coarse = problem.grad(at + vec) - base + (problem.grad(at - vec) - base)
                vec[col] *= 0.25
                fine = problem.grad(at + vec) - base + (problem.grad(at - vec) - base)
                rat = abs(fine) / (abs(coarse) + 1e-100)
                amp = abs(fine)
                peak = np.max(amp)
                idx = np.flatnonzero((rat > 0.32) & (rat < 0.88) & (amp > max(1e-95, peak * 5e-08)))
            if len(idx) not in widths or col not in idx or np.any(locked[idx]):
                continue
            row = fine[idx] / np.linalg.norm(fine[idx])
            new.append((pos, idx, row))
            locked[idx] = True
        if not new:
            continue
        viable = np.ones(len(new), bool)
        normals = [entry[2] for entry in new]
        for width in (2e-06, 1.5e-07, 1.05e-08, 7.4e-10):
            vec = np.zeros(dim)
            for place, (_, idx, _) in enumerate(new):
                if viable[place]:
                    vec[idx] = normals[place] * width
            probe = np.stack([problem.grad(at + mult * vec) for mult in range(-4, 5)])
            for place, (pos, idx, _) in enumerate(new):
                if not viable[place]:
                    continue
                loc, normal, conf, side = zoom.fit(probe[:, idx], width)
                if conf < 0.985 or abs(loc) > 2.88 or abs(normal @ normals[place]) < 0.965:
                    viable[place] = False
                    continue
                at[idx] += loc * vec[idx]
                normals[place] = normal * np.sign(normal @ vec[idx]) * side
        check = np.zeros(dim)
        for place, (_, idx, _) in enumerate(new):
            if viable[place]:
                check[idx] = normals[place] * 2e-05
        probe = np.stack([problem.grad(at + mult * check) for mult in (-3, -2, -1, 1, 2, 3)])
        for place, (pos, idx, _) in enumerate(new):
            if not viable[place]:
                continue
            row = normals[place]
            scalar = probe[:, idx] @ row
            left = abs(scalar[0] + scalar[2] - 2 * scalar[1])
            right = abs(scalar[3] + scalar[5] - 2 * scalar[4])
            if max(left, right) < 20.0 * min(left, right):
                continue
            if left > right:
                row = -row
            groups.append(idx)
            rows.append([row])
            rhs.append([row @ at[idx]])
            used.add(pos)
        if len(groups) >= problem.config.get("pilot_want", min(5, max(2, dim // 1500 + 2))):
            break
    return (groups, rows, rhs)


def leftovers(features):
    size = len(features)
    if not size:
        return []
    if size < 48 or (size == 48 and len(features[0]) < 2):
        return [np.arange(size)]
    return cluster_signatures(features)


def discover_blocks(problem, field, sources, observations=None):
    dim = len(problem.origin)
    rng = problem.rng
    rest = np.setdiff1d(np.arange(dim), np.concatenate(sources))
    widths = (24, 32, 40, 48)
    if observations is None:
        base = field.query(field.center)
        samples = []
        count = problem.config.get("hash_samples", 29)
        masks = []
        for _ in range(count):
            at = field.center.copy()
            active = rest[rng.uniform(size=len(rest)) < 0.019]
            at[active] = rng.uniform(1.8, 4.6, len(active)) * rng.choice([-1.0, 1.0], len(active))
            samples.append(abs((field.query(at) - base)[rest]))
            masks.append(np.isin(rest, active))
        features = np.stack(samples, axis=1)
    else:
        masks, features = observations
    provisional = [rest[idx] for idx in leftovers(features)]
    captured = []
    taken = np.zeros(dim, bool)
    taken[np.concatenate(sources)] = True
    levels = []
    mask = np.array(masks).T
    values = np.log(np.maximum(features, 1e-90))
    low = np.quantile(values, 0.25, axis=1)
    high = np.quantile(values, 0.75, axis=1)
    on = values > (low * 0.54 + high * 0.46)[:, None]
    unc = high - low < 3.2
    for idx in provisional:
        if len(idx) not in widths or taken[idx].any():
            continue
        loc = np.searchsorted(rest, idx)
        bits = np.any(mask[loc], axis=0)
        test = on[loc] != bits
        bad = unc[loc] | (test.sum(axis=1) > 0)
        if bits.sum() < 3 or (~bits).sum() < 3 or bad.any():
            continue
        same = np.sum(on != bits, axis=1)
        similar = (same <= 1) & ~unc
        if sum(similar) > len(idx):
            continue
        captured.append(idx)
        taken[idx] = True
    provisional = [idx[~taken[idx]] for idx in provisional if not taken[idx].all()]
    for epoch in range(3):
        remaining = np.flatnonzero(~taken)
        if not len(remaining):
            break
        if len(remaining) < 48 and len(remaining) in widths:
            captured.append(remaining)
            taken[remaining] = True
            break
        if epoch:
            local = features[np.searchsorted(rest, remaining)]
            provisional = [remaining[part] for part in leftovers(local)]
        pivots = np.array([idx[rng.integers(len(idx))] for idx in provisional])
        bits = max(15, int(np.ceil(np.log2(len(pivots) + 1))) + 10)
        code = rng.integers(0, 2, (bits, len(pivots))).astype(float)
        amps = rng.choice([-1.0, 1.0], len(pivots)) * rng.uniform(2.2, 4.75, len(pivots))
        probes = []
        for mask in code:
            at = field.center.copy()
            at[pivots] = mask * amps
            probes.append(field.query(at)[remaining])
        obs = np.stack(probes, axis=1)
        obs -= np.mean(obs, axis=1)[:, None]
        code -= np.mean(code, axis=0)
        obs /= np.maximum(1e-80, np.linalg.norm(obs, axis=1))[:, None]
        code /= np.maximum(1e-80, np.linalg.norm(code, axis=0))
        scores = abs(obs @ code)
        which = np.argmax(scores, axis=1)
        corr = np.max(scores, axis=1)
        levels.append(np.median(corr))
        for pos, pivot in enumerate(pivots):
            idx = remaining[(which == pos) & (corr > 0.905)]
            if (
                len(idx) in widths
                and pivot in idx
                and (np.quantile(corr[np.isin(remaining, idx)], 0.1) > 0.958)
            ):
                captured.append(idx)
                taken[idx] = True
        if epoch == 0 and levels[0] < 0.8:
            break
        if np.all(taken):
            break
    remaining = np.flatnonzero(~taken)
    cover = (len(rest) - len(remaining)) / max(1, len(rest))
    if len(remaining):
        if len(remaining) in (24, 32, 40):
            captured.append(remaining)
        else:
            local = features[np.searchsorted(rest, remaining)]
            captured.extend((remaining[idx] for idx in leftovers(local)))
    return (captured, cover, levels)

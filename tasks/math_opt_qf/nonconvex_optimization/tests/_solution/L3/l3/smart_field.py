"""Refine uncertain warp axes with targeted probes in the free subspace."""

from __future__ import annotations

import numpy as np

from .force_fit import ForceRecovery
from .ridge import fit_ridges, log_curves
from .spectral_field import nullspace, scattering


def supervised(rec, iterations):
    points = np.stack(rec.xdata)
    force = np.stack(rec.ydata)
    local = []
    xlist = []
    ylist = []
    for pos, idx in enumerate(rec.groups):
        start = rec.preknown[pos]
        mat = np.array(rec.rows[pos]).reshape(-1, len(idx))
        free = nullspace(mat[:start], len(idx))
        directions = mat[start:] @ free.T
        data = points[:, idx] @ free.T
        observed = force[:, idx] @ free.T
        local.append((directions, data, observed, free))
        xlist.extend(directions @ data.T)
        ylist.extend(directions @ observed.T)
    if not xlist:
        return
    pars = []
    for begin in range(0, len(xlist), 240):
        batch = log_curves(
            np.array(xlist[begin : begin + 240]), np.array(ylist[begin : begin + 240])
        )
        pars.extend(np.stack(batch, axis=1))
    pars = np.array(pars)
    begin = 0
    for pos, (directions, data, observed, free) in enumerate(local):
        count = len(directions)
        start = rec.preknown[pos]
        if not count:
            continue
        sign, off, alpha, gain, loss = pars[begin : begin + count].T
        begin += count
        directions *= sign[:, None]
        gain = gain * sign
        if iterations and len(data) > data.shape[1] + 5:
            fitted, vals, coeffs, amp, err = fit_ridges(
                directions, off, alpha, gain, data, observed, iterations
            )
            safe = np.sum(directions * fitted, axis=1) > 0.994
            directions = np.where(safe[:, None], fitted, directions)
            off = np.where(safe, vals, off)
            alpha = np.where(safe, coeffs, alpha)
            loss = np.where(safe, err, loss)
        for seq in range(count):
            row = directions[seq] @ free
            rec.rows[pos][seq + start] = row
            rec.rhs[pos][seq + start] = off[seq]
            rec.alphas[pos][seq + start] = alpha[seq]
            rec.errors[pos][seq + start] = loss[seq]


def targeted(rec, count):
    rng = rec.problem.rng
    field = rec.field
    past = np.stack(rec.xdata)
    last = []
    for pos, idx in enumerate(rec.groups):
        first = rec.preknown[pos]
        mat = np.array(rec.rows[pos]).reshape(-1, len(idx))
        free = nullspace(mat[:first], len(idx))
        rows = mat[first:]
        rhs = np.array(rec.rhs[pos][first:])
        err = np.array(rec.errors[pos][first:])
        xy = rows @ past[:, idx].T
        minimum = np.sum(xy < rhs[:, None] - 0.05, axis=1)
        maximum = np.sum(xy > rhs[:, None] + 0.5, axis=1)
        prior = (
            1.0 / (1.0 + minimum)
            + 1.0 / (1.0 + maximum)
            + 0.7 * np.minimum(1.0, np.sqrt(np.maximum(0.0, err)))
            + 0.04
        )
        last.append((free, rows, rhs, prior, np.zeros(len(rows))))
    for turn in range(count):
        at = field.center.copy()
        for idx, (frame, rows, rhs, prior, visits) in zip(rec.groups, last):
            if not len(rows):
                continue
            score = (prior + 0.15) * rng.uniform(0.2, 1.4, len(rows)) / (1.0 + visits) ** 2
            number = min(len(rows), max(3, int(round(len(rows) * rng.uniform(0.24, 0.6)))))
            which = np.argsort(-score)[:number]
            visits[which] += 1.0
            mat = rows[which]
            target = np.clip(rhs[which], -6.8, 6.8)
            if turn % 4 == 2:
                target = rng.choice([-1.0, 1.0], number) * rng.uniform(4.5, 7.8, number)
            else:
                target = target + rng.choice([-1.0, 1.0], number) * rng.uniform(0.5, 3.9, number)
            target -= mat @ at[idx]
            radius = field.radius[idx] * 0.993
            trial = scattering(frame, radius, rng, 0.57)
            for _ in range(16):
                trial += (target - mat @ trial) @ mat
                trial = frame @ np.clip(trial, -radius, radius) @ frame
            at[idx] += trial / max(1.0, np.max(abs(trial) / radius))
        rec.record(at)


def recover(problem, field, callback=None):
    rec = ForceRecovery(problem, field)
    cfg = problem.config
    rec.record(field.center.copy())
    rec.explore(rec.unknown(), cfg.get("survey", 20))
    for turn in range(cfg.get("spectral_rounds", 7)):
        frame = rec.unknown()
        if not any((len(basis) for basis in frame)):
            break
        reserve = cfg.get("field_reserve", 560)
        if problem.budget - problem.calls < reserve + 4 * (max(map(len, frame)) + 36):
            break
        if turn:
            rec.explore(frame, cfg.get("explorations", 5))
        rec.hessian_round(
            frame,
            proportion=cfg.get("sketch_prop", 1.0 if turn == 0 else 0.78),
            max_error=0.18 if turn < 3 else 0.28,
        )
        if turn >= 1:
            rec.retrospective(0.12 if turn < 3 else 0.18)
        if turn in (2, 4, 6):
            targeted(rec, cfg.get("targets_per_round", 6))
            supervised(rec, cfg.get("ridge_steps", 12))
        if callback:
            callback(turn, rec)
    targeted(rec, cfg.get("final_calibration", 10))
    supervised(rec, cfg.get("ridge_steps", 12) + 5)
    return rec

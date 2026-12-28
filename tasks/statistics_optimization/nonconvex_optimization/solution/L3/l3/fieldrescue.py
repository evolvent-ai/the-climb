"""Retry a partial warp fit with more data and compare residuals."""

from __future__ import annotations

import numpy as np

from .harmonics import RingModel


def quality(rec):
    small = [k for k, g in enumerate(rec.groups) if len(g) <= 32]
    s = sum((len(rec.groups[k]) for k in small))
    d = len(rec.problem.origin)
    return np.array(
        [
            sum((np.count_nonzero(np.array(e) < t) for e in rec.errors)) / d
            for t in (2e-08, 2e-05, 0.00045, 0.015)
        ]
        + [
            sum((np.count_nonzero(np.array(rec.errors[k]) < t) for k in small)) / max(1, s)
            for t in (2e-08, 2e-05, 0.00045, 0.015)
        ]
    )


def retry(p, rec, point, old):
    from .solver import provisional

    cfg = p.config
    qa = quality(rec)
    gate = (
        qa[1] > cfg.get("rescue_ready", 0.66)
        and qa[5] > cfg.get("rescue_small", 0.75)
        and (qa[2] > 0.84)
    )
    if not gate or p.budget - p.calls < 850:
        return point
    new = RingModel(rec.field)
    new.X.extend(rec.X)
    new.G.extend(rec.G)
    for k, pre in enumerate(new.preknown):
        new.alphas[k] = list(rec.alphas[k][:pre])
    state = p.rng.bit_generator.state
    new.collect(cfg.get("rescue_count", 12))
    new.estimate(steps=cfg.get("rescue_fit", 10))
    qb = quality(new)
    start = provisional(new, p)
    allowed = qb[1] > qa[1] + 0.0003 or qb[2] > 0.991
    if allowed:
        point = old(p, new, start)
    p.rng.bit_generator.state = state
    if qb[1] >= qa[1] and qb[3] >= qa[3] - 0.002:
        for name in ("rows", "rhs", "alphas", "errors", "X", "G"):
            setattr(rec, name, getattr(new, name))
    return point

"""Identify a warped family and recover its center from estimated linear constraints."""

from __future__ import annotations

import numpy as np

from .impulses import ImpulseField, calibrate_rows
from .manifold import finish
from .pilot_blocks import discover_blocks, sparse_sources
from .smart_field import recover
from .warp_opt import polished


def response_spread(problem, field, sources):
    rng = problem.rng
    remain = np.setdiff1d(np.arange(len(problem.origin)), np.concatenate(sources))
    baseline = field.query(field.center)
    ratios = []
    order = rng.permutation(remain)
    score = abs(baseline[order])
    indices = order[np.argsort(-score)[: max(12, len(order) // 5)]]
    for pivot in rng.choice(indices, min(3, len(indices)), replace=False):
        at = field.center.copy()
        at[pivot] = 2.2
        diff = field.query(at) - baseline
        mag = abs(diff[remain])
        size = min(48, len(mag))
        peak = np.partition(mag, -size)[-size:]
        norm = mag @ mag
        ratios.append(max(0.0, 1.0 - peak @ peak / max(1e-120, norm)))
    return np.median(ratios)


def seed_field(problem):
    """Initialize the warp fit from probed planes and check the response away from them."""
    dim = len(problem.origin)
    cfg = problem.config
    cfg = dict(cfg)
    cfg.setdefault(
        "pilot_pivots",
        int(
            np.ceil((10 if dim < 1000 else 20 if dim < 5000 else 47) * cfg.get("pilot_factor", 1.0))
        ),
    )
    problem.config = cfg
    sources, rows, rhs = sparse_sources(problem)
    if not len(sources):
        return (None, False)
    pars = calibrate_rows(problem, sources, [mat[0] for mat in rows], [val[0] for val in rhs])
    problem.sources = (sources, rows, rhs, pars)
    field = ImpulseField(
        problem,
        sources,
        rows,
        rhs,
        np.arange(len(sources)),
        pars,
        problem.config.get("source_span", 3.85),
    )
    definite = False
    from .rayfamily import readings

    rd, rf, hermite, leading = readings(problem, field, pars)
    if rd > 0.013 and hermite > 0.035:
        return (None, True)
    definite = rd < 5e-05 and hermite < 0.00012 and (leading > 0.0002)
    if not definite:
        state = problem.rng.bit_generator.state
        if stationary_check(problem, field, sources):
            return (None, True)
        problem.rng.bit_generator.state = state
    if not definite and response_spread(problem, field, sources) > 0.065:
        return (None, True)
    if len(pars) > 1:
        from .fused import discovery

        rest, cover, levels = discovery(problem, field, pars)
    else:
        rest, cover, levels = discover_blocks(problem, field, sources)
    if cover < 0.4:
        return (None, True)
    field.groups = sources + rest
    field.rows = field.rows + [[] for idx in rest]
    field.rhs = field.rhs + [[] for idx in rest]
    field.parameters = pars
    return (field, False)


def stationary_check(p, field, sources):
    rest = np.setdiff1d(np.arange(len(p.origin)), np.concatenate(sources))
    baseline = field.query(field.center)
    point = field.center.copy()
    active = rest[p.rng.random(len(rest)) < 0.01]
    point[active] = p.rng.choice([-1.0, 1.0], len(active)) * p.rng.uniform(1.8, 4.2, len(active))
    new = field.query(point)
    amp = abs(baseline[rest]) + abs(new[rest])
    sel = amp > np.quantile(amp, 0.32)
    rel = abs(new[rest] - baseline[rest]) / np.maximum(amp, 1e-85)
    return np.quantile(rel[sel], 0.22) > 0.035


def provisional(rec, problem):
    point = problem.origin.copy()
    cfg = problem.config
    for idx, mat, vals, err in zip(rec.groups, rec.rows, rec.rhs, rec.errors):
        mask = (np.array(err) < cfg.get("guess_cut", 0.008)) & (np.abs(vals) < 8.0)
        if not mask.any():
            continue
        rows = np.array(mat)[mask]
        rhs = np.array(vals)[mask]
        inverse = np.linalg.pinv(rows, rcond=0.04)
        local = inverse @ rhs
        for _ in range(12):
            local = np.clip(local, -3.0, 3.0)
            local += inverse @ (rhs - rows @ local)
        point[idx] = np.clip(local, -3.0, 3.0)
    problem.value_grad(point)
    return point


def polynomial_warp(problem, field):
    if len(field.parameters) > 1:
        return harmonic_warp(problem, field)
    rec = recover(
        problem, field, lambda turn, rec: provisional(rec, problem) if turn >= 2 else None
    )
    provisional(rec, problem)
    for pos, par in enumerate(field.parameters):
        rec.alphas[pos][0] = par[0]
    cap = problem.config.get("affine_steps", 290)
    steps = min(cap, max(40, (problem.budget - problem.calls) // 3))
    point = polished(
        problem,
        rec.groups,
        rec.rows,
        rec.rhs,
        rec.errors,
        problem.config.get("affine_cut", 0.003),
        problem.origin,
        steps,
    )
    if problem.budget - problem.calls > 70:
        point = finish(problem, rec.groups, rec.rows, rec.rhs, rec.alphas, rec.errors, start=point)
    return point


def harmonic_warp(problem, field):
    from .harmonics import Ring, RingModel, repump, update_free

    cfg = problem.config
    groups = field.groups
    sources = np.arange(len(field.parameters))
    if hasattr(field, "fused"):
        ring, pts, samples = field.fused
        ring.groups = groups
        ring.rows = field.rows
        ring.rhs = field.rhs
        rec = RingModel(ring)
        rec.X.extend(pts)
        rec.G.extend(samples)
        extra = cfg.get("fused_count", 67) - len(pts)
    else:
        ring = Ring(problem, groups, field.rows, field.rhs, sources, field.parameters)
        rec = RingModel(ring)
        extra = cfg.get("ring_samples", 58)
    for pos, par in enumerate(field.parameters):
        rec.alphas[pos][0] = par[0]
    delay = min(extra, cfg.get("ring_delay", 0))
    rec.collect(extra - delay)
    rec.estimate(steps=cfg.get("ring_fit", 9))
    guess = provisional(rec, problem)
    from .chart_search import solve

    point = solve(problem, rec, guess)
    if not getattr(problem, "settled", False) and 1200 <= len(point) < 5000:
        from .fieldrescue import retry

        point = retry(problem, rec, point, solve)
    if getattr(problem, "settled", False):
        return point
    first = point.copy()
    if delay:
        rec.collect(delay, cfg.get("focus_cut", 5e-05))
    rec.refit(cfg.get("ring_refit", 10))
    newer = repump(rec)
    if newer is not None:
        rec = newer
        size = max((len(idx) - fixed for idx, fixed in zip(groups, rec.preknown)))
        count = max(
            cfg.get("refine_min", 23),
            int(np.ceil(cfg.get("refine_factor", 1.0) * size)) + cfg.get("refine_plus", 9),
        )
        update_free(rec, count, 9)
        guess = provisional(rec, problem)
        first = guess
    cut = cfg.get("last_cut", 0.00055)
    point = polished(
        problem, groups, rec.rows, rec.rhs, rec.errors, cut, first, cfg.get("last_polish", 145)
    )
    if problem.budget - problem.calls > 75:
        point = finish(problem, groups, rec.rows, rec.rhs, rec.alphas, rec.errors, start=point)
    return point

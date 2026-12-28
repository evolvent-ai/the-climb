"""Optimize in the fitted warp chart, relaxing the least certain constraints first."""

from __future__ import annotations

import numpy as np

from .manifold import Chart, Reduced, estimate_axes


def scale(chart, guess):
    p = chart.problem
    cfg = p.config
    rng = p.rng
    axes = estimate_axes(chart, guess, cfg.get("early_samples", 12))
    base, jinv = chart.inverse(chart.forward(guess)[0])
    y0 = chart.forward(guess)[0]
    obs = []
    for j in range(cfg.get("equil_pairs", 5)):
        w = rng.choice([-1.0, 1.0], len(axes)) * 0.095 / np.maximum(axes, np.quantile(axes, 0.07))
        w /= max(1.0, np.max(abs(w)) / 0.92)
        vals = []
        for k in (-1.0, 1.0):
            x, iv = chart.inverse(y0 + k * w)
            vals.append(chart.adjoint(p.grad(np.clip(x, p.lower, p.upper)), iv))
        obs.append(abs((vals[1] - vals[0]) / (2.0 * w)))
    if obs:
        diag = np.median(obs, axis=0)
        floor = max(1e-85, 2e-12 * np.median(diag))
        axes = np.sqrt(np.maximum(floor, diag))
        axes /= np.median(axes)
    return np.clip(axes, 1e-06, 1000000.0)


def accurate(chart, point, axes):
    p = chart.problem
    cfg = p.config
    y, der = chart.forward(point)
    gy = chart.adjoint(p.grad(point), 1.0 / der)
    unit = np.exp(np.mean(np.log(axes)))
    rng = p.rng
    curves = []
    for _ in range(2):
        move = rng.choice([-1.0, 1.0], len(axes)) * 0.0013 / axes
        move /= max(1.0, np.max(abs(move)) / 0.008)
        v, inv = chart.inverse(y + move)
        gg = chart.adjoint(p.grad(np.clip(v, p.lower, p.upper)), inv)
        curves.append(np.median(abs((gg - gy) / move) / axes**2))
    curvature = max(1e-100, np.median(curves))
    measure = np.mean((gy / (axes * unit * curvature)) ** 2)
    return measure < cfg.get("decrement", 8e-15)


def solve(problem, rec, guess):
    cfg = problem.config
    chart = Chart(problem, rec.groups, rec.rows, rec.rhs, rec.alphas, rec.errors)
    chart.alpha[chart.error > cfg.get("early_alpha", 0.03)] = 0.0
    y = chart.forward(guess)[0]
    axes = scale(chart, guess)
    good = np.mean(chart.error < cfg.get("ready_cut", 1.6e-05))
    stages = cfg.get("early_stages", [(0.001, 32, 5), (8e-06, 35, 6)])
    steps = cfg.get("early_full", 82)
    if good > cfg.get("ready_fraction", 0.83):
        stages = stages + [(0.0, steps, 8)]
    point = guess.copy()
    for cut, iterations, probes in stages:
        reduced = Reduced(chart, y, axes, chart.error < cut)
        y = reduced.minimize(iterations, probes)
        point, jinv = chart.inverse(y)
        point = np.clip(point, problem.lower, problem.upper)
        problem.value_grad(point)
        if accurate(chart, point, axes):
            problem.settled = True
            return point
    return point

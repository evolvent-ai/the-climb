"""Reuse the same gradient observations for block identification and warp fitting."""

from __future__ import annotations

import numpy as np

from .harmonics import Ring
from .pilot_blocks import discover_blocks
from .spectral_field import nullspace


def discovery(problem, field, parameters):
    cfg = problem.config
    rng = problem.rng
    sources = field.groups
    dim = len(problem.origin)
    rest = np.setdiff1d(np.arange(dim), np.concatenate(sources))
    ring = Ring(problem, sources, field.rows, field.rhs, np.arange(len(sources)), parameters)
    spaces = [nullspace(rows, len(idx)) for rows, idx in zip(field.rows, sources)]
    points = []
    values = []
    masks = []
    observations = []

    def record(x):
        for k, (idx, free) in enumerate(zip(sources, spaces)):
            x[idx] = ring.scatter(k, idx, free, rng)
        points.append(x)
        values.append(ring.measure(x))
        return values[-1]

    for j in range(cfg.get("fused_pairs", 23)):
        x = rng.uniform(-1.0, 1.0, dim)
        x = np.clip(x * rng.uniform(5.9, 12.0), -4.95, 4.95)
        left = record(x)
        mask = rng.random(len(rest)) < cfg.get("fused_rate", 0.021)
        y = x.copy()
        idx = rest[mask]
        y[idx] = -np.sign(y[idx]) * rng.uniform(1.0, 4.95, len(idx))
        if cfg.get("fused_jitter", 0.0):
            y[rest] = np.clip(
                y[rest] + rng.uniform(-1.0, 1.0, len(rest)) * cfg["fused_jitter"], -4.985, 4.985
            )
        right = record(y)
        masks.append(mask)
        diff = right - left
        observations.append(
            abs(diff[rest]) if diff.ndim == 1 else np.linalg.norm(diff[:, rest], axis=0)
        )
    groups, coverage, quality = discover_blocks(
        problem, field, sources, (masks, np.stack(observations, axis=1))
    )
    field.fused = (ring, points, values)
    return (groups, coverage, quality)

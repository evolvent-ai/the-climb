"""Augment warp grouping features using gradient responses to sparse probes."""

from __future__ import annotations

import numpy as np


def cube(problem, bits):
    rng = problem.rng
    dimension = len(problem.origin)
    count = 2**bits
    weights = problem.axis**0.17
    cols = rng.choice(dimension, bits, replace=False, p=weights / weights.sum())
    center = rng.uniform(-1.4, 1.4, dimension)
    steps = np.minimum(4.98 - abs(center[cols]), rng.uniform(1.9, 3.65, bits))
    indices = np.arange(count)
    parity = np.array([(-1.0) ** int(i).bit_count() for i in indices])
    walsh = parity[indices[:, None] & indices]
    waves = []
    for sign in walsh[:, 2 ** np.arange(bits)]:
        point = center.copy()
        point[cols] += steps * sign
        waves.append(problem.grad(point))
    waves = np.stack(waves)
    scale = np.sqrt(np.mean(waves**2, axis=0))
    scale += np.median(scale) * 0.013 + 1e-85
    power = abs(walsh[1:] @ (waves - waves[:1])) / (count * scale)
    fraction = np.mean(power > 3e-13, axis=1)
    weak = np.mean((power > 1e-14) & (power < 1e-11), axis=1)
    return power[(fraction > 0.025) & (fraction < 0.96) & (weak < 0.42)].T


def standard(features):
    values = np.log(np.maximum(features, 1e-80))
    values -= np.median(values, axis=1, keepdims=True)
    values -= np.median(values, axis=0)
    return values / np.maximum(1e-80, np.linalg.norm(values, axis=1, keepdims=True))


def enhance(problem, features):
    cfg = problem.config
    new = np.hstack(
        [cube(problem, cfg.get("map_bits", 6)) for _ in range(cfg.get("map_layers", 2))]
    )
    if new.shape[1] < 4:
        return features
    new = standard(np.clip(new, 1e-16, 0.5))
    old = standard(features)
    return np.exp(np.hstack((old * cfg.get("map_weight", 0.52), new)))

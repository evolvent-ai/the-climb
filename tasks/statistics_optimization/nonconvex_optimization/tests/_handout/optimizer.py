"""Editable starter optimizer.

The grader imports only ``optimize`` through the fixed interface. The starter is
deliberately simple: projected momentum descent with a scale-normalized step and
periodic random restarts. Replace any part while preserving the signature.
"""
from __future__ import annotations

from collections.abc import Sequence
import time
from typing import Protocol

import numpy as np


class FirstOrderOracle(Protocol):
    def query(self, x: np.ndarray) -> tuple[float, np.ndarray]: ...


def optimize(
    oracle: FirstOrderOracle,
    bounds: Sequence[tuple[float, float]],
    budget: int,
    seed: int,
    config: dict,
) -> np.ndarray:
    limits = np.asarray(bounds, dtype=np.float64)
    lower, upper = limits[:, 0], limits[:, 1]
    rng = np.random.default_rng(seed)
    x = np.zeros(len(bounds), dtype=np.float64)
    velocity = np.zeros_like(x)
    best_x = x.copy()
    best_value = float("inf")
    initial_step = float(config.get("initial_step", 0.08))
    momentum = float(config.get("momentum", 0.85))
    restart_every = max(1, int(config.get("restart_every", 700)))
    gradient_clip = max(float(config.get("gradient_clip", 1_000_000.0)), 1e-12)
    wall_seconds = {640: 60.0, 2560: 120.0, 10240: 210.0}.get(len(bounds), 30.0)
    deadline = time.perf_counter() + 0.94 * wall_seconds

    for iteration in range(budget):
        if time.perf_counter() >= deadline:
            break
        value, gradient = oracle.query(x)
        if np.isfinite(value) and value < best_value:
            best_value = value
            best_x = x.copy()

        grad = np.asarray(gradient, dtype=np.float64)
        grad_norm = float(np.linalg.norm(grad))
        if not np.isfinite(grad_norm):
            x = rng.uniform(lower, upper)
            velocity.fill(0.0)
            continue
        if grad_norm > gradient_clip:
            grad *= gradient_clip / grad_norm
            grad_norm = gradient_clip

        direction = grad / max(1.0, grad_norm)
        step = initial_step / np.sqrt(1.0 + iteration / 50.0)
        velocity = momentum * velocity - step * direction
        x = np.clip(x + velocity, lower, upper)

        if (iteration + 1) % restart_every == 0:
            radius = 1.5 / (1.0 + iteration / restart_every)
            x = np.clip(best_x + rng.normal(0.0, radius, size=x.shape), lower, upper)
            velocity.fill(0.0)

    return best_x

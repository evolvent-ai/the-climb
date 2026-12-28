"""Construct orthogonal complements and bounded random displacements."""

from __future__ import annotations

import numpy as np


def nullspace(rows, size):
    if not len(rows):
        return np.eye(size)
    return np.linalg.qr(np.asarray(rows).T, mode="complete")[0][:, len(rows) :].T.copy()


def scattering(frame, radius, rng, size=1.0):
    if not len(frame):
        return np.zeros(len(radius))
    ref = rng.uniform(-1, 1, len(radius)) * radius
    ref = frame @ ref @ frame
    ref *= size * np.sqrt(np.mean(radius**2) / max(1e-60, np.mean(ref**2)))
    for _ in range(16):
        ref = frame @ np.clip(ref, -radius, radius) @ frame
    return ref / max(1.0, np.max(abs(ref) / radius))

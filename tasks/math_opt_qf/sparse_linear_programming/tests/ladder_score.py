"""Deterministic higher-is-better ladder mapping, independent of LP execution."""

from __future__ import annotations

import math
from collections.abc import Mapping


def score_ladder(metric: float, references: Mapping[str, float], *,
                 tolerance: float, horizon: float = 1.0, gamma: float = 1.0) -> dict[str, float | int]:
    values = [float(references[name]) for name in ("baseline", "L1", "L2", "L3")]
    metric, tolerance, horizon, gamma = map(float, (metric, tolerance, horizon, gamma))
    if not all(math.isfinite(value) for value in [metric, tolerance, horizon, gamma, *values]):
        raise ValueError("ladder values must be finite")
    if not 0.0 <= metric <= 1.0 or tolerance < 0.0 or gamma <= 0.0 or horizon != 1.0:
        raise ValueError("invalid LP ladder metric, tolerance or theoretical bound")
    if not 0.0 <= values[0] or any(b - a <= tolerance for a, b in zip(values, values[1:] + [horizon])):
        raise ValueError("baseline, semantic rungs and horizon are not separated")

    progress = sum(min(1.0, max(0.0, (metric - lo) / (hi - lo)))
                   for lo, hi in zip(values, values[1:]))
    clears = {f"l{i}_clear": int(metric >= values[i] - tolerance) for i in (1, 2, 3)}
    horizon_index = (min(1.0, max(0.0, (metric - values[-1]) / (horizon - values[-1]))) ** gamma
                     if clears["l3_clear"] else 0.0)
    return {"reward": progress + horizon_index, "ladder_progress": progress,
            "horizon_index": horizon_index, **clears}

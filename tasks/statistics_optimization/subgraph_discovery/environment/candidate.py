"""Conservative starter: valid output shape with no anomaly declarations."""

from __future__ import annotations


def solve(instance: dict, seed: int, config: dict, evaluate_candidate) -> dict:
    del seed, config, evaluate_candidate
    return {"selected": [], "confidence": [0.0] * int(instance["n"])}

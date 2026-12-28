"""Editable starter. Replace this conservative baseline with your method."""

def solve(instance: dict, seed: int, config: dict) -> dict:
    del seed, config
    count = len(instance["contrasts"])
    return {"lower": [-10.0] * count, "upper": [10.0] * count}

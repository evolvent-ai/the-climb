"""Fixed input/output contract for route-adaptive conditional-independence tests."""

from __future__ import annotations

import math

VARIABLE_TYPES = {"continuous", "binary"}
Z_TYPES = {"continuous", "binary", "ordinal"}
MAX_ABS_VALUE = 1_000_000.0


def _is_finite_bounded(value: object) -> bool:
    numeric = float(value)
    return math.isfinite(numeric) and abs(numeric) <= MAX_ABS_VALUE


def _validate_population(
    population: object, name: str, *, require_y: bool
) -> tuple[int, int]:
    if not isinstance(population, dict):
        raise ValueError(f"{name} must be a mapping")
    if not require_y and "y" in population:
        raise ValueError(f"{name} must not contain y")
    x, z = population.get("x"), population.get("z")
    y = population.get("y") if require_y else None
    if (
        not isinstance(x, list)
        or not isinstance(z, list)
        or (require_y and not isinstance(y, list))
    ):
        raise ValueError(f"{name} arrays must be lists")
    if not 180 <= len(x) == len(z) <= 280 or (require_y and len(y) != len(x)):
        raise ValueError(f"{name} must contain 180..280 aligned rows")
    if not z or not isinstance(z[0], list) or not 4 <= len(z[0]) <= 32:
        raise ValueError(f"{name}.z has invalid width")
    d = len(z[0])
    for value in (x + y if require_y else x):
        if not _is_finite_bounded(value):
            raise ValueError(f"{name} contains a non-finite or out-of-range value")
    for row in z:
        if not isinstance(row, list) or len(row) != d:
            raise ValueError(f"{name}.z must be rectangular")
        if any(not _is_finite_bounded(value) for value in row):
            raise ValueError(f"{name}.z contains a non-finite or out-of-range value")
    return len(x), d


def validate_instance(instance: dict) -> tuple[int, int]:
    if not isinstance(instance, dict):
        raise ValueError("instance must be a mapping")
    _, source_d = _validate_population(
        instance.get("source"), "source", require_y=False
    )
    target_n, target_d = _validate_population(
        instance.get("target"), "target", require_y=True
    )
    if source_d != target_d:
        raise ValueError("source and target feature dimensions differ")
    alpha = float(instance.get("alpha", -1.0))
    if not 0.005 <= alpha <= 0.20:
        raise ValueError("alpha must be in [0.005, 0.20]")
    feature_types = instance.get("feature_types")
    if not isinstance(feature_types, dict):
        raise ValueError("feature_types must be a mapping")
    if feature_types.get("x") not in VARIABLE_TYPES:
        raise ValueError("feature_types.x is invalid")
    if feature_types.get("y") not in VARIABLE_TYPES:
        raise ValueError("feature_types.y is invalid")
    z_types = feature_types.get("z")
    if (
        not isinstance(z_types, list)
        or len(z_types) != target_d
        or any(value not in Z_TYPES for value in z_types)
    ):
        raise ValueError("feature_types.z is invalid")
    budget = int(instance.get("generator_budget", -1))
    if not 0 <= budget <= 131_072:
        raise ValueError("generator_budget is invalid")
    return target_n, target_d


def normalize_output(
    instance: dict, output: object, *, generator_calls: int = 0
) -> dict:
    validate_instance(instance)
    if not isinstance(output, dict):
        raise ValueError("solve() must return a mapping")
    p_value = float(output.get("p_value", float("nan")))
    if not math.isfinite(p_value) or not 0.0 <= p_value <= 1.0:
        raise ValueError("p_value must be finite and in [0, 1]")
    calls = int(generator_calls)
    if not 0 <= calls <= int(instance["generator_budget"]):
        raise ValueError("trusted generator call count is invalid")
    return {"status": "ok", "p_value": p_value, "generator_calls": calls}

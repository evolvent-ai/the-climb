"""Fixed instance and interval-output contract."""

from __future__ import annotations

import math


MODEL_FAMILIES = {"linear"}
DEPENDENCE_KINDS = {"iid"}
SCIENTIFIC_LEVEL = 3
TARGET_COUNT = 6


def _finite_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def validate_instance(instance: dict) -> tuple[int, int, int]:
    if not isinstance(instance, dict):
        raise TypeError("instance must be an object")
    x = instance.get("x")
    observed = instance.get("observed")
    y = instance.get("y")
    if not isinstance(x, list) or not 100 <= len(x) <= 192:
        raise ValueError("x row count is outside the supported range")
    n = len(x)
    if not isinstance(x[0], list) or not 256 <= len(x[0]) <= 500:
        raise ValueError("x column count is outside the supported range")
    p = len(x[0])
    if p <= n:
        raise ValueError("the task requires p > n")
    if not isinstance(observed, list) or len(observed) != n or not isinstance(y, list) or len(y) != n:
        raise ValueError("observed and y must align with x")
    for row, mask in zip(x, observed, strict=True):
        if not isinstance(row, list) or not isinstance(mask, list) or len(row) != p or len(mask) != p:
            raise ValueError("x and observed must be rectangular and aligned")
        if any(not _finite_number(value) for value in row):
            raise ValueError("x must contain finite numbers")
        if any(value not in (0, 1, False, True) for value in mask):
            raise ValueError("observed must be binary")
        if any(not bool(flag) and abs(float(value)) > 1e-12 for value, flag in zip(row, mask, strict=True)):
            raise ValueError("masked covariates must be zero-filled")
    if any(not _finite_number(value) for value in y):
        raise ValueError("y must contain finite numbers")
    family = instance.get("model_family")
    if family not in MODEL_FAMILIES:
        raise ValueError("unsupported model_family")
    if any(not all(bool(value) for value in mask[:3]) for mask in observed):
        raise ValueError("the three MAR anchor covariates must be observed")

    contrasts = instance.get("contrasts")
    if not isinstance(contrasts, list) or len(contrasts) != TARGET_COUNT:
        raise ValueError("exactly six contrasts are required")
    for contrast in contrasts:
        if not isinstance(contrast, dict):
            raise ValueError("contrast entries must be objects")
        indices = contrast.get("indices")
        weights = contrast.get("weights")
        if (
            not isinstance(indices, list)
            or not isinstance(weights, list)
            or not 1 <= len(indices) <= 3
            or len(indices) != len(weights)
        ):
            raise ValueError("contrast indices and weights are malformed")
        if any(isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < p for index in indices):
            raise ValueError("contrast index is outside x")
        if len(set(indices)) != len(indices):
            raise ValueError("contrast indices must be distinct")
        if any(not _finite_number(weight) or abs(float(weight)) > 4.0 for weight in weights):
            raise ValueError("contrast weights must be finite and bounded")
        if sum(abs(float(weight)) for weight in weights) <= 1e-12:
            raise ValueError("contrast cannot be zero")

    dependence = instance.get("dependence")
    if not isinstance(dependence, dict) or dependence.get("kind") not in DEPENDENCE_KINDS:
        raise ValueError("invalid dependence declaration")
    groups = dependence.get("groups")
    if not isinstance(groups, list) or len(groups) != n:
        raise ValueError("dependence groups must align with rows")
    if any(isinstance(group, bool) or not isinstance(group, int) or group < 0 for group in groups):
        raise ValueError("dependence groups must be nonnegative integers")
    alpha = instance.get("alpha")
    if not _finite_number(alpha) or abs(float(alpha) - 0.05) > 1e-12:
        raise ValueError("alpha must equal the preregistered familywise level 0.05")
    return n, p, len(contrasts)


def normalize_output(instance: dict, raw) -> dict:
    _, _, count = validate_instance(instance)
    if not isinstance(raw, dict) or set(raw) != {"lower", "upper"}:
        raise ValueError("output must contain exactly lower and upper")
    lower = raw["lower"]
    upper = raw["upper"]
    if not isinstance(lower, list) or not isinstance(upper, list) or len(lower) != count or len(upper) != count:
        raise ValueError("interval endpoints must align with contrasts")
    normalized_lower: list[float] = []
    normalized_upper: list[float] = []
    for left, right in zip(lower, upper, strict=True):
        if not _finite_number(left) or not _finite_number(right):
            raise ValueError("interval endpoints must be finite")
        left_value, right_value = float(left), float(right)
        if left_value > right_value or right_value - left_value > 100.0:
            raise ValueError("interval endpoints are reversed or too wide")
        normalized_lower.append(left_value)
        normalized_upper.append(right_value)
    return {"status": "ok", "lower": normalized_lower, "upper": normalized_upper}

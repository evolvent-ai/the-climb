"""Public input and output shapes for threshold discovery under shift."""
from __future__ import annotations
import math

Q_LEVELS = (0.05, 0.10)
FEATURE_KEYS = ("training_x", "calibration_x", "acquisition_x", "target_x")


def validate_instance(instance: dict) -> int:
    if not isinstance(instance, dict):
        raise ValueError("instance must be an object")
    width = None
    sizes = {}
    for name in FEATURE_KEYS:
        matrix = instance[name]
        if not isinstance(matrix, list) or not 20 <= len(matrix) <= 4096:
            raise ValueError("feature matrices need 20 to 4096 rows")
        sizes[name] = len(matrix)
        for row in matrix:
            if not isinstance(row, list) or not 2 <= len(row) <= 64:
                raise ValueError("feature dimension must be in [2,64]")
            if width is None:
                width = len(row)
            if len(row) != width or not all(math.isfinite(float(v)) for v in row):
                raise ValueError("feature matrices must be finite and aligned")
    for name, feature in (("training_y", "training_x"), ("calibration_y", "calibration_x")):
        values = instance[name]
        if not isinstance(values, list) or len(values) != sizes[feature] or not all(math.isfinite(float(v)) for v in values):
            raise ValueError("labels must be finite and aligned")
    if not math.isfinite(float(instance["outcome_threshold"])):
        raise ValueError("threshold must be finite")
    if instance["label_budget"] != 0 or tuple(instance["q_levels"]) != Q_LEVELS:
        raise ValueError("zero target labels and two fixed FDR levels are required")
    return sizes["target_x"]


def normalize_output(instance: dict, output: object) -> dict:
    n_target = len(instance["target_x"])
    if not isinstance(output, dict) or set(output) != {"selected"}:
        raise ValueError("solve must return exactly one selected mapping")
    decisions = output["selected"]
    if not isinstance(decisions, dict) or set(decisions) != {"0.05", "0.10"}:
        raise ValueError("both fixed FDR operating points are required")
    normalized = {}
    for q, indices in decisions.items():
        if not isinstance(indices, list) or len(indices) > n_target:
            raise ValueError("selected indices must be a bounded list")
        if any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < n_target for i in indices):
            raise ValueError("selected indices must be valid integer row indices")
        if len(set(indices)) != len(indices):
            raise ValueError("duplicate selections are invalid")
        normalized[q] = sorted(indices)
    return {"status": "ok", "selected": normalized}

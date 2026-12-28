"""Fixed graph and output contract shared by public and hidden execution."""

from __future__ import annotations

import math

import numpy as np

CALIBRATION_MODES = {"conditional_randomization"}


def _basic_fields(instance: dict) -> tuple[int, float, int]:
    if not isinstance(instance, dict):
        raise ValueError("instance must be a mapping")
    n = instance.get("n")
    if type(n) is not int or not 24 <= n <= 2000:
        raise ValueError("n must be an integer in [24, 2000]")
    alpha = float(instance.get("alpha", -1.0))
    if not math.isfinite(alpha) or not 0.001 <= alpha <= 0.25:
        raise ValueError("alpha must be in [0.001, 0.25]")
    search_budget = instance.get("search_budget")
    if type(search_budget) is not int or not 1 <= search_budget <= 4:
        raise ValueError("search_budget must be an integer in [1, 4]")
    return n, alpha, search_budget


def _validate_edges(edges, n: int, field: str) -> None:
    if not isinstance(edges, list) or len(edges) > n * (n - 1) // 2:
        raise ValueError(f"{field} must be a simple undirected edge list")
    seen: set[tuple[int, int]] = set()
    for edge in edges:
        if not isinstance(edge, list) or len(edge) != 2:
            raise ValueError(f"each {field} entry must contain two vertices")
        u, v = edge
        if type(u) is not int or type(v) is not int or not 0 <= u < v < n:
            raise ValueError(f"{field} must contain sorted vertex pairs with u < v")
        if (u, v) in seen:
            raise ValueError(f"{field} must not contain duplicates")
        seen.add((u, v))


def validate_instance(instance: dict) -> int:
    n, _, _ = _basic_fields(instance)
    _validate_edges(instance.get("edges"), n, "edges")
    inference_edges = instance.get("inference_edges")
    _validate_edges(inference_edges, n, "inference_edges")
    mask_seed = instance.get("selection_mask_seed")
    if type(mask_seed) is not int or not 0 <= mask_seed < 2**63:
        raise ValueError("selection_mask_seed must be a nonnegative 63-bit integer")
    mask_rng = np.random.default_rng(mask_seed)
    selection_upper = np.triu(mask_rng.random((n, n)) < 0.5, 1)
    def check_split(edges: list, visible: bool) -> None:
        pairs = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        if len(pairs) and np.any(selection_upper[pairs[:, 0], pairs[:, 1]] != visible):
            raise ValueError("graph edges do not respect the preregistered dyad split")

    check_split(instance["edges"], True)
    check_split(inference_edges, False)
    background_edges = instance.get("background_edges")
    if not isinstance(background_edges, list) or len(background_edges) != 8:
        raise ValueError("background_edges must contain eight null graph replicates")
    for index, replicate in enumerate(background_edges):
        _validate_edges(replicate, n, f"background_edges[{index}]")
        check_split(replicate, True)
    calibration_edges = instance.get("calibration_edges")
    if calibration_edges is not None:
        raise ValueError("aligned anomalous calibration graphs are not permitted")
    calibration_background_edges = instance.get("calibration_background_edges")
    if not isinstance(calibration_background_edges, list) or len(calibration_background_edges) != 8:
        raise ValueError("calibration_background_edges must contain eight null graph replicates")
    for index, replicate in enumerate(calibration_background_edges):
        _validate_edges(replicate, n, f"calibration_background_edges[{index}]")
        check_split(replicate, False)
    calibration_seed = instance.get("calibration_seed")
    if type(calibration_seed) is not int or not 0 <= calibration_seed < 2**63:
        raise ValueError("calibration_seed must be a nonnegative 63-bit integer")
    attributes = instance.get("attributes")
    if not isinstance(attributes, list) or len(attributes) != n:
        raise ValueError("attributes must have one row per vertex")
    dimensions = None
    for row in attributes:
        if not isinstance(row, list) or not 0 <= len(row) <= 8:
            raise ValueError("attribute rows must contain at most eight values")
        if dimensions is None:
            dimensions = len(row)
        if len(row) != dimensions:
            raise ValueError("attribute rows must have equal length")
        if any(
            not math.isfinite(float(value)) or abs(float(value)) > 1e6 for value in row
        ):
            raise ValueError("attributes must be finite and bounded")
    mode = instance.get("calibration_mode")
    if mode not in CALIBRATION_MODES:
        raise ValueError("unknown calibration mode")
    known_probability = instance.get("known_edge_probability")
    if known_probability is not None:
        raise ValueError(
            "unknown-background instances must not reveal an ER probability"
        )
    return n


def normalize_output(instance: dict, output) -> dict:
    n, alpha, _ = _basic_fields(instance)
    if not isinstance(output, dict):
        raise ValueError("solve() must return a mapping")
    selected = output.get("selected")
    confidence = output.get("confidence")
    if not isinstance(selected, list) or len(selected) > n:
        raise ValueError("selected must be a list no longer than n")
    if any(type(value) is not int or not 0 <= value < n for value in selected):
        raise ValueError("selected contains an invalid vertex")
    if len(set(selected)) != len(selected):
        raise ValueError("selected contains duplicates")
    if not isinstance(confidence, list) or len(confidence) != n:
        raise ValueError("confidence must contain one value per vertex")
    normalized_confidence = []
    for value in confidence:
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError("confidence values must be finite and in [0, 1]")
        normalized_confidence.append(number)
    threshold = 1.0 - alpha
    implied = {
        index for index, value in enumerate(normalized_confidence) if value >= threshold
    }
    if implied != set(selected):
        raise ValueError("selected must equal confidence-thresholded vertices")
    return {
        "status": "ok",
        "selected": sorted(selected),
        "confidence": normalized_confidence,
    }

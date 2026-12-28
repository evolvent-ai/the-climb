"""Starter: source-assisted cross-fitted linear covariance test."""

from __future__ import annotations

import math

import numpy as np


def _design(z: np.ndarray) -> np.ndarray:
    return np.column_stack((np.ones(len(z)), z))


def _residual(
    target_values: np.ndarray,
    target_z: np.ndarray,
    folds: int,
    binary: bool,
    source_values: np.ndarray | None = None,
    source_z: np.ndarray | None = None,
) -> np.ndarray:
    target_design = _design(target_z)
    source_design = None if source_z is None else _design(source_z)
    residual = np.empty(len(target_values), dtype=np.float64)
    fold_ids = np.arange(len(target_values)) % folds
    for fold in range(folds):
        test = fold_ids == fold
        if source_values is not None and source_design is not None:
            design = np.vstack((target_design[~test], 0.45 * source_design))
            values = np.concatenate((target_values[~test], 0.45 * source_values))
        else:
            design = target_design[~test]
            values = target_values[~test]
        coefficient = np.linalg.solve(
            design.T @ design + 0.20 * np.eye(design.shape[1]), design.T @ values
        )
        fitted = target_design[test] @ coefficient
        if binary:
            fitted = np.clip(fitted, 0.03, 0.97)
        residual[test] = target_values[test] - fitted
    return residual


def _pvalue(values: np.ndarray) -> float:
    statistic = (
        math.sqrt(len(values))
        * float(np.mean(values))
        / max(float(np.std(values, ddof=1)), 1e-12)
    )
    return min(1.0, math.erfc(abs(statistic) / math.sqrt(2.0)))


def solve(instance: dict, seed: int, config: dict, generator) -> dict:
    del seed, generator
    source, target = instance["source"], instance["target"]
    source_z = np.asarray(source["z"], dtype=np.float64)
    target_z = np.asarray(target["z"], dtype=np.float64)
    folds = max(2, min(int(config.get("folds", 3)), 8))
    rx = _residual(
        np.asarray(target["x"], dtype=np.float64),
        target_z,
        folds,
        instance["feature_types"]["x"] == "binary",
        np.asarray(source["x"], dtype=np.float64),
        source_z,
    )
    ry = _residual(
        np.asarray(target["y"], dtype=np.float64),
        target_z,
        folds,
        instance["feature_types"]["y"] == "binary",
    )
    return {"p_value": min(1.0, 10.0 * _pvalue(rx * ry))}

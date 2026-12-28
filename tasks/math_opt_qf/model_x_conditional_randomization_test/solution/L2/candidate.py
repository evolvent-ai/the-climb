"""Shift-compatible omnibus model-X conditional randomization test."""

from __future__ import annotations

import numpy as np


def _basis(z: np.ndarray, z_types: list[str]) -> np.ndarray:
    columns = [np.ones(len(z)), *[z[:, index] for index in range(z.shape[1])]]
    continuous = [index for index, kind in enumerate(z_types) if kind == "continuous"]
    columns.extend(z[:, index] ** 2 for index in continuous[:12])
    columns.extend(np.sin(z[:, index]) for index in continuous[:8])
    active = list(range(min(z.shape[1], 6)))
    columns.extend(
        z[:, left] * z[:, right]
        for offset, left in enumerate(active)
        for right in active[offset + 1 :]
    )
    return np.column_stack(columns)


def _ridge_fit(
    design: np.ndarray,
    values: np.ndarray,
    binary: bool,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    ridge = 0.12 * np.eye(design.shape[1])
    observation_weight = (
        np.ones(len(values), dtype=np.float64)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64)
    )
    if not binary:
        return np.linalg.solve(
            design.T @ (observation_weight[:, None] * design) + ridge,
            design.T @ (observation_weight * values),
        )
    coefficient = np.zeros(design.shape[1], dtype=np.float64)
    for _ in range(10):
        linear = np.clip(design @ coefficient, -8.0, 8.0)
        fitted = 1.0 / (1.0 + np.exp(-linear))
        variance = np.maximum(fitted * (1.0 - fitted), 0.03)
        weights = observation_weight * variance
        working = linear + (values - fitted) / variance
        updated = np.linalg.solve(
            design.T @ (weights[:, None] * design) + ridge,
            design.T @ (weights * working),
        )
        if float(np.linalg.norm(updated - coefficient)) <= 1e-7:
            coefficient = updated
            break
        coefficient = updated
    return coefficient


def _outcome_residuals(instance: dict) -> tuple[np.ndarray, ...]:
    source = instance["source"]
    target = instance["target"]
    z_types = list(instance["feature_types"]["z"])
    source_z = np.asarray(source["z"], dtype=np.float64)
    target_z = np.asarray(target["z"], dtype=np.float64)
    source_y = np.asarray(source["y"], dtype=np.float64)
    target_y = np.asarray(target["y"], dtype=np.float64)
    source_design = _basis(source_z, z_types)
    target_design = _basis(target_z, z_types)
    pooled_design = np.vstack((target_design, source_design))
    pooled_values = np.concatenate((target_y, source_y))
    # Give source observations one quarter of the target weight.  Expressing
    # this as an explicit likelihood/least-squares weight is essential for a
    # binary outcome: scaling a Bernoulli response itself would no longer be a
    # valid logistic fit.
    pooled_weight = np.concatenate(
        (np.ones(len(target_y)), np.full(len(source_y), 0.25))
    )
    y_binary = instance["feature_types"]["y"] == "binary"
    coefficient = _ridge_fit(
        pooled_design, pooled_values, y_binary, pooled_weight
    )
    # Under the declared L2 contract P(Y | Z) is invariant and the source and
    # target samples may therefore be pooled for the outcome nuisance fit.
    # Keeping a single declared route avoids the route-selection uncertainty
    # that is intentionally reserved for a later extension.
    fitted = target_design @ coefficient
    if y_binary:
        fitted = 1.0 / (1.0 + np.exp(-np.clip(fitted, -8.0, 8.0)))
        fitted = np.clip(fitted, 0.03, 0.97)
        residual = (target_y - fitted) / np.sqrt(
            np.maximum(fitted * (1.0 - fitted), 0.04)
        )
    else:
        residual = target_y - fitted
    residuals = (residual,)
    return tuple(residual - float(np.mean(residual)) for residual in residuals)


def _target_x_nuisance(instance: dict) -> tuple[np.ndarray, np.ndarray]:
    """Fit the invariant P(X|Z) nuisance on source data only."""

    source = instance["source"]
    target = instance["target"]
    z_types = list(instance["feature_types"]["z"])
    source_design = _basis(np.asarray(source["z"], dtype=np.float64), z_types)
    target_design = _basis(np.asarray(target["z"], dtype=np.float64), z_types)
    source_x = np.asarray(source["x"], dtype=np.float64)
    binary = instance["feature_types"]["x"] == "binary"
    coefficient = _ridge_fit(source_design, source_x, binary)
    fitted = target_design @ coefficient
    if binary:
        fitted = 1.0 / (1.0 + np.exp(-np.clip(fitted, -8.0, 8.0)))
        fitted = np.clip(fitted, 0.03, 0.97)
        scale = np.sqrt(np.maximum(fitted * (1.0 - fitted), 0.04))
    else:
        source_fitted = source_design @ coefficient
        squared_residual = (source_x - source_fitted) ** 2
        variance_coefficient = _ridge_fit(
            source_design, squared_residual, False
        )
        target_variance = target_design @ variance_coefficient
        scale = np.sqrt(np.clip(target_variance, 0.09, 9.0))
    return fitted, scale


def _x_residual(
    values: np.ndarray, fitted: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    return (np.asarray(values, dtype=np.float64) - fitted) / scale


def _features(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    centered = values - float(np.mean(values))
    magnitude = np.abs(centered)
    columns = (
        centered,
        centered**2,
        np.sign(centered) * np.sqrt(magnitude),
        magnitude,
        (magnitude > 0.75).astype(np.float64),
        (magnitude > float(np.quantile(magnitude, 0.65))).astype(np.float64),
    )
    normalized = []
    for column in columns:
        column = column - float(np.mean(column))
        norm = float(np.linalg.norm(column))
        if norm > 1e-10:
            normalized.append(column / norm)
    return (
        np.column_stack(normalized)
        if normalized
        else np.zeros((len(values), 1), dtype=np.float64)
    )


def _statistic(
    x: np.ndarray,
    residuals_y: tuple[np.ndarray, ...],
    fitted_x: np.ndarray,
    x_scale: np.ndarray,
) -> float:
    x_features = _features(_x_residual(x, fitted_x, x_scale))
    y_features = np.column_stack([_features(residual) for residual in residuals_y])
    return float(np.max(np.abs(x_features.T @ y_features)))


def solve(instance: dict, seed: int, config: dict, generator) -> dict:
    del seed
    target = instance["target"]
    target_z = np.asarray(target["z"], dtype=np.float64)
    observed_x = np.asarray(target["x"], dtype=np.float64)
    residuals_y = _outcome_residuals(instance)
    fitted_x, x_scale = _target_x_nuisance(instance)
    maximum = max(1, int(instance["generator_budget"]) // len(target_z))
    requested = int(config.get("crt_draws", 29))
    draws = min(maximum, max(1, requested))
    route = str(instance.get("declared_generator_route", "nonlinear"))
    randomized_x = generator.sample_x(route, target_z, draws)
    observed = _statistic(observed_x, residuals_y, fitted_x, x_scale)
    exceedances = sum(
        _statistic(randomized_x[index], residuals_y, fitted_x, x_scale) >= observed
        for index in range(draws)
    )
    # Finite-Monte-Carlo rank p-value; the +1 correction is part of the CRT.
    return {"p_value": (1.0 + exceedances) / (draws + 1.0)}

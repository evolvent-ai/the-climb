"""Pooled model-X CRT with adaptive outcome regression and robust scores.

The two samples have the same population law. Conditional on all their Y, Z,
the outcome weights are fixed. Under independence the observed standardized
X and the local redraws are then exchangeable, even with a misspecified
outcome model. We rank the entire omnibus statistic, including its maximum.
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np


def _model_x(z: np.ndarray, model: dict) -> tuple[np.ndarray, np.ndarray]:
    """Public exact conditional mean and standard deviation, in row order."""
    transformed = np.clip(z, -4.0, 4.0)
    coefficients = np.asarray(model["ax"], dtype=float)
    if coefficients.shape != (z.shape[1],) or not np.all(np.isfinite(coefficients)):
        raise ValueError("Invalid model-X coefficients")
    mean = transformed @ coefficients
    if model.get("nonlinear", False):
        mean += 0.55 * np.sin(transformed[:, 0])
        mean += 0.30 * transformed[:, 1] * transformed[:, 2]
    scale = 0.65 + 0.18 * np.minimum(np.abs(z[:, 0]), 2.5)
    return mean, scale


def _standardize(columns: np.ndarray) -> np.ndarray:
    centered = columns - columns.mean(axis=0)
    return centered / np.maximum(centered.std(axis=0), 1e-10)


def _ridge_residual(design: np.ndarray, response: np.ndarray) -> np.ndarray:
    """Fit centered columns with adaptive ridge penalties for sparse signals."""
    n, p = design.shape
    gram = design.T @ design
    rhs = design.T @ response
    pilot = np.linalg.solve(gram + np.eye(p), rhs)
    error = response - design @ pilot
    noise = max((error @ error) / max(1, n - p - 1), 1e-16)
    # Scale the penalty by the pilot effect size with a noise-dependent floor.
    penalty = noise / (pilot**2 + noise / (4 * n))
    beta = np.linalg.solve(gram + np.diag(penalty), rhs)
    return response - design @ beta


def _outcome_weights(y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Estimate the conditional mean and a regularized inverse variance."""
    covariates = np.clip(_standardize(z), -4.0, 4.0)
    design = _standardize(np.column_stack((covariates, covariates**2)))
    residual = _ridge_residual(design, y - y.mean())
    squared = residual**2
    average = squared.mean()
    if average <= 1e-16:
        return np.zeros_like(y)
    # Squared residuals are noisy. Shrink their regression on absolute
    # covariates towards a common variance and cap individual leverage.
    deviations = _standardize(np.abs(covariates))
    gram = deviations.T @ deviations + 2 * len(y) * np.eye(z.shape[1])
    beta = np.linalg.solve(gram, deviations.T @ (squared - average))
    variance = average + deviations @ beta
    variance = np.clip(variance, 0.5 * average, 2.0 * average)
    weights = residual / variance
    return weights - weights.mean()


def _statistic(u: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Largest absolute association with location, spread or concentration."""

    def score(feature: np.ndarray) -> np.ndarray:
        centered = feature - feature.mean(axis=1, keepdims=True)
        norm = np.sqrt(np.einsum("ij,ij->i", centered, centered))
        inner = np.einsum("ij,j->i", centered, weights)
        return np.abs(inner) / np.maximum(norm, 1e-12)

    location = score(np.clip(u, -1.5, 1.5))
    spread = score(u**2)
    median = NormalDist().inv_cdf(0.75)  # Population median of |N(0, 1)|.
    concentration = score(np.clip(np.abs(u) - median, -median / 2, median / 2))
    # Give modest extra weight to changes in concentration close to the
    # median, where the squared feature is relatively insensitive.
    return np.maximum.reduce((location, spread, 1.25 * concentration))


def solve(instance: dict, seed: int, config: dict, generator) -> dict:
    del config, generator  # Fixed CRT with local sampling from the public law.
    source, target = instance["source"], instance["target"]
    z = np.vstack((source["z"], target["z"]), dtype=float)
    y = np.concatenate((source["y"], target["y"]), dtype=float)
    x = np.concatenate((source["x"], target["x"]), dtype=float)
    try:
        location, scale = _model_x(z, instance["known_model_x"])
    except (KeyError, ValueError, TypeError):
        # Outside the formal task, the broad input contract permits a missing
        # model. An estimated conditional law would void the rank argument.
        return {"p_value": 1.0}
    weights = _outcome_weights(y, z)

    # Transform all rows together so ties get identical arithmetic.
    draws = 399
    samples = np.empty((draws + 1, len(x)))
    samples[0] = x
    rng = np.random.default_rng(seed)
    samples[1:] = location + scale * rng.standard_normal((draws, len(x)))
    statistics = _statistic((samples - location) / scale, weights)
    exceedances = int(np.count_nonzero(statistics[1:] >= statistics[0]))
    return {"p_value": (1.0 + exceedances) / (draws + 1.0)}

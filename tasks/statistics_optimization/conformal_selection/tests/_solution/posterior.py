"""Posterior predictive threshold discovery with covariate-shift invariance.

The conditional response likelihood is shared by source and target.  Averaging
over response models and coefficients accounts for uncertainty in the tail.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, logsumexp, stdtr


def _prior(d, radius, intercept, intercept_sd):
    mean = np.zeros(d + 1)
    mean[0] = intercept
    precision = np.full(d + 1, d / radius**2)
    precision[0] = 1.0 / intercept_sd**2
    return mean, precision


def _glm_terms(eta, y, kind):
    if kind == "binary":
        p = expit(eta)
        loss = np.logaddexp(0, eta) - y * eta
        return loss, p - y, p * (1 - p)
    clipped = np.clip(eta, -4.0, 3.0)
    rate = np.exp(clipped)
    active = (eta > -4.0) & (eta < 3.0)
    return rate - y * clipped, (rate - y) * active, rate * active


def _fit_glm(x, y, offset, mean, precision, kind, initial=None):
    b = mean.copy() if initial is None else initial.copy()
    diagonal = np.diag(precision)
    for _ in range(35):
        eta = x @ b + offset
        loss, derivative, weight = _glm_terms(eta, y, kind)
        delta = b - mean
        objective = loss.sum() + 0.5 * np.dot(precision * delta, delta)
        gradient = x.T @ derivative + precision * delta
        hessian = x.T @ (weight[:, None] * x) + diagonal
        factor = cho_factor(hessian, check_finite=False)
        step = cho_solve(factor, gradient, check_finite=False)
        if np.max(np.abs(step)) < 1e-7:
            break
        length = 1.0
        for _ in range(20):
            proposed = b - length * step
            new_delta = proposed - mean
            new_loss = _glm_terms(x @ proposed + offset, y, kind)[0].sum()
            new_objective = new_loss + 0.5 * np.dot(precision * new_delta, new_delta)
            if new_objective <= objective + 1e-9:
                b = proposed
                break
            length *= 0.5
        if length * np.max(np.abs(step)) < 1e-7:
            break
    eta = x @ b + offset
    loss, _, weight = _glm_terms(eta, y, kind)
    hessian = x.T @ (weight[:, None] * x) + diagonal
    factor = cho_factor(hessian, check_finite=False)
    covariance = cho_solve(factor, np.eye(x.shape[1]), check_finite=False)
    delta = b - mean
    evidence = (-loss.sum() - 0.5 * np.dot(precision * delta, delta)
                - np.log(np.diag(factor[0])).sum() + 0.5 * np.log(precision).sum())
    variance = np.sum((x @ covariance) * x, axis=1)
    third = weight * (1.0 - 2.0 * expit(eta)) if kind == "binary" else weight
    correction = -0.5 * (covariance @ (x.T @ (third * variance)))
    return b, covariance, evidence, correction


def _screen_offsets(x, y, offsets, fit, mean, precision, kind):
    b, covariance, _, _ = fit
    eta = x @ b
    weight = _glm_terms(eta, y, kind)[2]
    adjustments = covariance @ (x.T @ (weight[:, None] * offsets))
    adjusted_b = b[:, None] - adjustments
    predictions = x @ adjusted_b + offsets
    losses = _glm_terms(predictions, y[:, None], kind)[0].sum(axis=0)
    delta = adjusted_b - mean[:, None]
    scores = -losses - 0.5 * np.sum(precision[:, None] * delta**2, axis=0)
    return scores, adjusted_b


def _quadrature(config):
    nodes, weights = np.polynomial.hermite.hermgauss(int(config.get("quadrature_nodes", 12)))
    return nodes * np.sqrt(2.0), weights / np.sqrt(np.pi)


def _predict_glm(z, offset, fit, kind, nodes, weights, config):
    b, covariance, _, correction = fit
    location = z @ (b + float(config.get("posterior_mean_correction", 1.0)) * correction) + offset
    variance = np.maximum(np.sum((z @ covariance) * z, axis=1), 0)
    eta = location[:, None] + np.sqrt(variance)[:, None] * nodes
    if kind == "binary":
        probability = expit(eta)
    else:
        rate = np.exp(np.clip(eta, -4.0, 3.0))
        probability = -np.expm1(-rate) - rate * np.exp(-rate)
    return probability @ weights


def _binary_probabilities(raw_x, y, raw_z, config):
    n, d = raw_x.shape
    x = np.column_stack((np.ones(n), raw_x))
    z = np.column_stack((np.ones(len(raw_z)), raw_z))
    nodes, weights = _quadrature(config)
    mean, precision = _prior(d, float(config.get("binary_radius", 3.0)), -0.25,
                             float(config.get("binary_intercept_sd", 0.18)))
    base = _fit_glm(x, y, 0.0, mean, precision, "binary")
    fits = [(base[2], _predict_glm(z, 0.0, base, "binary", nodes, weights, config))]

    sine_x, cosine_x = 1.2 * np.sin(raw_x), 0.8 * np.cos(raw_x)
    sine_z, cosine_z = 1.2 * np.sin(raw_z), 0.8 * np.cos(raw_z)
    smooth_pairs = [(a, b) for b in range(d) for a in range(d) if a != b]
    offsets = np.column_stack([sine_x[:, a] + cosine_x[:, b] for a, b in smooth_pairs])
    smooth_scores, smooth_initial = _screen_offsets(x, y, offsets, base, mean, precision, "binary")
    cosine_scores = np.asarray([logsumexp(smooth_scores[b * (d - 1):(b + 1) * (d - 1)]) for b in range(d)])
    keep_cos = set(np.argsort(cosine_scores)[-int(config.get("smooth_candidates", 3)):].tolist())
    smooth_mean, smooth_precision = _prior(d, float(config.get("smooth_radius", 1.95)), -0.1625,
                                           float(config.get("smooth_intercept_sd", 0.117)))
    smooth_log_prior = -np.log(d * (d - 1))
    for j, (a, b) in enumerate(smooth_pairs):
        if b not in keep_cos:
            continue
        fit = _fit_glm(x, y, offsets[:, j], smooth_mean, smooth_precision, "binary", smooth_initial[:, j])
        prediction = _predict_glm(z, sine_z[:, a] + cosine_z[:, b], fit, "binary", nodes, weights, config)
        fits.append((fit[2] + smooth_log_prior, prediction))

    pairs = [(a, b) for a in range(d) for b in range(a + 1, d)]
    offsets = np.column_stack([0.9 * raw_x[:, a] * raw_x[:, b] for a, b in pairs])
    scores, initial = _screen_offsets(x, y, offsets, base, mean, precision, "binary")
    keep = np.argsort(scores)[-int(config.get("interaction_candidates", 3)):]
    tanh_x, tanh_z = -0.5 * np.tanh(raw_x), -0.5 * np.tanh(raw_z)
    interaction_log_prior = -np.log(len(pairs) * max(d - 2, 1))
    for j in keep:
        a, b = pairs[j]
        for c in range(d):
            if c == a or c == b:
                continue
            offset = offsets[:, j] + tanh_x[:, c]
            fit = _fit_glm(x, y, offset, mean, precision, "binary", initial[:, j])
            prediction = _predict_glm(z, 0.9 * raw_z[:, a] * raw_z[:, b] + tanh_z[:, c],
                                      fit, "binary", nodes, weights, config)
            fits.append((fit[2] + interaction_log_prior, prediction))
    log_weights = np.asarray([fit[0] for fit in fits])
    posterior_weights = np.exp(log_weights - logsumexp(log_weights))
    return posterior_weights @ np.asarray([fit[1] for fit in fits])


def _count_probabilities(raw_x, y, raw_z, config):
    n, d = raw_x.shape
    x = np.column_stack((np.ones(n), raw_x))
    z = np.column_stack((np.ones(len(raw_z)), raw_z))
    nodes, weights = _quadrature(config)
    mean, precision = _prior(d, float(config.get("count_radius", 1.2)), 0.1,
                             float(config.get("count_intercept_sd", 0.072)))
    base = _fit_glm(x, y, 0.0, mean, precision, "count")
    pairs = [(a, b) for a in range(d) for b in range(a + 1, d)]
    offsets = np.column_stack([0.36 * raw_x[:, a] * raw_x[:, b] for a, b in pairs])
    scores, initial = _screen_offsets(x, y, offsets, base, mean, precision, "count")
    keep = np.argsort(scores)[-int(config.get("count_candidates", 3)):]
    tanh_x, tanh_z = -0.2 * np.tanh(raw_x), -0.2 * np.tanh(raw_z)
    fits = []
    for j in keep:
        a, b = pairs[j]
        for c in range(d):
            if c == a or c == b:
                continue
            offset = offsets[:, j] + tanh_x[:, c]
            fit = _fit_glm(x, y, offset, mean, precision, "count", initial[:, j])
            prediction = _predict_glm(z, 0.36 * raw_z[:, a] * raw_z[:, b] + tanh_z[:, c],
                                      fit, "count", nodes, weights, config)
            fits.append((fit[2], prediction))
    log_weights = np.asarray([fit[0] for fit in fits])
    posterior_weights = np.exp(log_weights - logsumexp(log_weights))
    return posterior_weights @ np.asarray([fit[1] for fit in fits])


def _fit_student(x, y, scale, mean, precision, initial):
    b = initial.copy()
    diagonal = np.diag(precision)
    for _ in range(60):
        residual = y - x @ b
        weight = 4.0 / (3.0 * scale**2 + residual**2)
        hessian = x.T @ (weight[:, None] * x) + diagonal
        proposed = cho_solve(cho_factor(hessian, check_finite=False),
                             x.T @ (weight * y) + precision * mean, check_finite=False)
        step = np.max(np.abs(proposed - b))
        b = proposed
        if step < 1e-7:
            break
    residual = y - x @ b
    curvature = 4.0 * (3.0 * scale**2 - residual**2) / (3.0 * scale**2 + residual**2)**2
    hessian = x.T @ (curvature[:, None] * x) + diagonal
    try:
        factor = cho_factor(hessian, check_finite=False)
    except np.linalg.LinAlgError:
        factor = cho_factor(x.T @ (weight[:, None] * x) + diagonal, check_finite=False)
    covariance = cho_solve(factor, np.eye(x.shape[1]), check_finite=False)
    delta = b - mean
    evidence = (-np.sum(2.0 * np.log1p(residual**2 / (3.0 * scale**2)) + np.log(scale))
                - 0.5 * np.dot(precision * delta, delta)
                - np.log(np.diag(factor[0])).sum() + 0.5 * np.log(precision).sum())
    return b, covariance, evidence


def _student_probabilities(raw_x, y, raw_z, config):
    n, d = raw_x.shape
    x = np.column_stack((np.ones(n), raw_x))
    z = np.column_stack((np.ones(len(raw_z)), raw_z))
    mean, precision = _prior(d, float(config.get("student_radius", 3.0)), -0.25,
                             float(config.get("student_intercept_sd", 0.18)))
    initial = np.linalg.solve(x.T @ x + np.diag(precision), x.T @ y + precision * mean)
    base = _fit_student(x, y, np.full(n, 0.9), mean, precision, initial)
    residual = y - x @ base[0]
    scale_x = 0.6 + 0.55 * np.abs(raw_x)
    scale_z = 0.6 + 0.55 * np.abs(raw_z)
    scores = -np.sum(2.0 * np.log1p(residual[:, None]**2 / (3.0 * scale_x**2)) + np.log(scale_x), axis=0)
    keep = np.argsort(scores)[-int(config.get("heteroskedastic_candidates", 3)):]
    models = [(base, np.full(len(raw_z), 0.9), 0.0)]
    for a in keep:
        fit = _fit_student(x, y, scale_x[:, a], mean, precision, base[0])
        models.append((fit, scale_z[:, a], -np.log(d)))
    nodes, weights = _quadrature(config)
    predictions, log_weights = [], []
    for (b, covariance, evidence), scale, log_prior in models:
        location = z @ b
        variance = np.maximum(np.sum((z @ covariance) * z, axis=1), 0)
        eta = location[:, None] + np.sqrt(variance)[:, None] * nodes
        predictions.append(stdtr(3, eta / scale[:, None]) @ weights)
        log_weights.append(evidence + log_prior)
    posterior_weights = np.exp(log_weights - logsumexp(log_weights))
    return posterior_weights @ np.asarray(predictions)


def predict_probabilities(instance: dict, config: dict) -> np.ndarray:
    x = np.asarray(instance["training_x"] + instance["calibration_x"], dtype=float)
    y = np.asarray(instance["training_y"] + instance["calibration_y"], dtype=float)
    z = np.asarray(instance["target_x"], dtype=float)
    threshold = float(instance["outcome_threshold"])
    if threshold == 0.0 and np.any(y < 0.0):
        p = _student_probabilities(x, y, z, config)
    elif threshold == 2.0 and np.all(y >= 0) and np.all(y == np.round(y)):
        p = _count_probabilities(x, y, z, config)
    else:
        p = _binary_probabilities(x, (y >= threshold).astype(float), z, config)
    return np.clip(p, 0.0, 1.0)


def select_probabilities(probabilities, q, config):
    order = np.argsort(-probabilities, kind="stable")
    risk = np.cumsum(1.0 - probabilities[order]) / np.arange(1, len(order) + 1)
    passed = np.flatnonzero(risk <= q * float(config.get("fdr_factor", 1.0)))
    return np.sort(order[:passed[-1] + 1]).tolist() if len(passed) else []


def solve(instance: dict, seed: int, config: dict) -> dict:
    probabilities = predict_probabilities(instance, config)
    return {"selected": {f"{q:.2f}": select_probabilities(probabilities, q, config)
                         for q in instance["q_levels"]}}

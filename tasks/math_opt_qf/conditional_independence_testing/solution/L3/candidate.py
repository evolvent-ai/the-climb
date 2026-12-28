"""Pooled conditional covariance test with a heteroskedastic wild bootstrap.

Calibration is approximate. It relies on good nuisance fits and on neither
sample containing observations that dominate the residual covariance.
"""

import numpy as np


def _scale(x):
    return (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-10)


def _dictionary(z):
    """Give each column and each pair the same set of possible effects."""
    n, d = z.shape
    centered = z - np.median(z, axis=0)
    bound = np.sqrt(2 * np.log(n)) * z.std(axis=0)
    z = _scale(np.clip(centered, -bound, bound))
    linear = np.column_stack((np.ones(n), z))
    i, j = np.triu_indices(d, k=1)
    signs = np.sign(centered)
    extra = np.column_stack(
        (z**2, np.tanh(z), signs, z[:, i] * z[:, j], signs[:, i] * signs[:, j])
    )
    u, s, _ = np.linalg.svd(linear, full_matrices=False)
    q = u[:, s > s[0] * 1e-10]
    extra -= q @ (q.T @ extra)
    return linear, _scale(extra[:, extra.std(axis=0) > 1e-9])


def _fit(a, y, binary, ridge):
    """Penalized linear or logistic fit with diagonal shrinkage."""
    if not binary:
        system = a.T @ a + np.diag(ridge)
        return a @ np.linalg.solve(system, a.T @ y), np.ones(len(y)), system
    beta = np.zeros(a.shape[1])
    for _ in range(25):
        p = 0.5 + 0.5 * np.tanh((a @ beta) / 2)
        w = p * (1 - p)
        system = a.T @ (w[:, None] * a) + np.diag(ridge)
        step = np.linalg.solve(system, a.T @ (y - p) - ridge * beta)
        if np.max(np.abs(step)) < 1e-8:
            break
        beta += step / max(1.0, np.linalg.norm(step))
    return p, w, system


def _screen(extra, r, w=None):
    """Shrink marginal scores with a sparse normal prior, then refit jointly."""
    n, m = extra.shape
    info = w @ (extra**2) if w is not None else np.full(m, n)
    variance = 1.0 if w is not None else np.mean(r**2)
    z2 = (extra.T @ r) ** 2 / np.maximum(info * variance, 1e-10)
    keep = np.argsort(-z2)[: int(np.sqrt(n))]
    # Under the working univariate normal approximation, g is the ratio of
    # prior to sampling variance and the prior exclusion odds are m / 2.
    g = np.log(n)
    odds = (m / 2) * np.sqrt(1 + g) * np.exp(-0.5 * z2[keep] * g / (1 + g))
    shrink = g / ((1 + g) * (1 + odds))
    penalty = (1 / shrink - 1) * info[keep] + 1 / n
    return extra[:, keep], penalty


def _regress(linear, extra, y, binary):
    """Regularize every linear term and add screened nonlinear terms."""
    n, d = linear.shape
    ridge = np.full(d, d / (2 if binary else 8))
    ridge[0] = 1 / n
    fitted, w, _ = _fit(linear, y, binary, ridge)
    additions, penalty = _screen(extra, y - fitted, w if binary else None)
    a = np.column_stack((linear, additions))
    fitted, w, system = _fit(a, y, binary, np.r_[ridge, penalty])
    smoother = np.linalg.solve(system, a.T).T
    leverage = w * np.sum(a * smoother, axis=1)
    return fitted, w, a, smoother, np.sqrt(np.maximum(1 - leverage, 1e-8))


def _features(linear, extra, x, binary):
    """Measure direction, dispersion and central concentration of X given Z."""
    pred, w, _, _, reliability = _regress(linear, extra, x, binary)
    n = len(x)
    if binary:
        # Any centered feature of a Bernoulli variable is a multiple of x-p.
        odd = 1 / np.sqrt(w + 1 / n)
        even = (1 - 2 * pred) / (w + 1 / np.sqrt(n))
        logit = np.log((1 - pred + 1 / n) / (pred + 1 / n))
        central = np.tanh(logit / max(np.std(logit), 1 / np.sqrt(n)))
        return (x - pred)[:, None] * np.column_stack((odd, even, central))

    error = (x - pred) / reliability
    magnitude = np.abs(error)
    z = linear[:, 1:]
    scale_terms = np.column_stack((z, _scale(np.abs(z))))
    delta = magnitude - magnitude.mean()
    a, penalty = _screen(scale_terms, delta)
    adjustment, _, _ = _fit(a, delta, False, penalty)
    r = error / np.maximum(magnitude.mean() + adjustment, magnitude.mean() / 2 + 1e-10)
    r /= max(np.sqrt(np.mean(r**2)), 1e-10)
    center = np.median(np.abs(r))
    width = max(center * n ** (-0.2), 1e-8)
    odd = (r + np.tanh(r)) / 2
    central = np.tanh((np.abs(r) - center) / width) / 2
    return np.column_stack((odd, r**2, central))


def _rank(scores, info):
    """Mix signed slopes using a prior proportional to b² times N(0, 1/12)."""
    denom = 12.0 + info
    v = scores**2 / denom
    terms = 0.5 * v + np.log1p(v) - 1.5 * np.log(denom)
    # Split the prior equally between odd and even responses to the residual.
    terms[:, 0] += np.log(2)
    statistic = np.logaddexp.reduce(terms, axis=1)
    return (1 + np.count_nonzero(statistic[1:] >= statistic[0])) / len(statistic)


def solve(instance: dict, seed: int, config: dict, generator) -> dict:
    del generator
    source, target = instance["source"], instance["target"]
    x, y, z = (
        np.concatenate((source[k], target[k])).astype(float)
        for k in ("x", "y", "z")
    )
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"p_value": 1.0}
    xb = instance["feature_types"]["x"] == "binary"
    yb = instance["feature_types"]["y"] == "binary"
    linear, extra = _dictionary(z)
    features = _features(linear, extra, x if xb else _scale(x), xb)
    y = y if yb else _scale(y)
    fitted, w, design, smoother, reliability = _regress(linear, extra, y, yb)
    error = y - fitted
    if not yb:
        error /= max(np.std(error), 1e-10)

    # Remove fitted directions. Use the conditional sign variance of the
    # leverage-adjusted products to scale all observed and bootstrap scores.
    features -= smoother @ (design.T @ (w[:, None] * features))
    products = error[:, None] * features
    draws = int(config.get("binary_draws" if xb else "crt_draws", 1023))
    rng = np.random.default_rng(seed)
    signs = rng.integers(0, 2, (draws, len(y)), dtype=np.int8) * 2 - 1
    adjusted = products / reliability[:, None]
    scores = np.vstack((products.sum(axis=0), signs @ adjusted))
    return {"p_value": float(_rank(scores, np.sum(adjusted**2, axis=0)))}

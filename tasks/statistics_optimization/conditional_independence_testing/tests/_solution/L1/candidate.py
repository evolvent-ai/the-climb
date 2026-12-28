"""Distilled conditional randomization test; Liu et al. (2022), Algorithm 2.

Task adapters fit the disclosed conditional family from source observations.
The density is estimated, so finite-sample validity is an empirical obligation.
"""

import numpy as np

def expit(value):
    return 1.0 / (1.0 + np.exp(-value))


def design(z):
    z = np.clip(np.asarray(z, dtype=float), -4, 4)
    width = 8 if z.shape[1] >= 18 else z.shape[1]
    return np.column_stack((np.ones(len(z)), z[:, :width]))


def components(z, which):
    z = np.clip(np.asarray(z, dtype=float), -4, 4)
    if which == "x":
        return 0.55 * np.sin(z[:, 0]) + 0.30 * z[:, 1] * z[
            :, 2
        ], 0.65 + 0.18 * np.minimum(np.abs(z[:, 0]), 2.5)
    return 0.50 * (z[:, 1] ** 2 - 1) + 0.30 * np.cos(z[:, 2]), 0.70 + 0.16 * np.minimum(
        np.abs(z[:, 1]), 2.5
    )


def fit(z, value, query, binary, which):
    b, q = design(z), design(query)
    offset, scale = components(z, which)
    q_offset, q_scale = components(query, which)
    if binary:
        coef = np.zeros(b.shape[1])
        penalty = np.eye(b.shape[1]) * 0.01
        penalty[0, 0] = 0
        for _ in range(25):
            linear = b @ coef + offset
            prob = expit(np.clip(linear, -5, 5))
            active = np.abs(linear) < 5
            variance = prob * (1 - prob) * active
            system = b.T @ (variance[:, None] * b) + penalty
            gradient = b.T @ ((value - prob) * active) - penalty @ coef
            delta = np.linalg.solve(system, gradient)
            # The clipped likelihood is piecewise smooth. A bounded Newton step
            # avoids crossing many saturated observations at once.
            delta /= max(1.0, np.max(np.abs(b @ delta)) / 2.0)
            coef += delta
            if np.max(np.abs(delta)) < 1e-7:
                break
        prediction = expit(np.clip(q @ coef + q_offset, -5, 5))
        return prediction, np.sqrt(prediction * (1 - prediction))
    coef = np.linalg.lstsq(b / scale[:, None], (value - offset) / scale, rcond=None)[0]
    return q @ coef + q_offset, q_scale


def statistic(values, location, scale, residual_y, multivariate):
    residual = (np.atleast_2d(values) - location) / scale
    centered = residual - residual.mean(axis=1, keepdims=True)
    channels = [centered]
    if multivariate:
        channels.extend(
            (
                centered**2,
                np.sign(centered) * np.sqrt(np.abs(centered)),
                (np.abs(centered) > 0.75).astype(float),
            )
        )
    scores = []
    for channel in channels:
        channel = channel - channel.mean(axis=1, keepdims=True)
        norm = np.sqrt(np.sum(channel**2, axis=1))
        scores.append(np.abs(channel @ residual_y) / np.maximum(norm, 1e-12))
    return np.max(scores, axis=0)


def solve(instance, seed, config, generator):
    del config, generator
    source, target = instance["source"], instance["target"]
    source_z, target_z = np.asarray(source["z"]), np.asarray(target["z"])
    x, y = np.asarray(target["x"]), np.asarray(target["y"])
    x_binary, y_binary = (
        instance["feature_types"]["x"] == "binary",
        instance["feature_types"]["y"] == "binary",
    )
    location, scale = fit(source_z, np.asarray(source["x"]), target_z, x_binary, "x")
    pooled_z = np.vstack((source_z, target_z))
    pooled_y = np.concatenate((source["y"], target["y"]))
    predicted_y, yscale = fit(pooled_z, pooled_y, target_z, y_binary, "y")
    residual_y = (y - predicted_y) / yscale
    residual_y -= residual_y.mean()
    multi = False
    observed = statistic(x, location, scale, residual_y, multi)[0]
    rng = np.random.default_rng(seed)
    draws = 999
    if x_binary:
        samples = rng.binomial(1, location, size=(draws, len(x))).astype(float)
    else:
        samples = location + scale * rng.standard_normal((draws, len(x)))
    randomized = statistic(samples, location, scale, residual_y, multi)
    return {"p_value": float((1 + np.sum(randomized >= observed)) / (draws + 1))}

"""Selection-induced covariate shift with exact ratios and finite overlap.

The symmetric base law and odd preference score imply E[pi(X)] = 1/2.
Source and target densities are 2*pi*p0 and 2*(1-pi)*p0, respectively.
Thus the oracle ratio is exactly (1-pi)/pi, including its normalization.
"""

from __future__ import annotations

import hashlib
import itertools

import numpy as np
from scipy.special import expit, ndtr
from scipy.stats import t as student_t

FAMILIES = (
    "linear_binary", "smooth_binary", "interaction_binary", "ordinal_count",
    "student_outcome", "heteroskedastic_student",
)
SHIFTS = ("moderate", "limited_overlap")
SCALES = ("medium", "large")
EXTRA_DESIGNS = {
    "correlated_copula": ("linear_binary", "smooth_binary"),
    "heavy_covariate": ("student_outcome", "heteroskedastic_student"),
    "sparse_48": ("student_outcome", "heteroskedastic_student"),
}
STRATA = (
    tuple(":".join(item) for item in itertools.product(FAMILIES, SHIFTS, SCALES))
    + tuple(f"{family}:{shift}:{design}" for design, families in EXTRA_DESIGNS.items()
            for family in families for shift in SHIFTS)
)
Q_LEVELS = (0.05, 0.10)
PANEL_VERSION = "frontierstats-conformal-quality-v2"
SIZES = {
    "medium": (8, 400, 640, 800, 192),
    "large": (16, 800, 1280, 1600, 384),
    "correlated_copula": (10, 400, 640, 800, 192),
    "heavy_covariate": (8, 400, 640, 800, 192),
    "sparse_48": (48, 400, 640, 800, 192),
}


def derive_seed(root: int, *parts: object) -> int:
    message = ":".join(map(str, (root, *parts))).encode()
    return int.from_bytes(hashlib.sha256(message).digest()[:8], "big")


def _parameters(rng, dimension: int, shift: str, design: str = "medium") -> dict:
    direction = rng.normal(size=dimension)
    direction /= np.linalg.norm(direction)
    other = rng.normal(size=dimension)
    other -= direction * (other @ direction)
    other /= np.linalg.norm(other)
    rho = float(rng.uniform(0.2, 0.5))
    if design == "correlated_copula":
        rho = 0.9
    covariance = rho ** np.abs(np.subtract.outer(np.arange(dimension), np.arange(dimension)))
    parameters = {
        "factor": np.linalg.cholesky(covariance),
        "direction": direction,
        "other": other,
        "mixture_mean": 0.45 * other,
        "preference_strength": 0.8 if shift == "moderate" else 1.8,
        "overlap_floor": 0.15 if shift == "moderate" else 0.05,
        "beta": rng.uniform(2.5, 3.5) * (0.6 * direction + 0.8 * other),
        "intercept": rng.uniform(-0.5, 0.0),
        "coordinates": rng.permutation(dimension)[:4],
        "design": design,
    }
    if design == "sparse_48":
        active = parameters["coordinates"]
        coefficients = rng.normal(size=len(active))
        coefficients *= np.linalg.norm(parameters["beta"]) / np.linalg.norm(coefficients)
        parameters["beta"] = np.zeros(dimension)
        parameters["beta"][active] = coefficients
    return parameters


def source_probability(x: np.ndarray, parameters: dict) -> np.ndarray:
    score = x @ parameters["direction"] + 0.35 * np.sin(x @ parameters["other"])
    floor = parameters["overlap_floor"]
    return floor + (1.0 - 2.0 * floor) * expit(parameters["preference_strength"] * score)


def _base_covariates(rng, size: int, parameters: dict) -> np.ndarray:
    """Each base law is centrally symmetric, preserving exact selection ratios."""
    dimension = len(parameters["direction"])
    x = rng.normal(size=(size, dimension)) @ parameters["factor"].T
    if parameters["design"] == "correlated_copula":
        return np.sqrt(12.0) * (ndtr(x) - 0.5)
    if parameters["design"] == "heavy_covariate":
        # t(3), rescaled to unit marginal variance; the radial scale is shared.
        return x / np.sqrt(rng.chisquare(3, size=(size, 1)))
    return x + rng.choice([-1.0, 1.0], size=(size, 1)) * parameters["mixture_mean"]


def _sample(rng, size: int, parameters: dict, *, target: bool) -> np.ndarray:
    result = []
    remaining = size
    while remaining:
        count = max(64, 3 * remaining)
        x = _base_covariates(rng, count, parameters)
        probability = source_probability(x, parameters)
        accepted = rng.random(count) < (1.0 - probability if target else probability)
        values = x[accepted][:remaining]
        result.append(values)
        remaining -= len(values)
    return np.vstack(result)


def _outcome(rng, x: np.ndarray, family: str, parameters: dict):
    a, b, c, _ = parameters["coordinates"]
    eta = parameters["intercept"] + x @ parameters["beta"]
    if family == "smooth_binary":
        eta = 0.65 * eta + 1.2 * np.sin(x[:, a]) + 0.8 * np.cos(x[:, b])
    if family in ("interaction_binary", "ordinal_count"):
        eta += 0.9 * x[:, a] * x[:, b] - 0.5 * np.tanh(x[:, c])
    if family == "ordinal_count":
        rate = np.exp(np.clip(0.2 + 0.4 * eta, -4.0, 3.0))
        return rng.poisson(rate).astype(float), 1 - np.exp(-rate) * (1 + rate), 2.0
    if family in ("student_outcome", "heteroskedastic_student"):
        noise = (0.6 + 0.55 * np.abs(x[:, a])) if family.startswith("heteroskedastic") else 0.9
        return eta + noise * rng.standard_t(3, size=len(x)), student_t.sf(-eta / noise, 3), 0.0
    probability = expit(eta)
    return rng.binomial(1, probability).astype(float), probability, 1.0


def generate_case(seed: int, stratum: str) -> tuple[dict, dict]:
    if stratum not in STRATA:
        raise ValueError("unknown stratum")
    family, shift, scale = stratum.split(":")
    rng = np.random.default_rng(seed)
    dimension, n_train, n_cal, n_aux, n_target = SIZES[scale]
    parameters = _parameters(rng, dimension, shift, scale)
    source = _sample(rng, n_train + n_cal, parameters, target=False)
    target = _sample(rng, n_aux + n_target, parameters, target=True)
    y_source, p_source, threshold = _outcome(rng, source, family, parameters)
    y_target, p_target, _ = _outcome(rng, target[n_aux:], family, parameters)
    instance = {
        "training_x": source[:n_train].tolist(),
        "training_y": y_source[:n_train].tolist(),
        "calibration_x": source[n_train:].tolist(),
        "calibration_y": y_source[n_train:].tolist(),
        "acquisition_x": target[:n_aux].tolist(),
        "target_x": target[n_aux:].tolist(),
        "outcome_threshold": threshold,
        "label_budget": 0,
        "q_levels": list(Q_LEVELS),
    }
    source_pi = source_probability(source[n_train:], parameters)
    target_pi = source_probability(target[n_aux:], parameters)
    truth = {
        "stratum": stratum,
        "target_y": y_target.tolist(),
        "calibration_probability": p_source[n_train:].tolist(),
        "target_probability": p_target.tolist(),
        "calibration_ratio": ((1 - source_pi) / source_pi).tolist(),
        "target_ratio": ((1 - target_pi) / target_pi).tolist(),
    }
    return instance, truth


def descriptors(root: int, repetitions: int, stability: int = 0) -> list[tuple[str, int, int]]:
    if root < 0 or repetitions < 1 or not 0 <= stability <= repetitions:
        raise ValueError("invalid panel dimensions")
    items = [(stratum, replicate, repeat) for stratum in STRATA
             for replicate in range(repetitions)
             for repeat in range(2 if replicate < stability else 1)]
    rng = np.random.default_rng(derive_seed(root, "order"))
    rng.shuffle(items)
    return items


def iter_suite(root: int, repetitions: int, stability: int = 0, *, shard: int = 0, shards: int = 1):
    if not 0 <= shard < shards:
        raise ValueError("invalid panel shard")
    for ordinal, (stratum, replicate, repeat) in enumerate(descriptors(root, repetitions, stability)):
        if ordinal % shards != shard:
            continue
        instance, truth = generate_case(derive_seed(root, stratum, replicate), stratum)
        truth.update(replicate=replicate, repeat=repeat)
        yield {"ordinal": ordinal, "instance": instance, "truth": truth,
               "candidate_seed": derive_seed(root, "candidate", stratum, replicate, repeat)}


def build_suite(root: int, repetitions: int) -> list[dict]:
    return list(iter_suite(root, repetitions))

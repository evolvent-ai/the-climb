"""Public and private DGP strata indexed by a protected, versioned panel root."""
from __future__ import annotations

import itertools

import numpy as np
from scipy.special import expit
from scipy.stats import chi2

from _handout import simulator as _pub
from _handout.simulator import PANEL_VERSION, Q_LEVELS, SCALES, SHIFTS, SIZES, derive_seed, source_probability

HIDDEN_FAMILIES = ("trig_skew_continuous", "mixture_binary")
HIDDEN_STRATA = tuple(":".join(item) for item in itertools.product(HIDDEN_FAMILIES, SHIFTS, SCALES))
STRATA = _pub.STRATA + HIDDEN_STRATA

# Frozen after the public runtime and detection-power study; full-panel confirmation is required.
FINAL_DATASETS_PER_STRATUM = 2560
FINAL_STABILITY_DATASETS_PER_STRATUM = 32
EXPECTED_EXECUTIONS = len(STRATA) * (FINAL_DATASETS_PER_STRATUM + FINAL_STABILITY_DATASETS_PER_STRATUM)


def _hidden_overlap_bounds(parameters: dict) -> tuple[float, float]:
    return (0.12, 0.25) if parameters["overlap_floor"] >= 0.1 else (0.04, 0.18)


def _hidden_source_probability(x: np.ndarray, parameters: dict) -> np.ndarray:
    """Asymmetric odd-score nonlinear selection probability pi(x) in [f_lo, 1 - f_hi].

    Because _base_covariates is centrally symmetric (X =_d -X) and `score(-x) == -score(x)`,
    E[expit(strength * score(X))] = 0.5 identically, so E[pi(X)] = 0.5 * (1 + f_lo - f_hi).
    """
    a, b, c, _ = parameters["coordinates"]
    proj_d = x @ parameters["direction"]
    proj_o = x @ parameters["other"]
    score = (
        proj_d
        + 0.45 * np.tanh(proj_d) * (proj_o ** 2)
        + 0.55 * np.sin(1.3 * x[:, a] * x[:, b] * x[:, c])
    )
    f_lo, f_hi = _hidden_overlap_bounds(parameters)
    return f_lo + (1.0 - f_lo - f_hi) * expit(parameters["preference_strength"] * score)


def _hidden_sample(rng, size: int, parameters: dict, *, target: bool) -> np.ndarray:
    result = []
    remaining = size
    while remaining:
        count = max(64, 3 * remaining)
        x = _pub._base_covariates(rng, count, parameters)
        probability = _hidden_source_probability(x, parameters)
        accepted = rng.random(count) < (1.0 - probability if target else probability)
        values = x[accepted][:remaining]
        result.append(values)
        remaining -= len(values)
    return np.vstack(result)


def _hidden_outcome(rng, x: np.ndarray, family: str, parameters: dict):
    """Undisclosed conditional laws P(Y | X), identical across source and target."""
    a, b, c, d = parameters["coordinates"]
    if family == "trig_skew_continuous":
        eta = (parameters["intercept"] + 0.55 * (x @ parameters["beta"])
               + 1.2 * np.sin(1.4 * x[:, a] * x[:, b]) + 0.7 * np.maximum(x[:, c], 0.0) ** 2 - 0.85 * np.abs(x[:, d]))
        scale = 0.5 + 0.45 * np.abs(x[:, a]) + 0.25 * np.abs(x[:, b])
        noise = (rng.chisquare(3.0, size=len(x)) - 3.0) / np.sqrt(6.0)
        threshold = 0.5
        return eta + scale * noise, chi2.sf(3.0 + np.sqrt(6.0) * (threshold - eta) / scale, 3.0), threshold
    if family == "mixture_binary":
        eta = (parameters["intercept"] + 0.65 * (x @ parameters["beta"])
               + 1.1 * np.sin(1.2 * x[:, a] * x[:, b]) + 0.8 * np.maximum(x[:, c] - 0.5, 0.0) ** 2
               - 0.75 * np.maximum(-x[:, d] - 0.3, 0.0))
        component = 0.7 * expit(eta + 0.35) + 0.3 * expit(0.45 * eta - 1.1 + 0.9 * np.maximum(x[:, c], 0.0))
        probability = 0.03 + 0.94 * component
        return rng.binomial(1, probability).astype(float), probability, 1.0
    raise ValueError(f"unknown hidden family: {family}")


def generate_case(seed: int, stratum: str) -> tuple[dict, dict]:
    if stratum in _pub.STRATA:
        return _pub.generate_case(seed, stratum)
    if stratum not in HIDDEN_STRATA:
        raise ValueError("unknown stratum")
    family, shift, scale = stratum.split(":")
    rng = np.random.default_rng(seed)
    dimension, n_train, n_cal, n_aux, n_target = SIZES[scale]
    parameters = _pub._parameters(rng, dimension, shift, scale)
    source = _hidden_sample(rng, n_train + n_cal, parameters, target=False)
    target = _hidden_sample(rng, n_aux + n_target, parameters, target=True)
    y_source, p_source, threshold = _hidden_outcome(rng, source, family, parameters)
    y_target, p_target, _ = _hidden_outcome(rng, target[n_aux:], family, parameters)
    source_pi = _hidden_source_probability(source[n_train:], parameters)
    target_pi = _hidden_source_probability(target[n_aux:], parameters)
    f_lo, f_hi = _hidden_overlap_bounds(parameters)
    p_src = 0.5 * (1.0 + f_lo - f_hi)
    norm = p_src / (1.0 - p_src)
    instance = {
        "training_x": source[:n_train].tolist(), "training_y": y_source[:n_train].tolist(),
        "calibration_x": source[n_train:].tolist(), "calibration_y": y_source[n_train:].tolist(),
        "acquisition_x": target[:n_aux].tolist(), "target_x": target[n_aux:].tolist(),
        "outcome_threshold": threshold, "label_budget": 0, "q_levels": list(Q_LEVELS),
    }
    truth = {
        "stratum": stratum, "target_y": y_target.tolist(),
        "calibration_probability": p_source[n_train:].tolist(), "target_probability": p_target.tolist(),
        "calibration_ratio": (((1.0 - source_pi) / source_pi) * norm).tolist(),
        "target_ratio": (((1.0 - target_pi) / target_pi) * norm).tolist(),
    }
    return instance, truth


def iter_suite(root: int, repetitions: int, stability: int = 0, *, shard: int = 0, shards: int = 1):
    if root < 0 or repetitions < 1 or not 0 <= stability <= repetitions:
        raise ValueError("invalid panel dimensions")
    if not 0 <= shard < shards:
        raise ValueError("invalid panel shard")
    items = [(stratum, replicate, repeat) for stratum in STRATA
             for replicate in range(repetitions) for repeat in range(2 if replicate < stability else 1)]
    np.random.default_rng(derive_seed(root, "order")).shuffle(items)
    for ordinal, (stratum, replicate, repeat) in enumerate(items):
        if ordinal % shards != shard:
            continue
        instance, truth = generate_case(derive_seed(root, stratum, replicate), stratum)
        truth.update(replicate=replicate, repeat=repeat)
        yield {"ordinal": ordinal, "instance": instance, "truth": truth,
               "candidate_seed": derive_seed(root, "candidate", stratum, replicate, repeat)}


def final_suite(root_seed: int, *, shard: int = 0, shards: int = 1):
    return iter_suite(root_seed, FINAL_DATASETS_PER_STRATUM,
                      FINAL_STABILITY_DATASETS_PER_STRATUM, shard=shard, shards=shards)

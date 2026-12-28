"""Clean-room WCS, Jin and Candès (2025), Equations (5)--(8).

Scores are paired with independent continuous tie breakers. The same secondary
ordering is used in every comparison, including auxiliary p-values. This avoids
assuming continuous tree predictions; it is equivalent to lexicographic scores.
"""

from __future__ import annotations

import numpy as np


def _ranks(calibration: np.ndarray, target: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    combined = np.r_[calibration, target]
    order = np.lexsort((rng.random(len(combined)), combined))
    ranks = np.empty(len(combined), dtype=int)
    ranks[order] = np.arange(len(combined))
    return ranks[:len(calibration)], ranks[len(calibration):]


def select(
    calibration_score: np.ndarray,
    calibration_weight: np.ndarray,
    target_score: np.ndarray,
    target_weight: np.ndarray,
    q_levels: tuple[float, ...],
    seed: int,
) -> dict[str, list[int]]:
    rng = np.random.default_rng(seed)
    cal_rank, test_rank = _ranks(calibration_score, target_score, rng)
    order = np.argsort(cal_rank)
    cumulative = np.r_[0.0, np.cumsum(calibration_weight[order])]
    mass = cumulative[np.searchsorted(cal_rank[order], test_rank)]
    total = float(calibration_weight.sum())
    denominator = total + target_weight
    own = (mass + target_weight) / denominator
    # Row j is the auxiliary problem for target j, with p_j^(j) = 0.
    auxiliary = (mass[None, :] + target_weight[:, None] * (test_rank[:, None] < test_rank[None, :])) / denominator[:, None]
    np.fill_diagonal(auxiliary, 0.0)
    auxiliary.sort(axis=1)
    m = len(target_score)
    ranks = np.arange(1, m + 1)
    uniform = float(rng.random())
    result = {}
    for q in q_levels:
        counts = np.max(np.where(auxiliary <= q * ranks[None, :] / m, ranks, 0), axis=1)
        eligible = own <= q * counts / m
        pruning = uniform * counts
        sorted_values = np.sort(pruning[eligible])
        passed = np.flatnonzero(sorted_values <= np.arange(1, len(sorted_values) + 1))
        cutoff = int(passed[-1] + 1) if len(passed) else 0
        selected = np.flatnonzero(eligible & (pruning <= cutoff)) if cutoff else np.array([], dtype=int)
        result[f"{q:.2f}"] = selected.tolist()
    return result


def from_predictions(instance: dict, predictions: np.ndarray, ratios: np.ndarray, *, same_class: bool, seed: int, nominal_fraction: float = 1.0) -> dict:
    n_cal = len(instance["calibration_y"])
    positive = np.asarray(instance["calibration_y"]) >= instance["outcome_threshold"]
    # Null scores are -prediction; positive scores are +infinity. Both a
    # finite clipped score with separated ranges and this sentinel implement
    # exactly the same ordering. No outcomes are consulted for target scores.
    calibration_score = np.where(positive, np.inf, -predictions[:n_cal])
    calibration_weight = ratios[:n_cal]
    if same_class:
        calibration_score = calibration_score[~positive]
        calibration_weight = calibration_weight[~positive]
    requested = tuple(instance["q_levels"])
    internal = tuple(q * nominal_fraction for q in requested)
    decisions = select(calibration_score, calibration_weight, -predictions[n_cal:], ratios[n_cal:], internal, seed)
    return {f"{q:.2f}": decisions[f"{internal_q:.2f}"] for q, internal_q in zip(requested, internal, strict=True)}

"""Exact conditional randomization for one frozen batch of graph supports."""

from __future__ import annotations

import math

import numpy as np

from contract import validate_instance

RESAMPLING_DRAWS = 999
BACKGROUND_REPLICATES = 8


def conditional_counts(
    multiplicities: np.ndarray, rng: np.random.Generator, draws: int
) -> np.ndarray:
    """Draw target-edge counts conditional on the nine-graph dyad totals.

    multiplicities[t] counts dyads with t edges among the target and eight
    private null replicates. Grouped binomials exactly equal independent label
    randomization for those dyads, including when their nuisance probabilities
    differ. Counts at t=0 and t=9 are deterministic.
    """
    counts = np.full(draws, int(multiplicities[9]), dtype=np.int64)
    for total in range(1, 9):
        counts += rng.binomial(int(multiplicities[total]), total / 9.0, size=draws)
    return counts


def rank_p_value(observed: int, resampled: np.ndarray) -> float:
    """Conservative Monte Carlo p-value, including ties and the observed draw."""
    return float((1 + np.count_nonzero(resampled >= observed)) / (len(resampled) + 1))


class CalibrationService:
    """Confirm a batch once; private feedback cannot guide another hypothesis."""

    def __init__(self, instance: dict, seed: int):
        del seed  # Candidate seeds never control the private randomization.
        self.n = validate_instance(instance)
        self.budget = int(instance["search_budget"])
        self.alpha = float(instance["alpha"])
        self.calls = 0
        self.closed = False
        self.any_rejected = False
        self.rng = np.random.default_rng(int(instance["calibration_seed"]))
        self.observed = np.zeros((self.n, self.n), dtype=np.uint8)
        edges = np.asarray(instance["inference_edges"], dtype=np.int64).reshape(-1, 2)
        if len(edges):
            self.observed[edges[:, 0], edges[:, 1]] = 1
        self.totals = self.observed.copy()
        for replicate in instance["calibration_background_edges"]:
            edges = np.asarray(replicate, dtype=np.int64).reshape(-1, 2)
            if len(edges):
                self.totals[edges[:, 0], edges[:, 1]] += 1

    def _validate_support(self, vertices: list[int]) -> np.ndarray:
        if not isinstance(vertices, list) or not 2 <= len(vertices) <= self.n:
            raise ValueError("each support must be a list of 2 to n vertices")
        if any(type(value) is not int or not 0 <= value < self.n for value in vertices):
            raise ValueError("support contains an invalid vertex")
        if len(set(vertices)) != len(vertices):
            raise ValueError("support contains duplicate vertices")
        return np.asarray(sorted(vertices), dtype=np.int64)

    def evaluate(self, supports: list[list[int]]) -> dict:
        if self.closed:
            raise RuntimeError("confirmation accepts one frozen batch per case")
        if not isinstance(supports, list) or not 1 <= len(supports) <= self.budget:
            raise ValueError("batch must contain 1 to search_budget supports")
        indices = [self._validate_support(support) for support in supports]
        if len({tuple(index) for index in indices}) != len(indices):
            raise ValueError("batch supports must be distinct")
        self.closed = True
        self.calls = len(indices)
        tests = []
        for index in indices:
            rows, columns = np.triu_indices(len(index), 1)
            first, second = index[rows], index[columns]
            observed = int(self.observed[first, second].sum())
            multiplicities = np.bincount(self.totals[first, second], minlength=10)
            resampled = conditional_counts(multiplicities, self.rng, RESAMPLING_DRAWS)
            p_value = rank_p_value(observed, resampled)
            adjusted = min(1.0, self.calls * p_value)
            probabilities = np.arange(10, dtype=float) / 9.0
            mean = float(multiplicities @ probabilities)
            variance = float(multiplicities @ (probabilities * (1 - probabilities)))
            rejected = adjusted <= self.alpha
            self.any_rejected |= rejected
            tests.append({
                "p_value": p_value,
                "adjusted_p_value": adjusted,
                "rejected": bool(rejected),
                "excess_edges": observed - mean,
                "z_score": float(np.clip((observed - mean) / math.sqrt(max(variance, 1e-9)), -1e6, 1e6)),
                "size": len(index),
            })
        return {
            "tests": tests,
            "calls_used": self.calls,
            "calls_remaining": 0,
            "resampling_draws": RESAMPLING_DRAWS,
            "calibration": "conditional_dyad_label_randomization",
        }

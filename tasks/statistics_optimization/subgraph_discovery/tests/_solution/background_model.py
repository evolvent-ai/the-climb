"""Fit expectations using only the eight independent visible background graphs.

This nuisance estimator adapts published spectral and cleanup procedures to the
task's unknown degree-corrected backgrounds. It never uses the target graph.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import ArpackNoConvergence, eigsh


def leading_vectors(matrix: np.ndarray, count: int) -> np.ndarray:
    n = len(matrix)
    if n <= 450:
        values, vectors = eigh(matrix, subset_by_index=(n - count, n - 1), check_finite=False)
    else:
        try:
            values, vectors = eigsh(matrix, k=count, which="LA", tol=0.003, v0=np.sin(np.arange(n) + 0.7))
        except ArpackNoConvergence:
            values, vectors = eigh(matrix, subset_by_index=(n - count, n - 1), check_finite=False)
    return vectors[:, np.argsort(values)[::-1]]


def adjacency_matrix(n: int, edges: list[list[int]]) -> np.ndarray:
    adjacency = np.zeros((n, n), dtype=float)
    pairs = np.asarray(edges, dtype=int).reshape(-1, 2)
    if len(pairs):
        adjacency[pairs[:, 0], pairs[:, 1]] = adjacency[pairs[:, 1], pairs[:, 0]] = 1
    return adjacency


def cluster_rows(points: np.ndarray, count: int) -> np.ndarray:
    points = points / np.maximum(np.linalg.norm(points, axis=1, keepdims=True), 1e-12)
    centers = [int(np.argmax(np.linalg.norm(points - points.mean(axis=0), axis=1)))]
    for _ in range(count - 1):
        distance = ((points[:, None] - points[centers]) ** 2).sum(axis=2).min(axis=1)
        centers.append(int(np.argmax(distance)))
    means = points[centers].copy()
    labels = np.full(len(points), -1, dtype=int)
    for _ in range(30):
        updated = ((points[:, None] - means) ** 2).sum(axis=2).argmin(axis=1)
        if np.array_equal(updated, labels):
            break
        labels = updated
        for group in range(count):
            if np.any(labels == group):
                means[group] = points[labels == group].mean(axis=0)
    return labels


def fit_background(counts: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Shrink expected degrees and fit their block interaction rates."""
    n = len(counts)
    observed_degree = counts.sum(axis=1) / 8
    mean_degree = max(float(observed_degree.mean()), 0.1)
    variation = float(observed_degree.var())
    shrink = np.clip(1 - mean_degree / (8 * max(variation, 1e-9)), 0, 1)
    weights = (shrink * observed_degree + (1 - shrink) * mean_degree) / mean_degree
    normalizer = np.sqrt(np.maximum(counts.sum(axis=1), 1))
    normalized = counts / normalizer[:, None] / normalizer[None, :]
    vectors = leading_vectors(normalized, 5)
    values = np.einsum("ij,ij->j", vectors, normalized @ vectors)
    threshold = max(0.18, 2.0 / math.sqrt(8 * mean_degree))
    group_count = 1 + min(4, int(np.count_nonzero(values[1:] > threshold)))
    labels = cluster_rows(vectors[:, 1:group_count], group_count) if group_count > 1 else np.zeros(n, dtype=int)
    indicator = np.eye(group_count)[labels]
    totals = indicator.T @ counts @ indicator / 8
    global_probability = float(counts.sum()) / max(8 * float(mask.sum()), 1)
    for _ in range(5):
        exposures = indicator.T @ (mask * weights[:, None] * weights[None, :]) @ indicator
        rates = (totals + 5 * global_probability) / (exposures + 5)
        base = rates[labels[:, None], labels[None, :]]
        expected = (mask * base) @ weights
        target = observed_degree / np.maximum(expected, 1e-6)
        weights = 0.5 * weights + 0.5 * (shrink * target + 1 - shrink)
    probabilities = np.clip(base * weights[:, None] * weights[None, :], 1e-4, 0.85)
    np.fill_diagonal(probabilities, 0)
    return probabilities

"""Miller residual thresholding and Hajek-Wu-Xu successive-withholding cleanup.

Published cores: Miller et al. (2015), spectral-norm localization by thresholding
the principal residual eigenvector; Hajek, Wu and Xu (2017), Algorithm 1.
The unknown-cardinality grid, fitted heterogeneous Bernoulli probabilities,
missing-dyad handling, and independent confirmation are benchmark adaptations.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln

from background_model import adjacency_matrix, fit_background, leading_vectors


@dataclass(frozen=True)
class SelectionGraph:
    adjacency: np.ndarray
    mask: np.ndarray
    background: np.ndarray


def selection_graph(instance: dict) -> SelectionGraph:
    n = int(instance["n"])
    adjacency = adjacency_matrix(n, instance["edges"])
    counts = sum((adjacency_matrix(n, edges) for edges in instance["background_edges"]), np.zeros((n, n)))
    upper = np.triu(np.random.default_rng(int(instance["selection_mask_seed"])).random((n, n)) < 0.5, 1)
    mask = upper | upper.T
    return SelectionGraph(adjacency, mask, fit_background(counts, mask))


def support_sizes(n: int) -> list[int]:
    values = [factor * math.sqrt(n) for factor in (0.8, 1.25, 1.6, 2.0, 2.5, 3.2)]
    values += [fraction * n for fraction in (0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4)]
    return sorted({int(np.clip(round(size), 4, n // 2)) for size in values})


def fit_enhancement(graph: SelectionGraph, support: np.ndarray) -> tuple[float, float]:
    """Maximize observed-dyad likelihood for p_ij=q_ij+(1-q_ij)*delta."""
    block = np.ix_(support, support)
    edges = np.triu(graph.adjacency[block], 1).astype(bool)
    probabilities = graph.background[block][edges]
    nonedges = int(graph.mask[block].sum()) // 2 - len(probabilities)
    weights = (1 - probabilities) / probabilities

    def derivative(delta: float) -> float:
        return float(np.sum(weights / (1 + delta * weights)) - nonedges / (1 - delta))

    if not len(weights) or derivative(0) <= 0:
        return 0.0, 0.0
    ceiling = 1 - 1e-8
    delta = ceiling if not nonedges else brentq(derivative, 0, ceiling, xtol=1e-9)
    likelihood = float(np.log1p(delta * weights).sum() + nonedges * math.log1p(-delta))
    return float(delta), likelihood


def support_score(graph: SelectionGraph, support: np.ndarray, penalty: float) -> float:
    _, likelihood = fit_enhancement(graph, support)
    n, k = len(graph.adjacency), len(support)
    complexity = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    return float(likelihood - penalty * complexity)


def principal_orderings(graph: SelectionGraph) -> tuple[np.ndarray, np.ndarray]:
    vector = leading_vectors(graph.adjacency - graph.mask * graph.background, 1)[:, 0]
    order = np.argsort(vector, kind="stable")
    return order, order[::-1]


def spectral_support(graph: SelectionGraph, orderings: tuple[np.ndarray, np.ndarray], size: int) -> np.ndarray:
    # Eigenvector signs are arbitrary. Visible likelihood chooses the dense end.
    choices = [np.sort(order[:size]) for order in orderings]
    return max(choices, key=lambda support: fit_enhancement(graph, support)[1])


def distinct_best(graph: SelectionGraph, candidates: list[np.ndarray], penalty: float, maximum: int) -> list[list[int]]:
    ranked = sorted(candidates, key=lambda support: support_score(graph, support, penalty), reverse=True)
    selected = []
    for support in ranked:
        if not any(len(np.intersect1d(support, other)) / len(np.union1d(support, other)) > 0.92 for other in selected):
            selected.append(support)
        if len(selected) == maximum:
            break
    return [support.tolist() for support in selected]


def miller_proposals(instance: dict, config: dict) -> list[list[int]]:
    graph = selection_graph(instance)
    orderings = principal_orderings(graph)
    candidates = [spectral_support(graph, orderings, size) for size in support_sizes(len(graph.adjacency))]
    return distinct_best(graph, candidates, float(config.get("size_penalty", 1.0)), int(instance["search_budget"]))


def fold_votes(graph: SelectionGraph, withheld: np.ndarray, sizes: list[int]) -> np.ndarray:
    n = len(graph.adjacency)
    retained = np.setdiff1d(np.arange(n), withheld, assume_unique=True)
    block = np.ix_(retained, retained)
    training = SelectionGraph(graph.adjacency[block], graph.mask[block], graph.background[block])
    orderings = principal_orderings(training)
    votes = np.zeros((len(sizes), len(withheld)))
    for row, size in enumerate(sizes):
        support = spectral_support(training, orderings, math.ceil(size * len(retained) / n))
        delta, _ = fit_enhancement(training, support)
        pairs = np.ix_(withheld, retained[support])
        probability = graph.background[pairs]
        log_ratio = np.log1p(delta * (1 - probability) / probability)
        log_complement = math.log1p(-delta)
        terms = graph.adjacency[pairs] * (log_ratio - log_complement)
        terms += graph.mask[pairs] * log_complement
        votes[row] = terms.sum(axis=1)
    return votes


def withheld_votes(graph: SelectionGraph, folds: list[np.ndarray], sizes: list[int], workers: int = 1) -> np.ndarray:
    """Algorithm 1: fit on each complement and vote once for withheld vertices.

    No edge incident to a withheld vertex enters its own spectral initializer or
    fitted enhancement. Background estimates use independent training graphs.
    Unequal folds differ by at most one vertex when n is not divisible by their
    count. The complement target size is ceil(K*n_train/n).
    """
    votes = np.zeros((len(sizes), len(graph.adjacency)))
    if workers == 1:
        for withheld in folds:
            votes[:, withheld] = fold_votes(graph, withheld, sizes)
        return votes
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = pool.map(lambda withheld: fold_votes(graph, withheld, sizes), folds)
        for withheld, values in zip(folds, results, strict=True):
            votes[:, withheld] = values
    return votes


def withholding_proposals(instance: dict, seed: int, config: dict) -> list[list[int]]:
    graph = selection_graph(instance)
    n = len(graph.adjacency)
    sizes = support_sizes(n)
    folds = list(np.array_split(np.random.default_rng(seed).permutation(n), int(config.get("withholding_folds", 5))))
    workers = int(config.get("fold_workers", 1))
    if n < int(config.get("parallel_min_vertices", 0)):
        workers = 1
    votes = withheld_votes(graph, folds, sizes, workers)
    candidates = [np.sort(np.argsort(row, kind="stable")[-size:]) for row, size in zip(votes, sizes, strict=True)]
    return distinct_best(graph, candidates, float(config.get("size_penalty", 1.0)), int(instance["search_budget"]))


def confirm_supports(instance: dict, supports: list[list[int]], evaluate_candidate) -> dict:
    confidence = np.zeros(int(instance["n"]))
    selected = []
    if supports:
        response = evaluate_candidate(supports)
        for support, test in zip(supports, response["tests"], strict=True):
            if test["rejected"]:
                selected = support
                confidence[selected] = max(1 - float(test["adjusted_p_value"]), 1 - float(instance["alpha"]))
                break
    return {"selected": selected, "confidence": confidence.tolist()}

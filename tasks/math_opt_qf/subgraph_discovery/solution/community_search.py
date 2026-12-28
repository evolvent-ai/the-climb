"""Independent ESSC proposal transcription from Wilson et al. (2014), §2.2."""

from __future__ import annotations

import numpy as np
from scipy.stats import binom


def community_search(adjacency: np.ndarray, start: np.ndarray, alpha: float) -> np.ndarray:
    """Iterate the paper's binomial-tail BH update to a fixed community.

    The 200-update and repeated-state guards bound finite execution. A cycle
    is not a fixed point and returns no community. With split observations this
    remains a proposal algorithm; inference uses the task's separate batch test.
    """
    degree = adjacency.sum(axis=1).astype(int)
    volume = max(float(degree.sum()), 1.0)
    current = np.sort(start)
    seen = set()
    for _ in range(200):
        key = tuple(current)
        if key in seen:
            return np.empty(0, dtype=int)
        seen.add(key)
        probability = float(degree[current].sum()) / volume
        observed = adjacency[:, current].sum(axis=1)
        pvalues = binom.sf(observed - 1, degree, probability)
        order = np.argsort(pvalues, kind="stable")
        accepted = np.flatnonzero(pvalues[order] <= alpha * np.arange(1, len(degree) + 1) / len(degree))
        updated = np.sort(order[:int(accepted[-1]) + 1]) if len(accepted) else np.empty(0, dtype=int)
        if np.array_equal(updated, current) or not len(updated):
            return updated
        current = updated
    return np.empty(0, dtype=int)


def extract_essc(adjacency: np.ndarray, alpha: float = 0.05) -> list[np.ndarray]:
    """Run the paper's highest-degree closed-neighborhood extraction schedule."""
    degree = adjacency.sum(axis=1)
    remaining = np.ones(len(degree), dtype=bool)
    communities = []
    while remaining.any():
        available = np.flatnonzero(remaining)
        vertex = int(available[np.argmax(degree[available])])
        start = np.union1d(np.flatnonzero(adjacency[vertex]), [vertex])
        community = community_search(adjacency, start, alpha)
        if not len(community) or not remaining[community].any():
            break
        remaining[community] = False
        if len(community) >= 2:
            communities.append(community)
    return communities

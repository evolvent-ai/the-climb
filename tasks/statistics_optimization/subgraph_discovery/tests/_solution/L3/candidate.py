"""Anomalous subgraph search with a nuisance model fitted to independent graphs."""

import numpy as np
from scipy.cluster.vq import ClusterError, kmeans2
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import ArpackError, eigsh
from scipy.special import expit, log_softmax

from local_scan import RATES, Mode, log_choose, sample_supports, select_support


def adjacency(edges, n):
    i, j = np.asarray(edges, dtype=int).reshape(-1, 2).T
    upper = csr_matrix((np.ones(len(i), np.float32), (i, j)), shape=(n, n))
    return upper + upper.T


def fit_degrees(d, exposure, shape):
    """Posterior mean under a Gamma prior and Poisson degree approximation."""
    mean = d.sum() / max(exposure.sum(), 1e-9)
    return (d + shape) / (exposure + shape / max(mean, 1e-9))


def block_starts(counts, degrees, rng):
    """Propose block partitions by clustering the regularized adjacency spectrum."""
    scale = diags(1 / np.sqrt(degrees + degrees.mean() + 1e-9))
    norm = scale @ counts @ scale
    try:
        values, vectors = eigsh(
            norm, k=5, which="LM", v0=rng.normal(size=len(degrees)), tol=1e-4, maxiter=300
        )
    except ArpackError:
        return
    order = np.argsort(-abs(values))
    # Estimate a conservative spectral noise floor from the mean squared eigenvalue.
    noise = 2 * np.linalg.norm(norm.data) / np.sqrt(len(degrees))
    for k in range(2, len(values) + 1):
        if abs(values[order[k - 1]]) < noise:
            break
        x = vectors[:, order[:k]]
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
        best, labels = np.inf, None
        for _ in range(3):
            try:
                centers, groups = kmeans2(x, k, iter=12, minit="++", missing="raise", rng=rng)
            except ClusterError:
                continue
            loss = np.square(x - centers[groups]).sum()
            if loss < best:
                best, labels = loss, groups
        if labels is not None:
            yield labels, k


def fit_blocks(counts, mask, copies, d, theta, shape, labels, k):
    """Alternate degree and block rates, then reassign by profiled likelihood."""
    for step in range(7):
        if np.bincount(labels, minlength=k).min() < 3:
            return None
        groups = np.eye(k)[labels]
        totals = counts @ groups
        pairs = groups.T @ totals
        for _ in range(3):
            weighted = theta[:, None] * groups
            exposure = copies * (mask @ weighted)
            rates = (pairs + 0.5) / np.maximum(weighted.T @ exposure, 1e-9)
            expected = (exposure * rates[labels]).sum(1)
            theta = np.sqrt(theta * fit_degrees(d, expected, shape))
        logits = totals @ np.log(rates).T - (d[:, None] + 0.5) * np.log(
            np.maximum(exposure @ rates.T, 1e-9)
        )
        new = logits.argmax(1)
        if step == 6 or np.array_equal(new, labels):
            p = np.outer(theta, theta) * rates[np.ix_(labels, labels)]
            return p, log_softmax(logits, axis=1).T
        labels = new


def background(counts, mask, copies, rng):
    """Penalize vertex labels and extra parameters against a degree-only fit."""
    d = counts.sum(axis=1).A1.astype(float)
    n = len(d)
    theta = (d + 0.5) / np.sqrt(max(copies * d.sum() / 2, 1))
    # Estimate the Gamma shape by overdispersion after four unshrunk updates.
    for step in range(14):
        exposure = copies * (mask @ theta.astype(mask.dtype))
        if step == 4:
            expected = exposure * d.sum() / max(exposure.sum(), 1e-9)
            excess = np.sum((d - expected) ** 2 - expected)
            shape = np.clip(expected @ expected / max(excess, 1e-9), 1, 1e3)
        if step < 4:
            update = (d + 0.5) / np.maximum(exposure, 1e-9)
        else:
            update = fit_degrees(d, exposure, shape)
        theta = np.sqrt(theta * update)

    def criterion(p, k):
        # log P(Y) omitting combinatorial constants shared by all partitions.
        entries = counts.tocoo(copy=False)
        observed = p[entries.row, entries.col]
        ll = copies * np.sum(mask * np.log1p(-p))
        ll += entries.data @ np.log(observed / (1 - observed))
        trials = max(mask.sum() * copies / 2, 2)
        return -ll / 2 + n * np.log(k) + k * (k + 1) / 4 * np.log(trials)

    central = np.clip(np.outer(theta, theta), 1e-5, 0.98)
    best, model = None, (central, None)
    if counts.nnz:
        for labels, k in block_starts(counts, d, rng):
            fit = fit_blocks(counts, mask, copies, d, theta, shape, labels, k)
            if fit is None:
                continue
            p, membership = fit
            p = np.clip(p, 1e-5, 0.98)
            if best is None:
                best = criterion(central, 1)
            score = criterion(p, k)
            if score < best:
                best, model = score, (p, membership)
    return model


def mean_field(graph, mask, p, x):
    """Damped variational fits from degree and residual spectral initializations."""
    n = len(mask)
    null = mask * p.astype(mask.dtype)
    expected = null.sum(1)
    degree = (graph.sum(axis=1).A1 - expected) / np.sqrt(np.maximum(expected, 1))
    scores = [degree + 0.3 * x]
    try:
        _, vectors = eigsh(
            graph.toarray() - null, k=3, which="LA", v0=np.ones(n), maxiter=300, tol=1e-3
        )
        for v in vectors.T:
            z = 2 * v / max(v.std(), 1e-9)
            scores.extend((z, -z))
    except ArpackError:
        pass  # A degree initialization is still available.
    fractions = np.geomspace(n ** (-2 / 3), 1 / 3, 4)
    q = np.column_stack([
        expit(2 * (s - np.quantile(s, 1 - f))) for s in scores for f in fractions
    ])

    # Only edges require distinct weights. Group similar fitted odds to share
    # sparse products between starts that use different enhancement rates.
    i, j = graph.nonzero()
    odds = np.log((1 - p[i, j]) / p[i, j])
    bins = np.searchsorted(np.quantile(odds, np.arange(1, 10) / 10), odds)
    groups = []
    for b in np.unique(bins):
        take = bins == b
        edges = csr_matrix(
            (np.ones(take.sum(), np.float32), (i[take], j[take])), shape=graph.shape
        )
        groups.append((edges, np.exp(odds[take].mean())))

    def fields(weights, rate):
        z = weights.astype(np.float32)
        pairs, hits = mask @ z, graph @ z
        score = (pairs - hits) * np.log1p(-rate)
        for edges, background_odds in groups:
            score += (edges @ z) * np.log1p(background_odds * rate)
        return score, pairs, hits

    prior = np.clip(q.mean(0), 2 / n, 0.5)
    rate, shift = 0.15, 0.3
    for _ in range(24):
        score, pairs, hits = fields(q, rate)
        logits = score + shift * x[:, None] - shift ** 2 / 2 + np.log(prior / (1 - prior))
        updated = expit(logits)
        baseline = null @ q.astype(np.float32)
        excess = (q * (hits - baseline)).sum(0)
        possible = (q * (pairs - baseline)).sum(0)
        rate = np.clip(excess / np.maximum(possible, 1e-9), 0.03, 0.98)
        prior = np.clip(updated.mean(0), 2 / n, 0.5)
        shift = np.clip(x @ updated / (updated.sum(0) + 6), 0, 1.5)
        q = 0.4 * q + 0.6 * updated

    hard = q > 0.5
    size = hard.sum(0)
    score, _, _ = fields(hard, rate)
    llr = (hard * (score / 2 + shift * x[:, None] - shift ** 2 / 2)).sum(0)
    score = llr - log_choose(n, size)
    modes = []
    for c in np.argsort(-score):
        if score[c] <= 0 or not 3 <= size[c] <= n / 2:
            continue
        previous = (m.mean > 0.5 for m in modes)
        if any(2 * (hard[:, c] & z).sum() >= (hard[:, c] | z).sum() for z in previous):
            continue
        modes.append(Mode(score[c], q[:, c]))
    return modes


def solve(instance: dict, seed: int, config: dict, evaluate_candidate) -> dict:
    """Fit on visible dyads, confirm one fixed batch and return membership scores."""
    n = instance["n"]
    empty = {"selected": [], "confidence": [0.0] * n}
    if not instance["edges"]:
        return empty

    # The public mask marks observed absences as well as observed edges.
    mask_rng = np.random.default_rng(instance["selection_mask_seed"])
    upper = np.triu(mask_rng.random((n, n)) < 0.5, 1)
    # Bound the memory of the dense log-likelihood grid at eight MiB.
    dense = len(RATES) * n * n * np.dtype(float).itemsize <= 8 * 1024**2
    mask = (upper | upper.T).astype(float if dense else np.float32)
    graph = adjacency(instance["edges"], n)
    backgrounds = instance["background_edges"]
    pooled = sum(adjacency(edges, n) for edges in backgrounds)
    rng = np.random.default_rng(seed)
    p, blocks = background(pooled, mask, len(backgrounds), rng)
    attr = np.asarray(instance["attributes"], dtype=float)
    x = attr[:, 0] if attr.size else np.zeros(n)
    x = x - np.median(x)
    scale = 1.4826 * np.median(abs(x))
    x = np.clip(x / max(scale, 1e-9), -6, 6)

    if dense:
        modes = sample_supports(graph, mask, p, x, blocks, rng, config)
    else:
        modes = mean_field(graph, mask, p, x)
    if not modes:
        return empty
    result = select_support(
        modes, mask, p, len(backgrounds), instance["search_budget"], evaluate_candidate
    )
    if result is None:
        return empty
    # Map the expected-Jaccard cutoff to the contract's membership threshold.
    # A tie at the boundary treats indistinguishable vertices alike.
    membership, cutoff = result
    threshold = 1 - instance["alpha"]
    cutoff = np.clip(cutoff, 1e-9, 1 - 1e-9)
    confidence = np.interp(membership, [0, cutoff, 1], [0, threshold, 1])
    selected = np.flatnonzero(confidence >= threshold).tolist()
    return {"selected": selected, "confidence": confidence.tolist()}

"""Annealed support search and a single, prespecified confirmation batch."""

from typing import NamedTuple

import numpy as np
from scipy.special import expit, gammaln, logsumexp, softmax, xlogy


# Under a planted support a dyad has probability p + r(1-p). Sample a
# common enhancement r on a coarse grid, allowing nearly complete cliques.
RATES = np.linspace(0.2, 0.98, 6)


class Mode(NamedTuple):
    score: float
    mean: np.ndarray
    samples: np.ndarray | None = None
    rates: np.ndarray | None = None


def log_choose(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def support_prior(n, blocks):
    """Mix unrestricted supports and supports concentrated in a learned block."""
    # Center the prior where the number of possible internal edges is O(n).
    # A log-uniform tail leaves room for very different support sizes.
    center = np.sqrt(2 * n)
    fields = np.zeros((1, n))
    pools = [np.arange(n)]
    if blocks is not None:
        labels = blocks.argmax(0)
        valid = np.flatnonzero(np.bincount(labels, minlength=len(blocks)) >= 3)
        fields = np.vstack((fields, np.maximum(blocks[valid], -6)))
        pools.extend(np.flatnonzero(labels == i) for i in valid)

    prior = np.full((len(pools), n + 1), -np.inf)
    increments = np.zeros((len(pools), n))
    for h, pool in enumerate(pools):
        k = np.arange(3, min(len(pool), n // 2) + 1)
        density = -0.5 * (np.log(k / center) / 0.35) ** 2 - np.log(k)
        mass = 0.95 * softmax(density) + 0.05 * softmax(-np.log(k))
        prior[h, k] = np.log(mass) - log_choose(len(pool), k)
        # Include the two boundary moves that would violate the size limits.
        increments[h, 2:k[-1] + 1] = np.diff(prior[h, 2:k[-1] + 2])
    if len(pools) > 1:
        prior[1:] -= np.log(len(pools) - 1)  # equal prior odds of either geometry
    return prior, increments, fields, pools, int(round(center))


def categorical(logits, rng):
    cumulative = np.cumsum(softmax(logits, axis=1), axis=1)
    return (rng.random((len(logits), 1)) > cumulative[:, :-1]).sum(1)


def cluster(samples, rates, energy):
    """Pool chains with overlapping majority supports and rank by free energy."""
    frequency = samples.mean(axis=0)
    majority = frequency > 0.5
    pending = np.argsort(-energy)
    modes = []
    while len(pending):
        anchor = majority[pending[0]]
        others = majority[pending]
        overlap = (others & anchor).sum(1)
        near = (overlap > 0) & (2 * overlap >= (others | anchor).sum(1))
        near[0] = True
        group, pending = pending[near], pending[~near]
        q = frequency[group].mean(0)
        entropy = -np.sum(xlogy(q, q) + xlogy(1 - q, 1 - q))
        modes.append(Mode(energy[group].mean() + entropy, q,
                          samples[:, group].reshape(-1, len(q)), rates[:, group].ravel()))
    return sorted(modes, key=lambda mode: -mode.score)


def sample_supports(graph, mask, p, x, blocks, rng, config):
    """Parallel Gibbs chains over support, enhancement, shift and geometry."""
    n = len(mask)
    chains = int(config.get("chains", 96))
    warmup = int(config.get("anneal_sweeps", 20))
    draws = int(config.get("sample_sweeps", 20))
    rows = np.arange(chains)
    weights = np.log1p(-RATES)[:, None, None] * mask
    i, j = graph.nonzero()
    null = np.maximum(p[i, j], 0.004)
    weights[:, i, j] = np.log1p(np.outer(RATES, (1 - null) / null))

    prior, increments, penalty, pools, start = support_prior(n, blocks)
    geometry = np.zeros(chains, dtype=int)
    if len(pools) > 1:
        geometry[::2] = 1 + np.arange((chains + 1) // 2) % (len(pools) - 1)
    z = np.zeros((chains, n), dtype=np.int8)
    for c in rows:
        pool = pools[geometry[c]]
        z[c, rng.choice(pool, size=min(start, len(pool)), replace=False)] = 1
    size = z.sum(1)
    rate = rng.integers(len(RATES), size=chains)
    field = (z.astype(float) @ weights)[rate, rows]
    has_attribute = x.any()
    shift = np.full(chains, 0.5) if has_attribute else np.zeros(chains)
    energy = np.zeros(chains)
    samples = np.empty((draws, chains, n), dtype=np.int8)
    rates = np.empty((draws, chains))

    for step in range(warmup + draws):
        beta = 0.45 + 0.55 * step / warmup if step < warmup else 1
        vertex = shift[:, None] * (x - shift[:, None] / 2) + penalty[geometry]
        uniforms = rng.random((n, chains))
        for i in rng.permutation(n):
            log_odds = field[:, i] + vertex[:, i] + increments[geometry, size - z[:, i]]
            new = uniforms[i] < expit(beta * log_odds)
            changed = np.flatnonzero(new != z[:, i])
            if changed.size:
                # A flip changes every other local log-odds by one column.
                delta = 1 - 2 * z[changed, i]
                field[changed] += delta[:, None] * weights[rate[changed], i]
                size[changed] += delta
                z[changed, i] = new[changed]

        # Refresh all interaction fields exactly while resampling the rate.
        state = z.astype(float)
        fields = state @ weights
        likelihood = np.einsum("gci,ci->cg", fields, state) / 2
        rate = categorical(beta * likelihood, rng)
        field = fields[rate, rows]
        total_x = state @ x
        if has_attribute:
            # A regularized positive shift in the standardized attribute.
            precision = 9 + beta * size
            mean = (4.5 + beta * total_x) / precision
            shift = np.clip(mean + rng.normal(size=chains) / np.sqrt(precision), 0, 2)
        if len(pools) > 1:
            score = state @ penalty.T + prior[:, size].T
            geometry = categorical(beta * score, rng)

        if step >= warmup:
            samples[step - warmup] = z
            rates[step - warmup] = RATES[rate]
            energy += (likelihood[rows, rate] + prior[geometry, size]
                       + (state * penalty[geometry]).sum(1)
                       + shift * (total_x - size * shift / 2) - 4.5 * (shift - 0.5) ** 2)
    return cluster(samples, rates, energy / draws)


def best_prefix(q, samples=None, weights=None):
    """Rank by membership and choose cardinality by estimated expected Jaccard."""
    order = np.argsort(-q, kind="stable")
    if samples is None:
        samples = q[None, :]  # plug-in approximation for a mean-field fit
    intersection = np.cumsum(samples[:, order], axis=1, dtype=float)
    union = samples.sum(1)[:, None] + np.arange(1, len(q) + 1) - intersection
    score = np.average(intersection / union, axis=0, weights=weights)
    return order[:max(2, 1 + score.argmax())]


def alternatives(mode):
    """Identify coherent subgroups of draws when one mode dominates."""
    fringe = (mode.mean > 0.15) & (mode.mean < 0.85)
    if fringe.sum() < 2:
        return
    centered = mode.samples[:, fringe] - mode.mean[fringe]
    _, directions = np.linalg.eigh(centered.T @ centered)
    signs = centered @ directions[:, -2:] > 0
    labels = signs @ np.array([1, 2])
    for label in np.argsort(-np.bincount(labels)):
        subgroup = mode.samples[labels == label]
        if len(subgroup) >= 0.1 * len(labels):
            yield best_prefix(subgroup.mean(0), subgroup)


def batch(modes, budget):
    """Propose actual mode estimates before seeing any confirmation result."""
    top = modes[0]
    proposals = [(i, best_prefix(m.mean, m.samples)) for i, m in enumerate(modes[:budget])
                 if m.score >= top.score - 10]
    if top.samples is not None and top.score - logsumexp([m.score for m in modes]) >= np.log(0.9):
        proposals = proposals[:1] + [(0, proposal) for proposal in alternatives(top)]
    chosen = []
    for i, vertices in proposals:
        support = set(vertices.tolist())
        # Avoid spending Bonferroni power on nearly identical supports.
        if any(len(support & prev) > 0.9 * len(support | prev) for _, prev in chosen):
            continue
        chosen.append((i, support))
        if len(chosen) == budget:
            break
    return [(i, sorted(vertices)) for i, vertices in chosen]


def excess_likelihood(samples, rates, supports, excess, mask, p, copies):
    """Gaussian approximation for the batch's aggregate excess counts.

    For a withheld dyad the excess is Y - (Y + sum(B))/(copies + 1).
    Its means add over supports. Only shared dyads contribute covariance.
    """
    vertices = np.unique(np.concatenate(supports))
    subset = np.ix_(vertices, vertices)
    missing = 1 - mask[subset]
    np.fill_diagonal(missing, 0)
    z = samples[:, vertices].astype(float)
    q = 1 - p[subset]
    c = copies / (copies + 1)
    null_var = c * missing * q * (1 - q)
    membership = [np.isin(vertices, s) for s in supports]
    m = len(supports)
    mean = np.empty((len(z), m))
    cov = np.empty((len(z), m, m))
    for a in range(m):
        for b in range(a, m):
            common = membership[a] & membership[b]
            inside = z * common
            first = ((inside @ (missing * q)) * inside).sum(1) / 2
            second = ((inside @ (missing * q**2)) * inside).sum(1) / 2
            if a == b:
                mean[:, a] = c * rates * first
            # Variance change when p is replaced by p + r(1-p) in the target.
            change = c**2 * rates * ((2 - rates) * second - first)
            cov[:, a, b] = cov[:, b, a] = common @ null_var @ common / 2 + change

    # Allow for uncertain fitted probabilities and discrete small counts.
    cov = 1.5 * cov + 0.5 * np.eye(m)
    residual = np.asarray(excess) - mean
    solved = np.linalg.solve(cov, residual[..., None])[..., 0]
    return -0.5 * (np.linalg.slogdet(cov)[1] + (residual * solved).sum(1))


def select_support(modes, mask, p, copies, budget, evaluate_candidate):
    """Only refine modes that passed the service's multiple-testing correction."""
    plan = batch(modes, budget)
    tests = evaluate_candidate([s for _, s in plan])["tests"]
    passed = [(i, s, t["excess_edges"]) for (i, s), t in zip(plan, tests, strict=True)
              if t["rejected"]]
    if not passed:
        return None
    indices, supports, excess = zip(*passed)
    confirmed = [modes[i] for i in sorted(set(indices))]
    top = confirmed[0]
    if top.samples is None:
        q = top.mean
        vertices = best_prefix(q)
    else:
        samples = np.concatenate([m.samples for m in confirmed])
        rates = np.concatenate([m.rates for m in confirmed])
        log_mass = np.concatenate([np.full(len(m.samples), m.score - np.log(len(m.samples)))
                                   for m in confirmed])
        correction = excess_likelihood(samples, rates, supports, excess, mask, p, copies)
        weights = softmax(log_mass + correction)
        q = weights @ samples
        vertices = best_prefix(q, samples, weights)
    return q, q[vertices[-1]]

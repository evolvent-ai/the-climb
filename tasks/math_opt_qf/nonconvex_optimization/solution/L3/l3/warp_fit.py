"""Cluster response profiles and locate peaks in high-order gradient differences."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks


def cluster_signatures(features):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    profile = np.log(np.maximum(features, 1e-100))
    profile -= np.mean(profile, axis=1)[:, None]
    profile -= np.median(profile, axis=0)
    profile = np.ascontiguousarray(
        profile / np.maximum(1e-20, np.linalg.norm(profile, axis=1)[:, None]), dtype=np.float32
    )
    dimension = len(profile)
    edges = []
    for start in range(0, dimension, 256):
        scores = profile[start : start + 256] @ profile.T
        ids = np.argpartition(-scores, 15, axis=1)[:, :15]
        edges.append(ids)
    nbs = np.vstack(edges)
    smoothed = np.mean(profile[nbs], axis=1)
    smoothed /= np.linalg.norm(smoothed, axis=1)[:, None]
    edges = []
    for start in range(0, dimension, 256):
        scores = smoothed[start : start + 256] @ smoothed.T
        edges.append(np.argpartition(-scores, 8, axis=1)[:, :8])
    links = np.vstack(edges)
    graph = csr_matrix(
        (
            np.ones(links.size, dtype=bool),
            (np.repeat(np.arange(dimension), links.shape[1]), links.ravel()),
        ),
        shape=(dimension, dimension),
    )
    num, labs = connected_components(graph, directed=False)
    from scipy.cluster.hierarchy import linkage, to_tree

    grouping = []
    for label in range(num):
        idx = np.flatnonzero(labs == label)
        if len(idx) <= 48:
            grouping.append(idx)
            continue
        tree = to_tree(linkage(smoothed[idx], method="average", metric="cosine"))
        queue = [tree]
        while queue:
            node = queue.pop()
            if node.count <= 48:
                grouping.append(idx[node.pre_order()])
                continue
            queue.extend([node.left, node.right])
    for label, idx in enumerate(grouping):
        labs[idx] = label
    counts = np.bincount(labs)
    labels = np.where(counts >= 12)[0]
    centers = [np.mean(profile[labs == label], axis=0) for label in labels]
    if not centers:
        return [np.arange(dimension)]
    for repeat in range(8):
        center = np.array(centers)
        center /= np.maximum(1e-20, np.linalg.norm(center, axis=1)[:, None])
        sims = profile @ center.T
        best = sims.argmax(axis=1)
        centers = []
        for index in range(len(center)):
            idx = np.flatnonzero(best == index)
            if len(idx) > 51:
                from scipy.cluster.hierarchy import fcluster, linkage

                link = linkage(profile[idx], method="average", metric="cosine")
                split = fcluster(link, t=2, criterion="maxclust")
                if min(sum(split == 1), sum(split == 2)) >= 8:
                    centers.extend([profile[idx[split == value]].mean(axis=0) for value in (1, 2)])
                    continue
            if len(idx) >= 10:
                centers.append(profile[idx].mean(axis=0))
    center = np.array(centers)
    center /= np.maximum(1e-20, np.linalg.norm(center, axis=1)[:, None])
    sims = profile @ center.T
    best = np.argmax(sims, axis=1)
    counts = np.bincount(best, minlength=len(center))
    sizes = np.clip(8 * np.rint(counts / 8), 24, 48).astype(int)
    while sizes.sum() != dimension:
        delta = 8 if sizes.sum() < dimension else -8
        valid = np.flatnonzero((sizes + delta >= 24) & (sizes + delta <= 48))
        if not len(valid):
            break
        sizes[valid[np.argmin((sizes[valid] - counts[valid]) * np.sign(delta))]] += delta
    if sizes.sum() == dimension:
        for repeat in range(3):
            counts = np.bincount(best, minlength=len(center))
            while np.any(counts > sizes):
                choices = np.flatnonzero(counts < sizes)
                items = np.flatnonzero((counts > sizes)[best])
                gaps = sims[items, best[items], None] - sims[np.ix_(items, choices)]
                row, col = np.unravel_index(np.argmin(gaps), gaps.shape)
                coord = items[row]
                new = choices[col]
                counts[best[coord]] -= 1
                counts[new] += 1
                best[coord] = new
            center = np.array([profile[best == idx].mean(axis=0) for idx in range(len(center))])
            center /= np.linalg.norm(center, axis=1)[:, None]
            sims = profile @ center.T
            if repeat < 2:
                best = np.argmax(sims, axis=1)
    return [np.flatnonzero(best == idx) for idx in np.unique(best)]


def trace_profiles(traces, order=6):
    profiles = []
    for _, _, step, grads in traces:
        diffs = np.diff(grads, n=order, axis=0)
        total = len(diffs) // 3
        prof = np.sqrt(np.mean(diffs[: total * 3].reshape(total, 3, -1) ** 2, axis=1))
        profiles.extend(prof)
    return np.ascontiguousarray(np.stack(profiles).T)


def random_trace(problem, length, step, axes):
    rng = problem.rng
    direction = rng.choice([-1.0, 1.0], len(axes)) * np.clip(1.0 / axes, 0.15, 2.0)
    center = rng.uniform(-0.9, 0.9, len(axes))
    start = center - 0.5 * (length - 1) * step * direction
    grads = np.stack([problem.grad(start + step * idx * direction) for idx in range(length)])
    return (start, direction, step, grads)


def kink_template(dist, step, sign):
    side = np.maximum(sign * dist, 0.0)
    return np.sqrt(side) * (1.0 + 1.5 * np.log(np.maximum(side * step, 1e-40)))


def trace_peaks(grads, step, order=6, whiten=False):
    original = None
    if whiten:
        original = np.diff(grads, n=order, axis=0)
        deriv = np.diff(grads, n=2, axis=0)
        grads = grads.copy()
        for start in range(0, len(grads), 42):
            end = min(len(grads), start + 42)
            window = deriv[max(0, start - 40) : end + 40]
            _, sing, right = np.linalg.svd(window, full_matrices=False)
            weights = 1 / np.maximum(sing, sing[0] * 1e-05 + 1e-100)
            if start == 0:
                residual = original.copy()
            residual[start:end] = original[start:end] @ right.T * weights
        diffs = residual
    else:
        diffs = np.diff(grads, n=order, axis=0)
    power = np.einsum("ij,ij->i", diffs, diffs)
    peaks = find_peaks(power, distance=3)[0]
    peaks = peaks[(peaks >= 3) & (peaks < len(diffs) - 3)]
    offsets = np.linspace(-1.5, 1.5, 49)
    index = np.arange(7 + order) - 3 - order / 2
    shapes = np.concatenate(
        [
            np.diff(kink_template(index[None, :] - offsets[:, None], step, sign), n=order)
            for sign in (1, -1)
        ]
    )
    shapes /= np.linalg.norm(shapes, axis=1)[:, None]
    if not len(peaks):
        return []
    sampled = diffs[peaks[:, None] + np.arange(-3, 4)]
    corr = shapes @ sampled
    dots = np.einsum("ijk,ijk->ij", corr, corr)
    choice = np.argmax(dots, axis=1)
    rows = np.arange(len(peaks))
    maxpower = dots[rows, choice]
    confidence = maxpower / np.maximum(np.sum(sampled**2, axis=(1, 2)), 1e-290)
    directions = corr[rows, choice] / np.sqrt(np.maximum(maxpower, 1e-290))[:, None]
    if original is not None:
        directions = np.einsum(
            "pi,pij->pj", shapes[choice], original[peaks[:, None] + np.arange(-3, 4)]
        )
        directions /= np.maximum(np.linalg.norm(directions, axis=1)[:, None], 1e-100)
    positions = peaks + order / 2 + offsets[choice % len(offsets)]
    return list(zip(positions, directions, confidence, np.sqrt(maxpower)))

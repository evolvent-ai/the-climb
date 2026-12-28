"""Classify the objective from differences and infer its orthogonal block partition."""

from __future__ import annotations

import numpy as np


def difference3(problem, base, direction, center_grad=None):
    if center_grad is None:
        center_grad = problem.grad(base)
    left = problem.grad(base - direction)
    right = problem.grad(base + direction)
    far = problem.grad(base + 2 * direction)
    change = far - right - 2 * (right - center_grad) + (center_grad - left)
    scale = abs(far) + 3 * abs(right) + 3 * abs(center_grad) + abs(left)
    return (change, scale)


def classify(problem):
    """Use the support and polynomial degree of directional differences.

    The unwarped Rosenbrock gradient is cubic, so its fourth difference vanishes.
    The quartic family retains block-local nonpolynomial terms. Mixed differences
    separate a local oscillatory interaction from the wider response of the warp.
    """
    origin, grad = (problem.origin, problem.initial_grad)
    rng = problem.rng
    dimension = len(origin)
    scores = abs(grad) * rng.uniform(0.1, 1.0, dimension)
    coord = np.argmax(scores)
    direction = np.zeros(dimension)
    direction[coord] = 1.5
    change, scale = difference3(problem, origin, direction, grad)
    selected = np.abs(change) > 1e-11 * scale
    if selected.sum() in (24, 32, 40, 48, dimension) and selected.sum() <= 64:
        fd4 = (
            problem.grad(origin - 2 * direction)
            + change
            - 3 * problem.grad(origin - direction)
            + 3 * grad
            - problem.grad(origin + direction)
        )
        if np.linalg.norm(fd4) < 1e-10 * np.linalg.norm(scale):
            return "rosen"
        return "quartic"
    for attempt in range(3):
        possible = selected.copy()
        possible[coord] = False
        if not possible.any():
            return "warp"
        candidates = np.flatnonzero(possible & (scores > np.quantile(scores[possible], 0.64)))
        if not len(candidates):
            candidates = np.flatnonzero(possible)
        other = rng.choice(candidates)
        second = np.zeros(dimension)
        second[other] = 1.5
        differences, levels = ([change], [scale])
        for amount in (-1.0, 1.0):
            diff, level = difference3(problem, origin + amount * second, direction)
            differences.append(diff)
            levels.append(level)
        test = differences[1] + differences[2] - 2 * change
        observable = abs(test) > 2e-11 * np.sum(levels, axis=0)
        if 0 < observable.sum() <= 48:
            return "levy"
        if not observable.any():
            continue
        if observable.sum() > 125 and attempt >= 1:
            break
    return "warp"


def partition(problem, family):
    origin, grad = (problem.origin, problem.initial_grad)
    rng = problem.rng
    dimension = len(origin)
    if dimension < 64:
        return [np.arange(dimension)]
    if family != "levy":
        return polynomial_groups(problem)
    if family == "levy" and dimension < 1200:
        return isolate_levy(problem)
    probability = 0.017 if family != "levy" else max(1 / dimension, 0.00037)
    score = abs(grad)
    prob = np.minimum(3.0, np.sqrt(score / np.median(score))) * probability
    prob *= probability / np.mean(prob)
    if family != "levy":
        prob = (problem.axis > np.quantile(problem.axis, 0.7)) * (0.017 / 0.3)
    profiles = []
    for iteration in range(180):
        active = rng.uniform(size=dimension) < prob
        if not active.any():
            active[rng.choice(dimension, p=prob / prob.sum())] = True
        direction = active * rng.uniform(0.9, 2.0, dimension) * rng.choice([-1.0, 1.0], dimension)
        if family == "levy":
            mask = problem.grad(origin + direction) != grad
        else:
            change, scale = difference3(problem, origin, direction, grad)
            mask = abs(change) > 3e-12 * (
                scale + problem.axis * np.median(abs(grad) / problem.axis)
            )
        profiles.append(mask)
        if iteration >= 13 and (iteration + 1) % 4 == 0:
            words = np.packbits(profiles, axis=0).T.copy()
            _, labels, counts = np.unique(words, axis=0, return_inverse=True, return_counts=True)
            if np.all(np.isin(counts, [24, 32, 40, 48])):
                if not np.any(counts == 48) or iteration >= 25:
                    break
            if (
                iteration >= 42
                and np.all(counts <= 48)
                and (np.sum(counts[counts < 20]) < 0.015 * dimension)
            ):
                break
    words = np.packbits(profiles, axis=0).T.copy()
    signatures, labels, counts = np.unique(words, axis=0, return_inverse=True, return_counts=True)
    big = np.where(counts >= 16)[0]
    if len(big):
        for label in np.flatnonzero(counts < 16):
            dist = np.unpackbits(signatures[big] ^ signatures[label], axis=1).sum(axis=1)
            labels[labels == label] = big[np.argmin(dist)]
    return [np.flatnonzero(labels == label) for label in np.unique(labels)]


def polynomial_groups(problem):
    rng, origin = (problem.rng, problem.origin)
    grad = problem.initial_grad
    remaining = np.ones(len(origin), bool)
    groups = []
    for turn in range(12):
        coords = np.flatnonzero(remaining)
        if len(coords) == 0:
            break
        if len(coords) <= 48 and turn > 0 and (len(coords) in (24, 32, 40, 48)):
            groups.append(coords)
            break
        weights = problem.axis[coords]
        weights = np.minimum(1.0, weights / np.quantile(weights, 0.8)) ** 2
        count = min(len(coords), max(1, len(coords) // 16))
        pivots = rng.choice(coords, count, replace=False, p=weights / weights.sum())
        if len(coords) < 240:
            pivots = np.array([coords[np.argmax(weights * problem.axis[coords])]])
        profiles = []
        for _ in range(20 if len(pivots) > 1 else 1):
            active = pivots[rng.uniform(size=len(pivots)) < 0.32] if len(pivots) > 1 else pivots
            direction = np.zeros_like(origin)
            direction[active] = rng.choice([-2.0, 2.0], len(active))
            delta, level = difference3(problem, origin, direction, grad)
            mask = abs(delta) > 5e-12 * (level + problem.axis * np.median(abs(grad) / problem.axis))
            profiles.append(mask[coords])
        profile = np.packbits(profiles, axis=0).T.copy()
        unique, ids, counts = np.unique(profile, axis=0, return_inverse=True, return_counts=True)
        for label in np.unique(ids[np.searchsorted(coords, pivots)]):
            if counts[label] in (24, 32, 40, 48) and unique[label].any():
                idx = coords[ids == label]
                groups.append(idx)
                remaining[idx] = False
        if turn == 11 and remaining.any():
            idx = np.flatnonzero(remaining)
            groups.extend(np.array_split(idx, max(1, round(len(idx) / 36))))
    return groups


def isolate_levy(problem):
    origin, grad = (problem.origin, problem.initial_grad)
    rng = problem.rng
    dimension = len(grad)
    remain = np.ones(dimension, dtype=bool)
    groups = []
    for attempt in range(3 * dimension // 24 + 5):
        if sum(remain) <= 48 and sum(remain) in (24, 32, 40, 48):
            groups.append(np.flatnonzero(remain))
            return groups
        options = np.flatnonzero(remain)
        if not len(options):
            return groups
        coord = rng.choice(
            options, p=(abs(grad[options]) + 1e-20) / sum(abs(grad[options]) + 1e-20)
        )
        direction = np.zeros(dimension)
        direction[coord] = 1.8
        change, scale = difference3(problem, origin, direction, grad)
        options = np.flatnonzero((abs(change) > 1e-10 * scale) & (np.arange(dimension) != coord))
        if not len(options):
            continue
        weights = (abs(grad[options]) + 1e-30) ** 0.33
        for trial in range(4):
            other = rng.choice(options, p=weights / weights.sum())
            second = np.zeros(dimension)
            second[other] = 2.0
            minus, mscale = difference3(problem, origin - second, direction)
            plus, pscale = difference3(problem, origin + second, direction)
            mask = abs(plus + minus - 2 * change) > 2e-11 * (pscale + mscale + 2 * scale)
            if mask.sum() in (24, 32, 40, 48) and mask[coord] and np.all(remain[mask]):
                groups.append(np.flatnonzero(mask))
                remain[mask] = False
                break
    if remain.any():
        groups.append(np.flatnonzero(remain))
    return groups


def bounded_solution(matrix, targets):
    """Fit center constraints by SVD and select a point in the public shift box.

    When the nullity is small, maximize the margin to the faces of [-3, 3]^n.
    These constraints use the published support of the shift distribution.
    """
    left, sing, right = np.linalg.svd(matrix, full_matrices=len(matrix) < matrix.shape[1])
    rank = int(np.sum(sing > sing[0] * 2e-08))
    point = np.asarray(targets) @ left[:, :rank] / sing[:rank] @ right[:rank]
    null = right[rank:]
    if len(null) == 1:
        direction = null[0]
        with np.errstate(divide="ignore"):
            end1 = (-3.00003 - point) / direction
            end2 = (3.00003 - point) / direction
        low = np.max(np.minimum(end1, end2))
        high = np.min(np.maximum(end1, end2))
        if low <= high:
            point += 0.5 * (low + high) * direction
    elif 1 < len(null) <= 8:
        from scipy.optimize import linprog

        con = np.c_[np.r_[null.T, -null.T], np.ones(2 * len(point))]
        res = linprog(
            np.r_[np.zeros(len(null)), -1.0],
            A_ub=con,
            b_ub=3.00003 - np.r_[point, -point],
            bounds=(None, None),
            method="highs",
        )
        if res.success:
            point += res.x[:-1] @ null
    return point

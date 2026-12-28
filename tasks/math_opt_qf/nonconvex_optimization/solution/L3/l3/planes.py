"""Detect and refine warp planes along line sweeps through the current estimate."""

from __future__ import annotations

import numpy as np

from .warp_fit import kink_template, trace_peaks


def compact_peak(grads, span, expected, step, grid=81, side=False):
    count = len(grads)
    degree = 4
    delta = np.diff(grads, n=degree, axis=0)
    options = np.linspace(expected - span, expected + span, grid)
    offsets = np.arange(count) - options[:, None]
    shapes = np.concatenate(
        [np.diff(kink_template(offsets, step, sign), n=degree) for sign in (1, -1)]
    )
    shapes /= np.maximum(1e-100, np.linalg.norm(shapes, axis=1)[:, None])
    dots = shapes @ delta
    power = np.einsum("ij,ij->i", dots, dots)
    idx = power.argmax()
    strength = np.sqrt(power[idx])
    result = (
        options[idx % grid],
        dots[idx] / max(1e-90, strength),
        power[idx] / max(1e-180, np.sum(delta**2)),
    )
    return result + (1 if idx < grid else -1,) if side else result


class PlaneModel:
    def __init__(self, groups):
        self.groups = groups
        self.rows = [[] for idx in groups]
        self.rhs = [[] for idx in groups]
        self.frame = [np.zeros((0, len(idx))) for idx in groups]

    def fit(self):
        for index, idx in enumerate(self.groups):
            rows = self.rows[index]
            if len(rows):
                self.frame[index] = np.linalg.qr(np.array(rows).T, mode="reduced")[0].T.copy()

    def accept(self, index, normal, threshold=0.2):
        if len(self.rows[index]) >= len(normal):
            return False
        if self.rows[index] and np.max(abs(np.asarray(self.rows[index]) @ normal)) > threshold:
            return False
        return True


def make_sweep(problem, model, base, length, width, slow):
    rng = problem.rng
    dim = len(base)
    center = base.copy()
    direction = np.zeros(dim)
    for pos, (idx, known) in enumerate(zip(model.groups, model.frame)):
        vec = rng.normal(size=len(idx))
        null = known
        if slow is not None:
            extra = slow[pos]
            if len(extra) and len(known) < 0.8 * len(idx):
                extra = extra[: min(len(extra), (len(idx) - len(known)) // 2)]
                null = np.linalg.qr(np.concatenate([known, extra]).T, mode="reduced")[0].T
        vec -= null @ vec @ null
        if np.linalg.norm(vec) > 1e-10:
            bound = np.minimum(problem.upper[idx] - center[idx], center[idx] - problem.lower[idx])
            vec /= max(
                1.0 / max(width, 0.001) * np.sqrt(np.mean(vec**2)),
                np.max(abs(vec) / np.maximum(bound, 0.01)),
            )
            direction[idx] = vec
    start = center - direction
    delta = 2.0 / (length - 1)
    grads = np.stack([problem.grad(start + j * delta * direction) for j in range(length)])
    return (start, direction, delta, grads)


def candidates(model, trace, priority=0.78):
    start, direction, step, grads = trace
    lists = []
    for pos, idx in enumerate(model.groups):
        if len(model.rows[pos]) >= len(idx):
            lists.append([])
            continue
        gblock = grads[:, idx]
        size = max(0.0001, np.sqrt(np.mean(direction[idx] ** 2)))
        raw = trace_peaks(gblock, step * size, 6)
        pool = []
        for loc, row, conf, power in sorted(raw, key=lambda item: -item[2]):
            if conf < priority or not model.accept(pos, row, 0.45):
                continue
            if any((abs(row @ item[1]) > 0.72 or abs(loc - item[0]) < 1.5 for item in pool)):
                continue
            pool.append((loc, row, conf))
        lists.append(pool)
    return lists


def refine_batch(problem, model, trace, lists, cut=0.88, twice=True):
    start, direction, step, _ = trace
    depth = 0
    while any(lists):
        position = start.copy()
        delta = np.zeros_like(start)
        items = []
        for pos, idx in enumerate(model.groups):
            pool = lists[pos]
            item = None
            while pool:
                loc, row, confidence = pool.pop(0)
                if model.accept(pos, row, 0.5):
                    item = (loc, row, confidence)
                    break
            items.append(item)
            if item is not None:
                position[idx] += loc * step * direction[idx]
                delta[idx] = direction[idx] * step * 0.23
        if not any((item is not None for item in items)):
            break
        depth += 1
        for repeat in range(2 if twice else 1):
            radius = 5
            observations = np.stack(
                [problem.grad(position + mult * delta) for mult in range(-radius, radius + 1)]
            )
            for pos, idx in enumerate(model.groups):
                if items[pos] is None:
                    continue
                oldrow = items[pos][1]
                eps = max(1e-15, np.sqrt(np.mean(delta[idx] ** 2)))
                peak, row, conf = compact_peak(observations[:, idx], 3.0, 5.0, eps)
                if (
                    conf < cut
                    or abs(oldrow @ row) < (0.62 if repeat == 0 else 0.9)
                    or (not model.accept(pos, row, 0.23))
                ):
                    items[pos] = None
                    delta[idx] = 0.0
                    continue
                position[idx] += (peak - radius) * delta[idx]
                delta[idx] *= 0.09
                items[pos] = (peak, row, conf)
            if not any((item is not None for item in items)):
                break
        for pos, idx in enumerate(model.groups):
            if items[pos] is not None:
                row = items[pos][1]
                model.rows[pos].append(row)
                model.rhs[pos].append(row @ position[idx])
        if depth >= 24:
            break
    model.fit()


def slow_directions(problem, groups, point, rounds=45):
    rng = problem.rng
    labels = np.zeros(len(point), int)
    for pos, idx in enumerate(groups):
        labels[idx] = pos
    samples = [[] for idx in groups]
    for _ in range(rounds):
        varied = rng.uniform(size=len(groups)) < 0.27
        trial = np.where(varied[labels], rng.uniform(-2.5, 2.5, len(point)), point)
        grad = problem.grad(trial)
        for pos in np.flatnonzero(~varied):
            samples[pos].append(grad[groups[pos]])
    return [
        np.linalg.svd(np.array(data), full_matrices=False)[2][: len(idx) // 2]
        for idx, data in zip(groups, samples)
    ]

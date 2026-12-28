"""Space-filling proposals and stage features on the evaluator's declared lattice."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal

import numpy as np

Point = tuple[bool | int | float, ...]


class Space:
    """Keep one deterministic column order and use only evaluator-provided bounds."""

    def __init__(self, domain, rng):
        self.rng = rng
        self.names = tuple(sorted(domain["parameters"]))
        specs = [domain["parameters"][name] for name in self.names]
        self.default = tuple(spec["default"] for spec in specs)
        self.kinds = [spec["type"] for spec in specs]
        lower = [Decimal(str(spec.get("min", 0))) for spec in specs]
        upper = [Decimal(str(spec.get("max", 1))) for spec in specs]
        steps = [Decimal(str(spec.get("step", 1))) for spec in specs]
        self.low = np.asarray(lower, dtype=float)
        self.high = np.asarray(upper, dtype=float)
        self.step = np.asarray(steps, dtype=float)
        # Stay on the lattice when the maximum is between two ticks.
        self.ticks = np.array([int((b - a) // s) for a, b, s in zip(lower, upper, steps)])
        self.digits = [max(0, -min(a.as_tuple().exponent, s.as_tuple().exponent))
                       for a, s in zip(lower, steps)]
        self.span = self.ticks * self.step
        self.boolean = np.flatnonzero(np.array(self.kinds) == "boolean")
        groups = defaultdict(list)
        for i, spec in enumerate(specs):
            if spec["type"] != "boolean" and self.ticks[i]:
                groups[spec.get("stage", self.names[i])].append(i)
        self.groups = [np.asarray(groups[name]) for name in sorted(groups)]
        self.blocks = self.groups + [np.array([i]) for i in self.boolean]

    def points(self, rows):
        """Quantize, restore exact JSON types and deduplicate in proposal order."""
        raw = np.clip(rows, self.low, self.high)
        ticks = np.clip(np.rint((raw - self.low) / self.step), 0, self.ticks)
        values = np.clip(self.low + self.step * ticks, self.low, self.high)
        columns = []
        for col, kind, digits in zip(values.T, self.kinds, self.digits):
            if kind == "boolean":
                columns.append(col.astype(bool).tolist())
            elif kind == "integer":
                columns.append(np.rint(col).astype(int).tolist())
            else:
                columns.append(col.round(digits).tolist())
        return list(dict.fromkeys(zip(*columns)))

    def draw(self, count):
        """Randomized Latin hypercube with equal mass per admissible level."""
        strata = np.column_stack([self.rng.permutation(count) for _ in self.names])
        unit = (strata + self.rng.random(strata.shape)) / count
        ticks = np.floor(unit * (self.ticks + 1))
        return self.low + self.step * np.minimum(ticks, self.ticks)

    def initial_design(self) -> list[Point]:
        """Pair the baseline with Boolean contrasts, global draws and single-stage trials."""
        default = np.asarray(self.default, dtype=float)
        rows = [default]
        for i in self.boolean:
            contrast = default.copy()
            contrast[i] = 1 - contrast[i]
            rows.append(contrast)
        # Every numeric stage has one controlled contrast. Interleave these
        # with whole-domain draws to learn interactions at the same time.
        design = self.draw(max(2, len(self.groups)))
        order = self.rng.permutation(len(self.groups))
        for j, row in enumerate(design):
            rows.append(row)
            if j < len(order):
                group = self.groups[order[j]]
                contrast = default.copy()
                contrast[group] = row[group]
                rows.append(contrast)
        return self.points(rows)

    def pool(self, count, parents):
        """Mix global strata, stage recombination and unbiased local mutations."""
        global_rows = self.draw(count)
        if not parents or not self.blocks:
            return self.points(global_rows)
        rng = self.rng
        starts = np.asarray(parents, dtype=float)[rng.integers(len(parents), size=count)]
        stages = starts.copy()
        selected = rng.integers(len(self.blocks), size=count)
        for j, group in enumerate(self.blocks):
            index = np.ix_(selected == j, group)
            stages[index] = global_rows[index]
        # A random radius per child permits both small and broad moves.
        # Scale relative to each public range and keep at least one tick.
        radius = rng.random((count, 1)) / np.sqrt(len(self.names))
        delta = rng.normal(size=starts.shape) * np.maximum(self.step, radius * self.span)
        local = starts + delta
        axes = starts.copy()
        index = (np.arange(count), rng.integers(len(self.names), size=count))
        axes[index] = local[index]
        return self.points(np.vstack((global_rows, stages, local, axes)))

    def geometry(self, points):
        return Geometry(self, points)


class Geometry:
    """Default-centered features scaled by the uniform lattice's pairwise RMS distance."""

    def __init__(self, space, points):
        raw = np.asarray(points, dtype=float).reshape(-1, len(space.names))
        # Two independent uniform draws on ticks 0..n differ by n(n+2)/6
        # in expected squared ticks. Use the same scaling rule in every stage.
        rms = space.step * np.sqrt(space.ticks * (space.ticks + 2) / 6)
        self.values = (raw - space.default) / np.where(rms > 0, rms, 1)
        self.categories = raw[:, space.boolean]
        self.groups = [self.values[:, group] for group in space.groups]


def distance(left, right):
    return np.maximum(0.0, (left ** 2).sum(1)[:, None] + (right ** 2).sum(1) - 2 * left @ right.T)


def nondominated(values):
    """Indices of the three-objective minimization front, retaining ties."""
    values = np.asarray(values, dtype=float).reshape(-1, 3)
    if not len(values):
        return np.array([], dtype=int)
    dominated = (values[:, None] <= values).all(2) & (values[:, None] < values).any(2)
    return np.flatnonzero(~dominated.any(0))

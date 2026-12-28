"""Exact three-dimensional cost hypervolume for the fixed NoC protocol.

Inputs are evaluator-owned measurements. Candidate reports are never accepted.
Calibration is separate from this deterministic arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable


REFERENCE = (1.5, 1.5, 1.5)
SCORE_UPPER_BOUND = 27.0
Point = tuple[float, float, float]


def checked_point(values: Iterable[float], *, positive: bool = False) -> Point:
    point = tuple(values)
    if len(point) != 3 or any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not math.isfinite(value) or value < 0 or (positive and value == 0)
        for value in point
    ):
        raise ValueError("Costs must be three finite, nonnegative numbers; anchors must be positive")
    return point


def nondominated(points: Iterable[Point]) -> tuple[Point, ...]:
    unique = sorted(set(checked_point(point) for point in points))
    return tuple(point for point in unique if not any(
        other != point and all(a <= b for a, b in zip(other, point)) for other in unique
    ))


def hypervolume(points: Iterable[Point], reference: Point = REFERENCE) -> float:
    """Union of [point, reference] boxes, computed by two nested sweep lines."""
    ref = checked_point(reference, positive=True)
    kept = nondominated(point for point in (checked_point(p) for p in points)
                        if all(value < edge for value, edge in zip(point, ref)))
    xs = sorted({point[0] for point in kept} | {ref[0]})
    volumes = []
    for x, next_x in zip(xs, xs[1:]):
        active = [(y, z) for px, y, z in kept if px <= x]
        ys = sorted({y for y, _ in active} | {ref[1]})
        area = math.fsum((next_y - y) * (ref[2] - min(z for py, z in active if py <= y))
                         for y, next_y in zip(ys, ys[1:]))
        volumes.append((next_x - x) * area)
    return math.fsum(volumes)


@dataclass(frozen=True)
class Calibration:
    anchor: Point
    baseline: tuple[Point, ...]

    def __post_init__(self) -> None:
        checked_point(self.anchor, positive=True)
        for point in self.baseline:
            checked_point(point, positive=True)
        if self.anchor not in self.baseline:
            raise ValueError("The third-clock anchor must be a valid member of the baseline points")
        if not 1 <= len(self.baseline) <= 5:
            raise ValueError("A calibration requires one to five valid physical points")

    def normalize(self, points: Iterable[Point]) -> tuple[Point, ...]:
        return tuple(tuple(value / anchor for value, anchor in zip(checked_point(p), self.anchor))
                     for p in points)

    @property
    def denominator(self) -> float:
        return hypervolume(self.normalize(self.baseline))

    def score(self, points: Iterable[Point]) -> float:
        materialized = tuple(points)
        if len(materialized) > 5:
            raise ValueError("One submission has at most five physical points")
        return hypervolume(self.normalize(materialized)) / self.denominator

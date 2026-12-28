"""Deterministic scoring of trusted, complete physical-flow observations."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

METRIC_NAMES = ("delay_ns", "power_mw", "area_um2")
REFERENCE_POINT = (150.0, 150.0, 150.0)
REQUIRED_POST_ROUTE_CHECKS = (
    "full_flow_completed",
    "extracted_parasitics",
    "signal_wires_present",
    "router_drc_clean",
    "antenna_clean",
    "klayout_drc_clean",
    "fixed_clock",
    "hold_clean",
)


class MetricError(ValueError):
    """A measured value or trusted observation violates the scoring contract."""


def finite_number(value: object, name: str, *, positive: bool = False) -> float:
    if type(value) not in {int, float}:
        raise MetricError(f"{name} is not numeric")
    try:
        result = float(value)
    except OverflowError as exc:
        raise MetricError(f"{name} is outside the finite numeric range") from exc
    if not math.isfinite(result) or (positive and result <= 0):
        raise MetricError(f"{name} is not a valid finite {'positive ' if positive else ''}number")
    return result


def normalize_metrics(metrics: Mapping[str, object], baseline: Mapping[str, object]) -> tuple[float, ...]:
    """Normalize real raw measurements using a grader-supplied measured baseline.

    This module supplies no baseline numbers. A changed evaluator requires new baseline evidence.
    """
    result = []
    for name in METRIC_NAMES:
        value = finite_number(metrics.get(name), name, positive=True)
        anchor = finite_number(baseline.get(name), f"baseline.{name}", positive=True)
        result.append(finite_number(100.0 * value / anchor, f"normalized.{name}", positive=True))
    return tuple(result)


def _points(points: Iterable[Sequence[float]], dimensions: int) -> list[tuple[float, ...]]:
    normalized = set()
    for point in points:
        if len(point) != dimensions:
            raise MetricError("point dimensionality does not match the reference")
        values = tuple(finite_number(value, "coordinate") for value in point)
        if any(value < 0 for value in values):
            raise MetricError("cost coordinates must be nonnegative")
        normalized.add(values)
    return sorted(normalized)


def non_dominated(points: Iterable[Sequence[float]], dimensions: int = 3) -> list[tuple[float, ...]]:
    unique = _points(points, dimensions)
    return [
        point for point in unique
        if not any(other != point and all(left <= right for left, right in zip(other, point))
                   for other in unique)
    ]


def _box_union(points: list[tuple[float, ...]], reference: tuple[float, ...]) -> float:
    if not points:
        return 0.0
    if len(reference) == 1:
        return reference[0] - min(point[0] for point in points)
    cuts = sorted({point[0] for point in points} | {reference[0]})
    return math.fsum(
        (right - left) * _box_union([point[1:] for point in points if point[0] <= left], reference[1:])
        for left, right in zip(cuts, cuts[1:])
    )


def hypervolume(
    points: Iterable[Sequence[float]], reference: Sequence[float] = REFERENCE_POINT,
) -> float:
    """Exact 1D–3D minimization-box union; points outside the reference have zero contribution."""
    if not 1 <= len(reference) <= 3:
        raise MetricError("only one to three objective dimensions are supported")
    bound = tuple(finite_number(value, "reference", positive=True) for value in reference)
    eligible = [point for point in _points(points, len(bound))
                if all(value < limit for value, limit in zip(point, bound))]
    return _box_union(non_dominated(eligible, len(bound)), bound)


def summarize_archive(
    records: Iterable[Mapping[str, object]], baseline: Mapping[str, object],
    reference: Sequence[float] = REFERENCE_POINT,
) -> dict[str, float | int]:
    """Score only successful post-route records from the broker's private observation ledger.

    loop-test and final use this same function after the same complete rollout and deadline rules.
    Low-fidelity values and candidate-supplied archives do not enter the score.
    """
    normalize_metrics(baseline, baseline)
    if len(reference) != 3:
        raise MetricError("the task archive has exactly three objectives")
    points = []
    for record in records:
        if record.get("status") != "ok" or record.get("fidelity") != "post_route":
            continue
        checks = record.get("checks")
        if not isinstance(checks, Mapping) or any(checks.get(key) is not True for key in REQUIRED_POST_ROUTE_CHECKS):
            raise MetricError("successful post-route record lacks a required physical check")
        measured = record.get("metrics")
        if not isinstance(measured, Mapping):
            raise MetricError("successful post-route record lacks measured objectives")
        points.append(normalize_metrics(measured, baseline))
    front = non_dominated(points)
    return {
        "hypervolume": hypervolume(points, reference),
        "hv_delay_power": hypervolume([(point[0], point[1]) for point in points], reference[:2]),
        "hv_delay_area": hypervolume([(point[0], point[2]) for point in points], (reference[0], reference[2])),
        "hv_power_area": hypervolume([(point[1], point[2]) for point in points], reference[1:]),
        "pareto_size": len(front),
        "valid_post_route": len(points),
    }

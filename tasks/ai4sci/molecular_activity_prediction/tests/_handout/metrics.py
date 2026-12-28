"""Public deterministic metrics. The grader carries its own pristine copy."""
from __future__ import annotations

import math


def finite_vector(values, n: int | None = None) -> list[float]:
    if not isinstance(values, (list, tuple)):
        raise ValueError("predictions must be a one-dimensional sequence")
    if n is not None and len(values) != n:
        raise ValueError("prediction count mismatch")
    out = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("prediction is not a number")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("prediction is not finite")
        out.append(number)
    return out


def average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    first = 0
    while first < len(order):
        last = first + 1
        while last < len(order) and values[order[last]] == values[order[first]]:
            last += 1
        rank = (first + last - 1) / 2 + 1
        for index in order[first:last]:
            result[index] = rank
        first = last
    return result


def correlation(x: list[float], y: list[float]) -> float | None:
    mx, my = math.fsum(x) / len(x), math.fsum(y) / len(y)
    xc, yc = [v - mx for v in x], [v - my for v in y]
    sx, sy = math.fsum(v * v for v in xc), math.fsum(v * v for v in yc)
    if sx == 0 or sy == 0:
        return None
    return max(-1.0, min(1.0, math.fsum(a * b for a, b in zip(xc, yc)) / math.sqrt(sx * sy)))


def regression_metrics(targets, predictions, lipid_ids) -> dict:
    y = finite_vector(targets)
    p = finite_vector(predictions, len(y))
    n = len(y)
    if n < 2 or len(lipid_ids) != n or len(set(lipid_ids)) != n:
        raise ValueError("invalid evaluation pool")
    if any(not isinstance(i, str) for i in lipid_ids):
        raise ValueError("molecule identifiers must be strings")
    mean = math.fsum(y) / n
    variance = math.fsum((v - mean) ** 2 for v in y)
    if variance <= 0:
        raise ValueError("constant evaluation target")
    sse = math.fsum((a - b) ** 2 for a, b in zip(y, p))
    k = max(1, math.ceil(0.1 * n))
    truth = set(sorted(range(n), key=lambda i: (-y[i], lipid_ids[i]))[:k])
    predicted = set(sorted(range(n), key=lambda i: (-p[i], lipid_ids[i]))[:k])
    hit_rate = len(truth & predicted) / k
    result = {
        "r2": 1 - sse / variance,
        "rmse": math.sqrt(sse / n),
        "mae": math.fsum(abs(a - b) for a, b in zip(y, p)) / n,
        "pearson": correlation(y, p),
        "spearman": correlation(average_ranks(y), average_ranks(p)),
        "hit_rate_at_10pct": hit_rate,
        "enrichment_at_10pct": hit_rate / (k / n),
        "n": n, "top_k": k,
        "status": "constant_prediction" if min(p) == max(p) else "ok",
    }
    if any(not math.isfinite(v) for v in result.values() if isinstance(v, (int, float))):
        raise ValueError("non-finite metric")
    return result


def source_average_metrics(by_source: dict) -> dict:
    """Give every source one equal vote, preserving negative R2 values.

    Native RMSE/MAE have different units and are only reported per source.
    A macro correlation is undefined if any source correlation is undefined.
    """
    if not isinstance(by_source, dict) or not by_source:
        raise ValueError("missing source metrics")
    groups = []
    for source, group in sorted(by_source.items()):
        if not isinstance(source, str) or not source or not isinstance(group, dict):
            raise ValueError("invalid source metrics")
        if type(group.get("n")) is not int or group["n"] < 2:
            raise ValueError("invalid source count")
        if finite_vector([group.get("r2")])[0] > 1:
            raise ValueError("invalid source R2")
        groups.append(group)
    result = {"r2": math.fsum(group["r2"] for group in groups) / len(groups),
              "n": sum(group["n"] for group in groups), "source_count": len(groups),
              "aggregation": "equal_source_mean", "rmse": None, "mae": None,
              "status": "ok"}
    for name in ("pearson", "spearman", "hit_rate_at_10pct", "enrichment_at_10pct"):
        values = [group.get(name) for group in groups]
        result[name] = (None if any(value is None for value in values)
                        else math.fsum(finite_vector(values)) / len(groups))
    return result

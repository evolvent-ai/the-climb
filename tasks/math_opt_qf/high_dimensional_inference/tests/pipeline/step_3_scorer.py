"""Authoritative grader-side normalization and scoring."""
from __future__ import annotations

import math

from metrics import score_suite as _score_suite


def score_suite(
    records: list[dict],
    outputs: list[dict],
    elapsed_s: float,
    **score_options,
) -> dict:
    if len(outputs) != len(records):
        return _score_suite([], [], elapsed_s, **score_options)
    normalized = []
    for record, output in zip(records, outputs, strict=True):
        if not isinstance(output, dict) or output.get("status") != "ok":
            normalized.append({"status": "error"})
            continue
        try:
            if set(output) != {"status", "lower", "upper"}:
                raise ValueError("unexpected output fields")
            count = len(record["truth"]["target_values"])
            lower, upper = output["lower"], output["upper"]
            if not isinstance(lower, list) or not isinstance(upper, list):
                raise ValueError("endpoints must be lists")
            if len(lower) != count or len(upper) != count:
                raise ValueError("endpoint count mismatch")
            left = [float(value) for value in lower]
            right = [float(value) for value in upper]
            if any(
                not math.isfinite(a)
                or not math.isfinite(b)
                or a > b
                or b - a > 100.0
                for a, b in zip(left, right, strict=True)
            ):
                raise ValueError("invalid endpoints")
            normalized.append({"status": "ok", "lower": left, "upper": right})
        except (KeyError, TypeError, ValueError, OverflowError):
            normalized.append({"status": "error"})
    return _score_suite(records, normalized, elapsed_s, **score_options)


__all__ = ["score_suite"]

"""Authoritative grader-side normalization and scoring."""

from __future__ import annotations

from contract import normalize_output
from metrics import score_suite as _score_suite


def score_suite(
    records: list[dict],
    outputs: list[dict],
    elapsed_s: float,
    **score_options,
) -> dict:
    normalized = []
    for record, output in zip(records, outputs):
        if not isinstance(output, dict) or output.get("status") != "ok":
            normalized.append({"status": "error"})
            continue
        try:
            value = normalize_output(record["instance"], output)
            calls = output.get("candidate_evaluations")
            budget = int(record["instance"]["search_budget"])
            if type(calls) is not int or not 0 <= calls <= budget:
                raise ValueError("trusted candidate-evaluation count is invalid")
            value["candidate_evaluations"] = calls
            value["candidate_evaluation_budget"] = budget
            normalized.append(value)
        except (KeyError, TypeError, ValueError, OverflowError):
            normalized.append({"status": "error"})
    if len(outputs) != len(records):
        normalized = []
    return _score_suite(records, normalized, elapsed_s, **score_options)


__all__ = ["score_suite"]

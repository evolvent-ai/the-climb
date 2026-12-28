"""Authoritative grader-side normalization and scoring."""

from __future__ import annotations

import json
import math
from functools import cache
from pathlib import Path

from contract import normalize_output
from metrics import P_VALUE_GRID, closed_form_uniform_allowance
from metrics import score_suite as _score_suite

_PROFILE_PATH = Path(__file__).resolve().parents[1] / "validity_reference.json"


@cache
def _reference_allowances() -> dict[str, float]:
    raw = json.loads(_PROFILE_PATH.read_text(encoding="utf-8"))
    if int(raw.get("schema_version", 0)) != 2:
        raise ValueError("unsupported validity-reference schema")
    values = raw.get("allowances")
    if not isinstance(values, dict) or not values:
        raise ValueError("validity-reference allowances are missing")
    normalized = {str(key): float(value) for key, value in values.items()}
    if any(
        not math.isfinite(value) or not 0.0 <= value <= 1.0
        for value in normalized.values()
    ):
        raise ValueError("validity-reference allowance is invalid")
    sample_sizes = raw.get("sample_sizes")
    if not isinstance(sample_sizes, dict) or not sample_sizes:
        raise ValueError("validity-reference sample sizes are missing")
    checks = len(sample_sizes) * (len(P_VALUE_GRID) + 1)
    expected = {
        f"{group}@@{threshold:.3f}": closed_form_uniform_allowance(
            int(sample_size), threshold, checks
        )
        for group, sample_size in sample_sizes.items()
        for threshold in P_VALUE_GRID
    }
    if (
        raw.get("contract") != "exact_uniform_binomial_acceptance_cp_envelope"
        or raw.get("simultaneous_checks") != checks
        or set(normalized) != set(expected)
        or any(
            not math.isclose(normalized[key], value, rel_tol=0.0, abs_tol=1e-15)
            for key, value in expected.items()
        )
    ):
        raise ValueError("validity-reference contract is inconsistent")
    return normalized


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
            normalized.append(
                normalize_output(
                    record["instance"],
                    output,
                    generator_calls=int(output.get("generator_calls", 0)),
                )
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            normalized.append({"status": "error"})
    if len(outputs) != len(records):
        normalized = []
    if (
        score_options.get("strict", True)
        and "reference_allowances" not in score_options
    ):
        score_options["reference_allowances"] = _reference_allowances()
    return _score_suite(records, normalized, elapsed_s, **score_options)


__all__ = ["score_suite"]

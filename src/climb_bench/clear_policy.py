"""Versioned practical superiority flags from original ladder inputs.

Callers own scientific validity and reference eligibility. This module owns
only the declared comparison; reward and horizon remain with their scorers.
The adjacent JSON registry is also shipped with standalone grader installs.
"""

from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path
from typing import TypedDict


LEVELS = ("l1", "l2", "l3")
_REGISTRY_BYTES = Path(__file__).with_suffix(".json").read_bytes()
_REGISTRY = json.loads(_REGISTRY_BYTES)
POLICY_VERSION: str = _REGISTRY["version"]
POLICY_SHA256 = hashlib.sha256(_REGISTRY_BYTES).hexdigest()


class Comparison(TypedDict):
    reference: float | int | None
    eligible: bool
    delta: float | int | None
    threshold: float | int | None
    raw_comparison: bool | None
    status: str


class ClearSnapshot(TypedDict):
    task: str
    metric: str
    direction: str
    margin: dict
    candidate: float | int | None
    valid: bool
    references: dict[str, Comparison]
    source_commit: str


class StrictClearResult(TypedDict):
    l1_clear: int
    l2_clear: int
    l3_clear: int
    clear_policy: str
    clear_policy_sha256: str
    clear_snapshot: ClearSnapshot


def load_policy_registry() -> dict:
    """Return an independent copy of the exact versioned policy registry."""
    return json.loads(_REGISTRY_BYTES)


def _task_key(task: str) -> str:
    if task in _REGISTRY["tasks"]:
        return task
    # Basenames are unique in this registry; arbitrary paths are not aliases.
    matches = [key for key in _REGISTRY["tasks"] if key.rsplit("/", 1)[-1] == task]
    if len(matches) != 1:
        raise ValueError(f"Unknown strict-clear task: {task!r}")
    return matches[0]


def get_task_policy(task: str) -> dict:
    """Read a policy by its canonical task path or unique task basename."""
    return load_policy_registry()["tasks"][_task_key(task)]


def _finite(value: object) -> float | int | None:
    if type(value) not in (int, float):
        return None
    try:
        return value if math.isfinite(value) else None
    except OverflowError:
        return None


def evaluate_strict_clear(
    task: str,
    candidate: float | int | None,
    references: Mapping[str, float | int | None],
    *,
    valid: bool,
    eligible: Mapping[str, bool],
) -> StrictClearResult:
    """Compare L1/L2/L3 using original metric values and existing gates.

    ``valid`` includes all original candidate/scientific/resource gates;
    ``eligible`` is the consumer's existing decision for each lower-case level.
    Missing, malformed or nonfinite measurements produce false helper flags and
    JSON-safe null snapshots; reporting callers retain unknown coverage.
    A known invalid candidate remains invalid when its metric is absent, once
    the receiving reference and threshold are evaluable.
    ``raw_comparison`` records the numeric predicate
    independently of those gates. Unknown tasks or unavailable/invalid policy
    parameters raise ValueError: a policy configuration error is not a model
    failure. No input is rounded, and no old reward or horizon is calculated.
    """
    key = _task_key(task)
    policy = _REGISTRY["tasks"][key]
    margin = policy["margin"]
    if not isinstance(margin, dict) or set(margin) != {"mode", "value"}:
        raise ValueError(f"Invalid strict-clear margin schema for {key}")
    amount = _finite(margin["value"])
    mode = margin["mode"]
    direction = policy["direction"]
    if (amount is None or amount <= 0
            or mode not in ("absolute", "relative_to_reference")
            or direction not in ("higher", "lower")):
        raise ValueError(f"Invalid strict-clear policy for {key}")

    candidate_raw = _finite(candidate)
    comparisons: dict[str, Comparison] = {}
    flags = {}
    for level in LEVELS:
        reference = _finite(references.get(level))
        reference_eligible = eligible.get(level) is True
        delta = threshold = raw_comparison = None
        if reference is None:
            status = "missing_or_nonfinite_reference"
        elif mode == "relative_to_reference" and reference <= 0:
            status = "nonpositive_relative_reference"
        else:
            delta = _finite(amount * reference if mode == "relative_to_reference" else amount)
            if delta is None or delta <= 0:
                status = "nonpositive_or_nonfinite_delta"
            else:
                threshold = _finite(reference + delta if direction == "higher" else reference - delta)
                if threshold is None:
                    status = "nonfinite_threshold"
                else:
                    # Form the receiving threshold directly. Subtracting the
                    # two metrics can misclassify equality after cancellation.
                    if candidate_raw is not None:
                        raw_comparison = (candidate_raw > threshold if direction == "higher"
                                          else candidate_raw < threshold)
                    if not reference_eligible:
                        status = "ineligible_reference"
                    elif valid is not True:
                        status = "invalid_candidate"
                    elif candidate_raw is None:
                        status = "missing_or_nonfinite_candidate"
                    else:
                        status = "clear" if raw_comparison else "within_margin"
        flags[f"{level}_clear"] = int(status == "clear")
        comparisons[level] = {
            "reference": reference,
            "eligible": reference_eligible,
            "delta": delta,
            "threshold": threshold,
            "raw_comparison": raw_comparison,
            "status": status,
        }

    return {
        **flags,
        "clear_policy": POLICY_VERSION,
        "clear_policy_sha256": POLICY_SHA256,
        "clear_snapshot": {
            "task": key,
            "metric": policy["metric"],
            "direction": direction,
            "margin": dict(margin),
            "candidate": candidate_raw,
            "valid": valid is True,
            "references": comparisons,
            "source_commit": _REGISTRY["source_commit"],
        },
    }

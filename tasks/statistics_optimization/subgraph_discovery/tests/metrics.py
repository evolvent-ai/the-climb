"""Jaccard localization with independent whole-procedure null diagnostics."""

from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.stats import binom

NOMINAL_ERROR = 0.10
SCREEN_CONFIDENCE_ERROR = 0.01
FINAL_CONFIDENCE_ERROR = 0.04
UTILITY_FLOOR = 0.05
REFERENCE_TIME_SEC = 5100.0
PRIMARY_NULL_STRATA = ("expected_degree_null", "dcbm_null", "essc_er_null")
PRIMARY_ALTERNATIVE_STRATA = (
    "expected_degree_connected_dense",
    "dcbm_connected_clique",
    "dcbm_shifted_block",
    "essc_single_community",
)


def bernoulli_kl(observed: float, probability: float) -> float:
    """Bernoulli KL divergence, with its continuous endpoint limits."""
    if probability <= 0:
        return 0.0 if observed == 0 else math.inf
    if probability >= 1:
        return 0.0 if observed == 1 else math.inf
    first = observed * math.log(observed / probability) if observed else 0.0
    second = (1 - observed) * math.log((1 - observed) / (1 - probability)) if observed < 1 else 0.0
    return max(0.0, first + second)


def risk_tail_bound(events: int, count: int, nominal: float = NOMINAL_ERROR) -> float:
    """Hoeffding's binomial domination in its guaranteed upper-tail region.

    For independent Bernoulli errors of mean risk <= nominal, their upper tail
    at events is bounded by Binomial(count, nominal) when events - 1 is at least
    count * nominal. Outside that region the bound is one. See Tang and Tang
    (2019), arXiv:1908.10024, Theorem 2.1 (Hoeffding 1956).
    """
    if not count or events - 1 < count * nominal:
        return 1.0
    return float(binom.sf(events - 1, count, nominal))


def risk_interval(events: int, count: int, tail_error: float) -> tuple[float, float]:
    """Invert the two one-sided KL bounds for the average error probability."""
    if not count:
        return 0.0, 1.0
    observed = events / count
    cutoff = math.log(1 / tail_error) / count
    low, high = 0.0, observed
    for _ in range(55):
        middle = (low + high) / 2
        if bernoulli_kl(observed, middle) > cutoff:
            low = middle
        else:
            high = middle
    lower = high if events else 0.0
    low, high = observed, 1.0
    for _ in range(55):
        middle = (low + high) / 2
        if bernoulli_kl(observed, middle) > cutoff:
            high = middle
        else:
            low = middle
    return lower, low if events < count else 1.0


def _pairwise_stability(records: list[dict], outputs: list[dict]) -> float:
    groups: dict[str, list[set[int]]] = {}
    for record, output in zip(records, outputs, strict=True):
        if record["truth"].get("stability_only", False):
            selected = set(output["selected"]) if _output_is_valid(record["instance"], output) else set()
            groups.setdefault(str(record["truth"]["dataset_id"]), []).append(selected)
    values = []
    for runs in groups.values():
        for first, second in itertools.combinations(runs, 2):
            union = first | second
            values.append(len(first & second) / len(union) if union else 1.0)
    return float(np.mean(values)) if values else 1.0


def _error_summary(values: list[int], error: float, checks: int) -> dict:
    events, count = sum(values), len(values)
    lower, upper = risk_interval(events, count, error / (2 * checks))
    return {"events": events, "cases": count, "observed_rate": events / count,
            "lower_bound": lower, "upper_bound": upper,
            "nominal_error": NOMINAL_ERROR,
            "adequacy_tail_bound": risk_tail_bound(events, count),
            "upper_certifies_nominal": upper <= NOMINAL_ERROR}


def _output_is_valid(instance: dict, output: dict) -> bool:
    if not isinstance(output, dict) or output.get("status") != "ok":
        return False
    n, budget = int(instance["n"]), int(instance["search_budget"])
    selected, calls = output.get("selected"), output.get("candidate_evaluations")
    if (not isinstance(selected, list)
            or any(type(vertex) is not int or not 0 <= vertex < n for vertex in selected)
            or len(set(selected)) != len(selected)
            or type(calls) is not int or not 0 <= calls <= budget):
        return False
    try:
        confidence = np.asarray(output.get("confidence", []), dtype=float)
    except (TypeError, ValueError):
        return False
    return bool(confidence.shape == (n,) and np.isfinite(confidence).all()
                and np.all((confidence >= 0) & (confidence <= 1))
                and set(selected) == set(np.flatnonzero(confidence >= 1 - float(instance["alpha"]))))


def score_suite(
    records: list[dict], outputs: list[dict], elapsed_s: float, *,
    strict: bool = True, reference_bounds: dict | None = None, stage: str = "final",
) -> dict:
    """Score complete procedure outputs; risk tolerances never depend on references."""
    del reference_bounds
    if stage not in {"screen", "final"}:
        raise ValueError("unknown evaluation stage")
    if not records or len(records) != len(outputs):
        return {"metric": 0.0, "utility": 0.0, "validity": 0.0, "efficiency": 0.0,
                "correctness": 0, "screening_reject": 1, "failure_mode": "F1_execution_or_schema"}
    null_groups: dict[str, list[int]] = {}
    primary_groups: dict[str, list[int]] = {}
    localization: dict[str, list[float]] = {}
    recalls, jaccards, f1s, precisions, fdps, call_ratios = [], [], [], [], [], []
    valid_outputs = 0
    for record, output in zip(records, outputs, strict=True):
        truth = record["truth"]
        budget = int(record["instance"]["search_budget"])
        output_ok = _output_is_valid(record["instance"], output)
        selected = set(output["selected"]) if output_ok else set()
        valid_outputs += int(output_ok)
        call_ratios.append(output["candidate_evaluations"] / budget if output_ok else 1.0)
        if truth.get("stability_only", False):
            continue
        stratum, family, scale = str(truth["stratum"]), str(truth["family_id"]), str(truth["scale"])
        if truth["is_null"]:
            event = int(bool(selected) or not output_ok)
            primary_groups.setdefault(stratum, []).append(event)
            for key in ("pooled", f"family:{family}", f"macro_scale:{stratum}:{scale}"):
                null_groups.setdefault(key, []).append(event)
            continue
        planted = set(truth["planted"])
        overlap = len(selected & planted) if output_ok else 0
        recall = overlap / max(len(planted), 1)
        precision = overlap / max(len(selected), 1)
        jaccard = overlap / max(len(selected | planted), 1)
        recalls.append(recall)
        precisions.append(precision)
        jaccards.append(jaccard)
        f1s.append(2 * overlap / max(len(selected) + len(planted), 1))
        fdps.append(len(selected - planted) / max(len(selected), 1) if output_ok else 1.0)
        localization.setdefault(stratum, []).append(jaccard)
    error = SCREEN_CONFIDENCE_ERROR if stage == "screen" else FINAL_CONFIDENCE_ERROR
    checks = max(len(primary_groups), 1)
    interval_checks = checks + len(null_groups)
    primary = {key: _error_summary(values, error, interval_checks) for key, values in primary_groups.items()}
    primary_complete = bool(primary) and (not strict or set(primary) == set(PRIMARY_NULL_STRATA))
    rejected = any(row["adequacy_tail_bound"] <= error / checks for row in primary.values())
    validity_pass = primary_complete and not rejected
    diagnostics = {key: _error_summary(values, error, interval_checks) for key, values in null_groups.items()}
    macro_jaccards = {key: float(np.mean(values)) for key, values in localization.items()}
    quality = float(np.mean(list(macro_jaccards.values()))) if macro_jaccards else 0.0
    alternatives_complete = bool(localization) and (not strict or set(localization) == set(PRIMARY_ALTERNATIVE_STRATA))
    correctness = int(valid_outputs == len(outputs) and alternatives_complete)
    passed = correctness == 1 and validity_pass and quality >= UTILITY_FLOOR
    smallest_tail = min((row["adequacy_tail_bound"] for row in primary.values()), default=0.0)
    worst_ratio = error / checks / max(smallest_tail, 1e-300)
    return {
        "metric": quality if passed else 0.0,
        "utility": quality, "quality": quality,
        "validity": min(1.0, 1 / max(worst_ratio, 1e-300)) if primary_complete else 0.0,
        "efficiency": 1.0, "runtime_efficiency": REFERENCE_TIME_SEC / (REFERENCE_TIME_SEC + max(elapsed_s, 0.0)),
        "call_efficiency": 1 - float(np.mean(call_ratios)),
        "candidate_evaluation_ratio": float(np.mean(call_ratios)),
        "mean_jaccard": float(np.mean(jaccards)) if jaccards else 0.0,
        "macro_mean_jaccard": quality,
        "mean_recall": float(np.mean(recalls)) if recalls else 0.0,
        "low_recall": float(np.quantile(recalls, 0.2)) if recalls else 0.0,
        "mean_precision": float(np.mean(precisions)) if precisions else 0.0,
        "mean_f1": float(np.mean(f1s)) if f1s else 0.0,
        "mean_false_discovery_proportion": float(np.mean(fdps)) if fdps else 0.0,
        "stability": _pairwise_stability(records, outputs),
        "thresholded_pass_rate": float(np.mean([value >= UTILITY_FLOOR for value in macro_jaccards.values()])) if macro_jaccards else 0.0,
        "strict_validity": int(strict), "reference_configured": 1,
        "screening_reject": int(rejected), "correctness": correctness,
        "worst_gate_ratio": worst_ratio,
        "worst_validity_bound": max((row["upper_bound"] for row in primary.values()), default=1.0),
        "nominal_upper_certified": int(primary_complete and all(row["upper_certifies_nominal"] for row in primary.values())),
        "nominal_adequacy_pass": int(validity_pass), "primary_null_group_count": len(primary),
        "failure_mode": "F1_execution_or_schema" if not correctness else "F2_nominal_adequacy_rejected" if not validity_pass else "F3_degenerate" if quality < UTILITY_FLOOR else "pass",
        "null_primary": primary, "null_diagnostics": diagnostics, "localization_by_macro": macro_jaccards,
    }

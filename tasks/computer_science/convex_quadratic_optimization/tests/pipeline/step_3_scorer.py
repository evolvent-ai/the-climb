"""Private QCQP checker and robust wall-clock target-hitting AUC."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from problem_core import (
    MAX_REPORTED_CHECKPOINTS,
    QUALITY_CLOSURE_TARGETS,
    constraint_values,
    evaluate_point,
    load_case,
    objective_value_gradient,
)


def load_reference(path: str) -> dict:
    with np.load(path, allow_pickle=False) as raw:
        return {key: raw[key] for key in raw.files}


def load_scoring_context(instance_path: str, reference_path: str) -> tuple[dict, dict]:
    """Load one grader-private case/certificate pair once per evaluated instance."""
    return load_case(instance_path), load_reference(reference_path)


def _quality_detail(case: dict, reference: dict, solution) -> dict:
    checked = evaluate_point(case, solution)
    if checked["valid"] != 1.0 or not math.isfinite(checked["objective"]):
        return {
            "quality_error": float("inf"),
            "objective_gap": float("inf"),
            "closure": 0.0,
            **checked,
        }
    objective_star = float(reference["objective_star"])
    objective_gap = max(
        (float(checked["objective"]) - objective_star)
        / (1.0 + abs(objective_star)),
        0.0,
    )
    quality_error = max(
        objective_gap,
        float(checked["max_violation"]),
        float(checked["box_violation"]),
    )
    initial_error = max(float(reference["initial_error"]), 1e-12)
    floor = float(reference["reference_floor"])
    if quality_error <= floor:
        closure = 1.0
    elif quality_error >= initial_error or not math.isfinite(quality_error):
        closure = 0.0
    else:
        closure = math.log(initial_error / quality_error) / math.log(
            initial_error / floor
        )
    return {
        "quality_error": quality_error,
        "objective_gap": objective_gap,
        "closure": max(0.0, min(1.0, closure)),
        **checked,
    }


def score_solution(instance_path: str, reference_path: str, solution) -> dict:
    """Final-quality diagnostic retained for certificate and public tests."""
    case, reference = load_scoring_context(instance_path, reference_path)
    detail = _quality_detail(case, reference, solution)
    return {"score": detail["closure"], **detail}


def score_trajectory_data(
    case: dict,
    reference: dict,
    run: dict,
    time_limit: float,
) -> dict:
    try:
        horizon = float(time_limit)
    except (TypeError, ValueError):
        horizon = math.nan
    if run.get("status") != "ok" or not math.isfinite(horizon):
        return {"score": 0.0, "targets_hit": 0, "best_quality_error": math.inf}
    checkpoints = run.get("checkpoints")
    if horizon <= 0.0 or not isinstance(checkpoints, list) or not checkpoints:
        return {"score": 0.0, "targets_hit": 0, "best_quality_error": math.inf}
    if len(checkpoints) > MAX_REPORTED_CHECKPOINTS + 1:
        return {"score": 0.0, "targets_hit": 0, "best_quality_error": math.inf}

    hit_times: list[float | None] = [None] * len(QUALITY_CLOSURE_TARGETS)
    best_closure = 0.0
    best_error = max(float(reference["initial_error"]), 1e-12)
    previous_time = 0.0
    final_detail = None
    final_count = 0

    for index, checkpoint in enumerate(checkpoints):
        if not isinstance(checkpoint, dict):
            return {"score": 0.0, "targets_hit": 0, "best_quality_error": math.inf}
        raw_time = checkpoint.get("elapsed_s")
        if isinstance(raw_time, bool):
            return {"score": 0.0, "targets_hit": 0, "best_quality_error": math.inf}
        try:
            elapsed = float(raw_time)
        except (TypeError, ValueError):
            return {"score": 0.0, "targets_hit": 0, "best_quality_error": math.inf}
        if (
            not math.isfinite(elapsed)
            or elapsed < previous_time
            or elapsed < 0.0
            or elapsed > horizon + 0.05
        ):
            return {"score": 0.0, "targets_hit": 0, "best_quality_error": math.inf}
        kind = checkpoint.get("kind")
        if kind == "final":
            final_count += 1
            if index != len(checkpoints) - 1:
                return {"score": 0.0, "targets_hit": 0, "best_quality_error": math.inf}
        elif kind != "checkpoint":
            return {"score": 0.0, "targets_hit": 0, "best_quality_error": math.inf}

        detail = _quality_detail(case, reference, checkpoint.get("solution"))
        if detail["valid"] != 1.0:
            return {"score": 0.0, "targets_hit": 0, "best_quality_error": math.inf}
        best_error = min(best_error, float(detail["quality_error"]))
        best_closure = max(best_closure, float(detail["closure"]))
        for target_index, target in enumerate(QUALITY_CLOSURE_TARGETS):
            if hit_times[target_index] is None and best_closure + 1e-12 >= target:
                hit_times[target_index] = min(elapsed, horizon)
        if kind == "final":
            final_detail = detail
        previous_time = elapsed

    if final_count != 1 or final_detail is None:
        return {"score": 0.0, "targets_hit": 0, "best_quality_error": math.inf}
    credits = [
        0.0 if hit is None else max(0.0, 1.0 - hit / horizon)
        for hit in hit_times
    ]
    return {
        "score": sum(credits) / len(credits),
        "targets_hit": sum(hit is not None for hit in hit_times),
        "target_hit_times": hit_times,
        "best_quality_error": best_error,
        "best_closure": best_closure,
        "final_quality_error": float(final_detail["quality_error"]),
        "final_closure": float(final_detail["closure"]),
    }


def score_trajectory(
    instance_path: str,
    reference_path: str,
    run: dict,
    time_limit: float,
) -> dict:
    case, reference = load_scoring_context(instance_path, reference_path)
    return score_trajectory_data(case, reference, run, time_limit)


def suite_score(records: list[dict], details: list[dict]) -> float:
    if len(records) != len(details) or not details:
        return 0.0
    grouped: dict[str, list[float]] = defaultdict(list)
    for record, detail in zip(records, details, strict=True):
        grouped[str(record["profile"])].append(
            max(0.0, min(1.0, float(detail.get("score", 0.0))))
        )
    class_scores = [sum(values) / len(values) for values in grouped.values()]
    mean_score = sum(class_scores) / len(class_scores)
    return 0.8 * mean_score + 0.2 * min(class_scores)


def validate_reference_data(case: dict, reference: dict) -> dict:
    n, m = int(case["dimension"]), int(case["num_constraints"])
    x_star = np.asarray(reference["x_star"], dtype=np.float64)
    dual = np.asarray(reference["dual"], dtype=np.float64)
    lower_dual = np.asarray(reference["lower_dual"], dtype=np.float64)
    upper_dual = np.asarray(reference["upper_dual"], dtype=np.float64)
    if x_star.shape != (n,) or dual.shape != (m,):
        raise ValueError("reference primal/constraint-dual shape mismatch")
    if lower_dual.shape != (n,) or upper_dual.shape != (n,):
        raise ValueError("reference bound-dual shape mismatch")

    checked = evaluate_point(case, x_star)
    _, objective_gradient = objective_value_gradient(case, x_star)
    projected = np.einsum(
        "mrn,n->mr", case["constraint_factor"], x_star, optimize=True
    )
    stationarity = objective_gradient.copy()
    stationarity += (dual @ case["constraint_diag"]) * x_star
    stationarity += dual @ case["constraint_linear"]
    stationarity += np.einsum(
        "m,mrn,mr->n", dual, case["constraint_factor"], projected, optimize=True
    )
    stationarity -= lower_dual
    stationarity += upper_dual
    constraints = constraint_values(case, x_star)
    lower, upper = float(case["lower_bound"]), float(case["upper_bound"])
    stationarity_inf = float(np.max(np.abs(stationarity), initial=0.0))
    complementarity_inf = float(np.max(np.abs(dual * constraints), initial=0.0))
    bound_complementarity_inf = max(
        float(np.max(np.abs(lower_dual * (x_star - lower)), initial=0.0)),
        float(np.max(np.abs(upper_dual * (upper - x_star)), initial=0.0)),
    )
    curvature_lb = float(np.min(case["objective_diag"], initial=np.inf))
    return {
        "objective_match": abs(checked["objective"] - float(reference["objective_star"])),
        "max_violation": checked["max_violation"],
        "box_violation": checked["box_violation"],
        "stationarity_inf": stationarity_inf,
        "complementarity_inf": complementarity_inf,
        "bound_complementarity_inf": bound_complementarity_inf,
        "curvature_lb": curvature_lb,
        "dual_min": float(np.min(dual, initial=np.inf)),
        "bound_dual_min": min(
            float(np.min(lower_dual, initial=np.inf)),
            float(np.min(upper_dual, initial=np.inf)),
        ),
        "stored_stationarity_delta": abs(
            stationarity_inf - float(reference["stationarity_inf"])
        ),
        "stored_complementarity_delta": abs(
            complementarity_inf - float(reference["complementarity_inf"])
        ),
        "stored_bound_complementarity_delta": abs(
            bound_complementarity_inf
            - float(reference["bound_complementarity_inf"])
        ),
        "stored_curvature_delta": abs(
            curvature_lb - float(reference["min_objective_eigenvalue_lower_bound"])
        ),
    }


def validate_reference(instance_path: str, reference_path: str) -> dict:
    case, reference = load_scoring_context(instance_path, reference_path)
    return validate_reference_data(case, reference)

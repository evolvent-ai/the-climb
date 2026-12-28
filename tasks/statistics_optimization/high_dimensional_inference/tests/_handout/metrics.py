"""Nominal simultaneous-error adequacy tests and interval utility.

The balanced panel has independent, non-identically distributed Bernoulli
miss events. Hoeffding's binomial tail comparison tests group-average risks;
Chernoff inversion supplies separate diagnostic intervals. Non-rejection is
not a certificate that the risk is at most the nominal level.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import binom
SCREEN_CONFIDENCE_ERROR = 0.01
FINAL_CONFIDENCE_ERROR = 0.04
UTILITY_FLOOR = 0.10
LOCAL_SIGNAL_RECOVERY_FLOOR = 0.20
INFORMATION_FALSE_PASS_ERROR = 0.001
WIDTH_CAP_MULTIPLIER = 8.0
WIDTH_CAP_QUANTILE = 0.999
REFERENCE_TIME_SEC = 5100.0


def _bernoulli_kl(observed: float, null: float) -> float:
    """Bernoulli relative entropy, including the observed endpoints."""
    if not 0.0 < null < 1.0 or not 0.0 <= observed <= 1.0:
        raise ValueError("probabilities are outside the Bernoulli domain")
    first = observed * math.log(observed / null) if observed else 0.0
    second = (1.0 - observed) * math.log((1.0 - observed) / (1.0 - null)) if observed < 1.0 else 0.0
    return max(first + second, 0.0)


def _risk_bound(misses: int, count: int, error: float, *, upper: bool) -> float:
    """Invert a Chernoff bound for the mean of independent Bernoulli risks."""
    if count < 1 or not 0 <= misses <= count or not 0.0 < error < 1.0:
        raise ValueError("invalid independent-Bernoulli risk-bound arguments")
    observed = misses / count
    if upper and misses == count:
        return 1.0
    if not upper and misses == 0:
        return 0.0
    low, high = (observed, 1.0) if upper else (0.0, observed)
    threshold = math.log(1.0 / error) / count
    for _ in range(60):
        midpoint = (low + high) / 2.0
        # Rounding can put a midpoint at an endpoint after convergence.
        midpoint = min(max(midpoint, 1e-15), 1.0 - 1e-15)
        outside = _bernoulli_kl(observed, midpoint) > threshold
        if outside == upper:
            high = midpoint
        else:
            low = midpoint
    return float(high if upper else low)


def _primary_summary(
    events: list[int], checks: int, alpha: float,
    interval_error: float = FINAL_CONFIDENCE_ERROR,
) -> dict:
    if not events or checks < 1:
        raise ValueError("primary groups must contain independent cases")
    count = len(events)
    misses = int(sum(events))
    observed = misses / count
    # Hoeffding (1956): for integer j >= n * mean(p_i), the Poisson-binomial
    # CDF is at least Binomial(n, mean(p_i))'s CDF. With j=k-1 >= n*alpha,
    # binomial upper-tail monotonicity gives a valid bound under mean(p_i)
    # <= alpha. Below this crossing region we use the uninformative bound 1.
    # This is a heterogeneous-risk tail bound, not an iid exact likelihood.
    tail_bound = (
        max(float(binom.sf(misses - 1, count, alpha)), 1e-300)
        if misses - 1 >= count * alpha
        else 1.0
    )
    evidence = -math.log(tail_bound)
    final_threshold = math.log(checks / FINAL_CONFIDENCE_ERROR)
    screen_threshold = math.log(checks / SCREEN_CONFIDENCE_ERROR)
    return {
        "cases": count,
        "misses": misses,
        "observed_rate": observed,
        "nominal_rate": alpha,
        "tail_probability_bound": tail_bound,
        "final_evidence_ratio": evidence / final_threshold,
        "final_reject": evidence >= final_threshold,
        "screen_reject": evidence >= screen_threshold,
        "simultaneous_lower_bound": _risk_bound(misses, count, interval_error / (2 * checks), upper=False),
        "simultaneous_upper_bound": _risk_bound(misses, count, interval_error / (2 * checks), upper=True),
    }


def _valid_output(
    output: object, target: np.ndarray
) -> tuple[bool, np.ndarray, np.ndarray]:
    ok = isinstance(output, dict) and output.get("status") == "ok"
    if ok:
        lower = np.asarray(output.get("lower", []), dtype=np.float64)
        upper = np.asarray(output.get("upper", []), dtype=np.float64)
        ok = (
            lower.shape == target.shape
            and upper.shape == target.shape
            and bool(np.all(np.isfinite(lower)))
            and bool(np.all(np.isfinite(upper)))
            and bool(np.all(lower <= upper))
        )
    if not ok:
        lower = np.full_like(target, 50.0)
        upper = np.full_like(target, -50.0)
    return bool(ok), lower, upper


def _tail_width_ratio(values: np.ndarray) -> float:
    """Use a panel-size-stable tail guard instead of one sample maximum."""
    return float(np.quantile(values, WIDTH_CAP_QUANTILE, method="higher"))


def score_suite(
    records: list[dict],
    outputs: list[dict],
    elapsed_s: float,
    *,
    strict: bool = True,
    reference_bounds: dict | None = None,
    look: str = "final",
) -> dict:
    # Historical reference bounds remain an accepted call argument for width
    # calibration provenance. Their values have no role in the error test.
    del reference_bounds
    if look not in ("screen", "final"):
        raise ValueError("coverage look must be screen or final")
    interval_error = SCREEN_CONFIDENCE_ERROR if look == "screen" else FINAL_CONFIDENCE_ERROR
    if len(records) != len(outputs) or not records:
        return {
            "metric": 0.0,
            "validity": 0.0,
            "utility": 0.0,
            "efficiency": 0.0,
            "correctness": 0,
        }

    family_events: dict[str, list[int]] = {}
    coordinate_events: dict[tuple[str, int], list[int]] = {}
    pooled_family_events: list[int] = []
    pooled_coordinate_events: dict[int, list[int]] = {}
    width_ratios: dict[str, list[float]] = {}
    estimation_quality: dict[str, list[float]] = {}
    estimation_error: dict[str, list[float]] = {}
    local_power: dict[str, list[float]] = {}
    local_signal_recovery: dict[str, list[float]] = {}
    local_direction_events: list[int] = []
    signal_band_width: dict[str, list[float]] = {}
    scale_width: dict[str, list[float]] = {}
    stability_centers: dict[str, list[np.ndarray]] = {}
    stability_widths: dict[str, np.ndarray] = {}
    alphas: dict[str, float] = {}
    valid_outputs = 0

    for record, output in zip(records, outputs, strict=True):
        truth = record["truth"]
        target = np.asarray(truth["target_values"], dtype=np.float64)
        reference_width = np.maximum(
            np.asarray(truth["reference_width"], dtype=np.float64), 1e-12
        )
        output_ok, lower, upper = _valid_output(output, target)
        valid_outputs += int(output_ok)
        centers = 0.5 * (lower + upper)

        if bool(truth.get("stability_only", False)):
            dataset_id = str(truth.get("dataset_id", ""))
            if output_ok and dataset_id:
                stability_centers.setdefault(dataset_id, []).append(centers)
                stability_widths[dataset_id] = reference_width
            continue

        stratum = str(truth["stratum"])
        scale = str(truth.get("scale", "unspecified"))
        gate_strata = [f"{stratum}:{scale}"]
        family_id = str(truth.get("family_id", stratum))
        if not stratum.startswith("public:") and family_id != stratum:
            gate_strata.append(f"private-family:{family_id}")
        alpha = float(record["instance"]["alpha"])
        covered = (lower <= target) & (target <= upper)
        pooled_family_events.append(int(not np.all(covered)))
        for index, missed in enumerate(~covered):
            pooled_coordinate_events.setdefault(index, []).append(int(missed))
        for gate_stratum in gate_strata:
            alphas[gate_stratum] = alpha
            family_events.setdefault(gate_stratum, []).append(int(not np.all(covered)))
            for index, missed in enumerate(~covered):
                coordinate_events.setdefault((gate_stratum, index), []).append(
                    int(missed)
                )

        ratios = (
            np.maximum(upper - lower, 1e-12) / reference_width
            if output_ok
            else np.full_like(target, 100.0)
        )
        width_ratios.setdefault(stratum, []).extend(ratios.tolist())
        estimation_quality.setdefault(stratum, []).append(
            float(np.mean(1.0 / (1.0 + np.abs(centers - target) / reference_width)))
            if output_ok
            else 0.0
        )
        estimation_error.setdefault(stratum, []).append(
            float(np.mean(np.abs(centers - target) / reference_width))
            if output_ok
            else 100.0
        )
        local = np.asarray(
            truth.get("local_alternative", [False] * len(target)), dtype=bool
        )
        discoveries = (lower > 0.0) | (upper < 0.0)
        local_power.setdefault(stratum, []).append(
            float(np.mean(discoveries[local])) if output_ok and np.any(local) else 0.0
        )
        recovered = (
            (np.sign(centers[local]) == np.sign(target[local]))
            & (np.abs(centers[local]) >= 0.25 * np.abs(target[local]))
        )
        local_signal_recovery.setdefault(stratum, []).append(
            float(np.mean(recovered)) if output_ok and np.any(local) else 0.0
        )
        # One prespecified local effect per independent dataset avoids
        # counting correlated contrast signs as independent observations.
        local_indices = np.flatnonzero(local)
        if len(local_indices):
            local_index = int(local_indices[0])
            local_direction_events.append(int(
                output_ok and np.sign(centers[local_index]) == np.sign(target[local_index])
            ))
        mean_quality = float(np.mean(np.clip(1.0 / ratios, 0.0, 1.0)))
        signal_band_width.setdefault(str(truth.get("signal_band", "unspecified")), []).append(
            mean_quality
        )
        scale_width.setdefault(scale, []).append(mean_quality)

    if not family_events:
        return {
            "metric": 0.0,
            "validity": 0.0,
            "utility": 0.0,
            "efficiency": 0.0,
            "correctness": 0,
        }

    checks = len(family_events) + 1
    primary = {
        f"familywise:{stratum}": _primary_summary(events, checks, alphas[stratum], interval_error)
        for stratum, events in family_events.items()
    }
    pooled_alpha = max(alphas.values())
    primary["familywise:pooled"] = _primary_summary(pooled_family_events, checks, pooled_alpha, interval_error)
    coordinate_diagnostics = {
        f"coordinate:{stratum}:{index}": {"cases": len(events), "misses": int(sum(events)), "observed_rate": float(np.mean(events))}
        for (stratum, index), events in coordinate_events.items()
    }
    coordinate_diagnostics.update({
        f"coordinate:pooled:{index}": {"cases": len(events), "misses": int(sum(events)), "observed_rate": float(np.mean(events))}
        for index, events in pooled_coordinate_events.items()
    })
    # Public development uses this same decision rule. The strict argument
    # identifies the official execution path; it does not relax the nominal risk.
    worst_gate_ratio = max(value["final_evidence_ratio"] for value in primary.values())
    final_reject = any(value["final_reject"] for value in primary.values())
    screening_reject = any(value["screen_reject"] for value in primary.values())
    validity = min(1.0, 1.0 / max(worst_gate_ratio, 1e-12))

    all_ratios = np.asarray(
        [ratio for values in width_ratios.values() for ratio in values]
    )
    median_width_quality = float(
        np.clip(1.0 / max(float(np.median(all_ratios)), 1e-12), 0.0, 1.0)
    )
    upper_width_quality = float(
        np.clip(1.0 / max(float(np.quantile(all_ratios, 0.90)), 1e-12), 0.0, 1.0)
    )
    stratum_width_quality = [
        float(np.mean(np.clip(1.0 / np.asarray(values), 0.0, 1.0)))
        for values in width_ratios.values()
    ]
    worst_width_quality = min(stratum_width_quality, default=0.0)
    power_quality = float(np.mean([np.mean(values) for values in local_power.values()]))
    recovery_quality = float(
        np.mean([np.mean(values) for values in local_signal_recovery.values()])
    )
    center_quality = float(
        np.mean([np.mean(values) for values in estimation_quality.values()])
    )
    mean_normalized_estimation_error = float(
        np.mean([np.mean(values) for values in estimation_error.values()])
    )
    signal_band_means = [float(np.mean(values)) for values in signal_band_width.values()]
    signal_band_sensitivity = (
        min(signal_band_means) / max(float(np.mean(signal_band_means)), 1e-12)
        if signal_band_means
        else 0.0
    )
    scale_means = [float(np.mean(values)) for values in scale_width.values()]
    scale_sensitivity = (
        min(scale_means) / max(float(np.mean(scale_means)), 1e-12)
        if scale_means
        else 0.0
    )

    stability_values = []
    for dataset_id, values in stability_centers.items():
        if len(values) >= 2:
            spread = (
                np.std(np.stack(values), axis=0, ddof=1) / stability_widths[dataset_id]
            )
            stability_values.append(float(np.mean(1.0 / (1.0 + spread))))
    stability = float(np.mean(stability_values)) if stability_values else 1.0

    utility = (
        0.24 * median_width_quality
        + 0.18 * upper_width_quality
        + 0.14 * worst_width_quality
        + 0.16 * power_quality
        + 0.10 * center_quality
        + 0.06 * min(1.0, signal_band_sensitivity)
        + 0.06 * min(1.0, scale_sensitivity)
        + 0.06 * stability
    )
    tail_width_ratio = _tail_width_ratio(all_ratios)
    maximum_width_ratio = float(np.max(all_ratios))
    width_cap_passed = tail_width_ratio <= WIDTH_CAP_MULTIPLIER
    elapsed = max(float(elapsed_s), 1e-6)
    runtime_efficiency = 0.5 * (
        1.0 + (2.0 / math.pi) * math.atan(math.log(REFERENCE_TIME_SEC / elapsed))
    )
    # Candidate wall time is a hard execution budget and diagnostic only.
    # Statistical quality must not vary with host speed.
    efficiency = 1.0
    family_passes = []
    for stratum, ratios in width_ratios.items():
        keys = [key for key in primary if key.startswith(f"familywise:{stratum}:")]
        gate_ok = bool(keys) and all(
            not primary[key]["final_reject"]
            for key in keys
        )
        quality_ok = float(np.median(ratios)) <= 1.20
        family_passes.append(gate_ok and quality_ok)
    thresholded_pass_rate = float(np.mean(family_passes)) if family_passes else 0.0

    recovery_floor_passed = recovery_quality >= LOCAL_SIGNAL_RECOVERY_FLOOR
    # A predictor independent of the randomized local-effect sign succeeds
    # with probability at most 1/2. Require evidence above this chance level;
    # a fixed asymmetric interval must not pass merely by guessing one sign.
    direction_count = len(local_direction_events)
    direction_successes = int(sum(local_direction_events))
    direction_tail_bound = (
        float(binom.sf(direction_successes - 1, direction_count, 0.5))
        if direction_count and direction_successes / direction_count > 0.5
        else 1.0
    )
    information_passed = direction_tail_bound <= INFORMATION_FALSE_PASS_ERROR
    passed = (
        not final_reject
        and valid_outputs == len(outputs)
        and utility >= UTILITY_FLOOR
        and width_cap_passed
        and recovery_floor_passed
        and information_passed
    )
    metric = utility if passed else 0.0
    failure_mode = "pass"
    if valid_outputs != len(outputs):
        failure_mode = "F1_execution_or_schema"
    elif final_reject:
        failure_mode = "F2_anticonservative"
    elif utility < UTILITY_FLOOR or not width_cap_passed or not recovery_floor_passed or not information_passed:
        failure_mode = "F3_degenerate"
    return {
        "metric": float(np.clip(metric, 0.0, 1.0)),
        "validity": float(np.clip(validity, 0.0, 1.0)),
        "utility": float(np.clip(utility, 0.0, 1.0)),
        "efficiency": float(np.clip(efficiency, 0.0, 1.0)),
        "runtime_efficiency": float(np.clip(runtime_efficiency, 0.0, 1.0)),
        "worst_gate_ratio": float(worst_gate_ratio),
        "worst_certified_bound": max(value["simultaneous_upper_bound"] for value in primary.values()),
        "worst_empirical_error": max(value["observed_rate"] for value in primary.values()),
        "pooled_empirical_error": primary["familywise:pooled"]["observed_rate"],
        "nominal_error_rate": pooled_alpha,
        "primary_checks": checks,
        "diagnostic_interval_simultaneous_confidence": 1.0 - interval_error,
        "diagnostic_interval_look": look,
        "primary_rejections": sum(value["final_reject"] for value in primary.values()),
        "nominal_adequacy_passed": int(not final_reject),
        "nominal_upper_certified": int(all(value["simultaneous_upper_bound"] <= value["nominal_rate"] for value in primary.values())),
        "error_contract": "independent_bernoulli_hoeffding_binomial_nominal_adequacy_v2",
        "passing_interpretation": "nominal_adequacy_not_rejected_not_a_coverage_certificate",
        "primary_error_diagnostics": primary,
        "coordinate_error_diagnostics": coordinate_diagnostics,
        "median_width_quality": median_width_quality,
        "upper_width_quality": upper_width_quality,
        "mean_width_quality": median_width_quality,
        "worst_width_quality": worst_width_quality,
        "tail_width_quality": upper_width_quality,
        "mean_power": power_quality,
        "local_signal_recovery": recovery_quality,
        "recovery_floor_passed": int(recovery_floor_passed),
        "local_directional_success_rate": direction_successes / direction_count if direction_count else 0.0,
        "local_directional_cases": direction_count,
        "local_directional_successes": direction_successes,
        "information_null_tail_bound": direction_tail_bound,
        "information_passed": int(information_passed),
        "mean_estimation_quality": center_quality,
        "mean_normalized_estimation_error": mean_normalized_estimation_error,
        "signal_band_robustness": float(min(1.0, signal_band_sensitivity)),
        "scale_robustness": float(min(1.0, scale_sensitivity)),
        "stability": stability,
        "thresholded_pass_rate": thresholded_pass_rate,
        "tail_width_ratio": tail_width_ratio,
        "max_tail_width_ratio": tail_width_ratio,
        "maximum_width_ratio": maximum_width_ratio,
        "width_cap_passed": int(width_cap_passed),
        "strict_validity": int(strict),
        "screening_reject": int(screening_reject),
        "failure_mode": failure_mode,
        "correctness": int(valid_outputs == len(outputs)),
    }

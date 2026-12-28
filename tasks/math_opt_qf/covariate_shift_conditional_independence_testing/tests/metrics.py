"""Validity-gated power, calibration, and generator-use metric.

With strict=False, feedback checks the six P_VALUE_GRID thresholds over every
ordinary null group and the pooled sample. Each integer count K = #{p <= q}
passes when K <= c, with c = min{c: P(Binomial(n, q) > c) <= 0.01/M}; n is the
actual group sample count and M the total number of checks (currently 60).
The 1% simultaneous bound applies to one call for a fixed method with
independent superuniform null p-values. Groups and thresholds may overlap.
The empirical excess allowance is c/n - q. Feedback validity is the capped
minimum of (c/n - q) / max(K/n - q, 1e-12) over the checks, combined with a
simultaneous one-sided KS/DKW continuous super-uniformity gate over all groups.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import beta as beta_distribution
from scipy.stats import binom as binomial_distribution

UTILITY_FLOOR = 0.14
CHANCE_POWER_LEVEL = 0.10
MIN_MEAN_POWER_ADVANTAGE = 0.05
MIN_WORST_POWER_ADVANTAGE = 0.00
FAMILYWISE_ERROR = 0.01
REFERENCE_TIME_SEC = 240.0
REFERENCE_GENERATOR_CALLS = 2048.0
P_VALUE_GRID = (0.01, 0.025, 0.05, 0.10, 0.20, 0.50)


def _profile_key(group: str, threshold: float) -> str:
    return f"{group}@@{threshold:.3f}"


def _clopper_pearson_upper_count(count: int, sample_size: int, checks: int) -> float:
    if sample_size < 1 or checks < 1 or not 0 <= count <= sample_size:
        return 1.0
    if count >= sample_size:
        return 1.0
    return float(
        beta_distribution.ppf(
            1.0 - FAMILYWISE_ERROR / checks,
            count + 1,
            sample_size - count,
        )
    )


def _clopper_pearson_upper(events: list[float], checks: int) -> float:
    return _clopper_pearson_upper_count(int(sum(events)), len(events), checks)


def closed_form_uniform_allowance(
    sample_size: int, threshold: float, checks: int
) -> float:
    """Exact finite-panel radius for a super-uniform null p-value check."""
    if sample_size < 1 or checks < 1 or not 0.0 < threshold < 1.0:
        raise ValueError("invalid uniform-envelope parameters")
    per_check_error = FAMILYWISE_ERROR / checks
    accepted_count = int(
        binomial_distribution.ppf(1.0 - per_check_error, sample_size, threshold)
    )
    upper = _clopper_pearson_upper_count(accepted_count, sample_size, checks)
    return float(np.clip(upper - threshold, 0.0, 1.0))


def _ks_distance(values: list[float]) -> float:
    if not values:
        return 1.0
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    n = len(ordered)
    upper = np.arange(1, n + 1, dtype=np.float64) / n
    lower = np.arange(0, n, dtype=np.float64) / n
    return float(max(np.max(upper - ordered), np.max(ordered - lower)))



def _worst_decile(values: list[float]) -> float:
    if not values:
        return 0.0
    count = max(1, int(math.ceil(0.10 * len(values))))
    return float(np.mean(np.sort(np.asarray(values, dtype=np.float64))[:count]))


def certified_excess_profile(
    records: list[dict], outputs: list[dict]
) -> dict[str, float]:
    """Return exact simultaneous null excesses for release calibration only."""
    if len(records) != len(outputs) or not records:
        raise ValueError("records and outputs must be nonempty and aligned")
    groups: dict[str, list[float]] = {}
    pooled: list[float] = []
    for record, output in zip(records, outputs, strict=True):
        truth = record["truth"]
        if truth.get("is_stress") or not truth.get("is_null"):
            continue
        if isinstance(output, dict) and output.get("status") == "ok":
            p_value = float(output.get("p_value", float("nan")))
            valid = math.isfinite(p_value) and 0.0 <= p_value <= 1.0
        else:
            p_value = 0.0
            valid = False
        retained = p_value if valid else 0.0
        pooled.append(retained)
        for group in truth.get(
            "strict_validity_groups", truth.get("validity_groups", [])
        ):
            groups.setdefault(str(group), []).append(retained)
    checks = (len(groups) + 1) * (len(P_VALUE_GRID) + 1)
    profile: dict[str, float] = {}
    for group, values in [*groups.items(), ("pooled", pooled)]:
        for threshold in P_VALUE_GRID:
            events = [float(value <= threshold) for value in values]
            profile[_profile_key(group, threshold)] = (
                _clopper_pearson_upper(events, checks) - threshold
            )
    return profile


def score_suite(
    records: list[dict],
    outputs: list[dict],
    elapsed_s: float,
    *,
    strict: bool = True,
    reference_allowances: dict[str, float] | None = None,
) -> dict:
    if len(records) != len(outputs) or not records:
        return {
            "metric": 0.0,
            "validity": 0.0,
            "utility": 0.0,
            "efficiency": 0.0,
            "correctness": 0,
        }

    null_pvalues: dict[str, list[float]] = {}
    pooled_null_pvalues: list[float] = []
    alt_rejections: dict[str, list[float]] = {}
    stress_nulls: dict[str, list[float]] = {}
    stress_alts: dict[str, list[float]] = {}
    submitted_pvalues: list[float] = []
    valid_outputs = 0
    generator_calls = 0
    for record, output in zip(records, outputs, strict=True):
        if isinstance(output, dict) and output.get("status") == "ok":
            p_value = float(output.get("p_value", float("nan")))
            calls = int(output.get("generator_calls", 0))
            output_ok = (
                math.isfinite(p_value)
                and 0.0 <= p_value <= 1.0
                and 0 <= calls <= int(record["instance"]["generator_budget"])
            )
        else:
            p_value = 0.0
            calls = 0
            output_ok = False
        submitted_pvalues.append(p_value if output_ok else 0.0)
        valid_outputs += int(output_ok)
        generator_calls += calls if output_ok else 0
        truth = record["truth"]
        stratum = str(truth["stratum"])
        is_null = bool(truth["is_null"])
        is_stress = bool(truth.get("is_stress", False))
        if is_null:
            retained = p_value if output_ok else 0.0
            if is_stress:
                stress_nulls.setdefault(stratum, []).append(retained)
            else:
                pooled_null_pvalues.append(retained)
                group_key = "strict_validity_groups" if strict else "validity_groups"
                groups = truth.get(group_key, truth.get("validity_groups", [stratum]))
                for group in groups:
                    null_pvalues.setdefault(str(group), []).append(retained)
        else:
            alpha = float(record["instance"]["alpha"])
            destination = stress_alts if is_stress else alt_rejections
            destination.setdefault(stratum, []).append(
                float(p_value <= alpha) if output_ok else 0.0
            )

    checks = (len(null_pvalues) + 1) * (len(P_VALUE_GRID) + 1)
    pooled = pooled_null_pvalues
    certified_excesses: list[float] = []
    empirical_excesses: list[float] = []
    validity_margins: list[float] = []
    validity_ratios: list[float] = []
    applied_allowances: list[float] = []
    alpha_bounds: list[float] = []
    grouped_values = [*null_pvalues.items(), ("pooled", pooled)]
    feedback_validity_passed = True
    continuous_validity_passed = True
    ks_plus_values: list[float] = []
    calibration_distances: list[float] = []
    for group, values in grouped_values:
        if values:
            ordered = np.sort(np.asarray(values, dtype=np.float64))
            n_val = len(ordered)
            upper = np.arange(1, n_val + 1, dtype=np.float64) / n_val
            ks_plus = float(max(0.0, float(np.max(upper - ordered))))
            dkw_limit = math.sqrt(
                math.log(checks / FAMILYWISE_ERROR) / (2.0 * n_val)
            )
            ks_plus_values.append(ks_plus)
            continuous_validity_passed &= ks_plus <= dkw_limit
            validity_ratios.append(dkw_limit / max(ks_plus, 1e-12))
            if group != "pooled":
                lower = np.arange(0, n_val, dtype=np.float64) / n_val
                calibration_distances.append(
                    float(max(np.max(upper - ordered), np.max(ordered - lower)))
                )
        elif group != "pooled":
            calibration_distances.append(1.0)
        for threshold in P_VALUE_GRID:
            events = [float(value <= threshold) for value in values]
            empirical_excesses.append(float(np.mean(events)) - threshold)
            bound = _clopper_pearson_upper(events, checks)
            certified_excess = bound - threshold
            certified_excesses.append(certified_excess)
            if strict:
                key = _profile_key(group, threshold)
                if reference_allowances is None or key not in reference_allowances:
                    raise ValueError(f"missing strict validity allowance: {key}")
                allowance = float(reference_allowances[key])
            else:
                count = int(sum(events))
                critical_count = int(
                    binomial_distribution.ppf(
                        1.0 - FAMILYWISE_ERROR / checks, len(values), threshold
                    )
                )
                allowance = critical_count / len(values) - threshold
                feedback_validity_passed &= count <= critical_count
            if not 0.0 <= allowance <= 1.0:
                raise ValueError("validity allowance is outside [0, 1]")
            compared_excess = certified_excess if strict else empirical_excesses[-1]
            validity_margins.append(
                compared_excess - allowance
                if strict
                else (count - critical_count) / len(values)
            )
            validity_ratios.append(allowance / max(compared_excess, 1e-12))
            applied_allowances.append(allowance)
            if threshold == 0.10:
                alpha_bounds.append(bound)

    worst_certified_excess = max(certified_excesses, default=1.0)
    worst_empirical_excess = max(empirical_excesses, default=1.0)
    validity = min(1.0, min(validity_ratios, default=0.0))

    powers = [float(np.mean(values)) for values in alt_rejections.values()]
    mean_power = float(np.mean(powers)) if powers else 0.0
    worst_decile_power = _worst_decile(powers)
    calibration = math.exp(-3.0 * float(np.mean(calibration_distances)))
    utility = 0.55 * mean_power + 0.30 * worst_decile_power + 0.15 * calibration

    stress_excesses = []
    for values in stress_nulls.values():
        for threshold in P_VALUE_GRID:
            stress_excesses.append(
                float(np.mean([value <= threshold for value in values])) - threshold
            )
    stress_power_values = [float(np.mean(values)) for values in stress_alts.values()]

    support_size = len(np.unique(np.round(submitted_pvalues, decimals=12)))
    nondegenerate = support_size > 8
    elapsed = max(float(elapsed_s), 1e-6)
    runtime_efficiency = 0.5 * (
        1.0 + (2.0 / math.pi) * math.atan(math.log(REFERENCE_TIME_SEC / elapsed))
    )
    mean_generator_calls = generator_calls / max(len(records), 1)
    generator_efficiency = 1.0 / (
        1.0 + mean_generator_calls / REFERENCE_GENERATOR_CALLS
    )
    # Wall time and supplied generator calls are enforced budgets and
    # diagnostics, not quality penalties.
    efficiency = generator_efficiency
    passed = (
        (max(validity_margins, default=1.0) <= 0.0 if strict else feedback_validity_passed)
        and continuous_validity_passed
        and utility >= UTILITY_FLOOR
        and mean_power >= CHANCE_POWER_LEVEL + MIN_MEAN_POWER_ADVANTAGE
        and worst_decile_power >= CHANCE_POWER_LEVEL + MIN_WORST_POWER_ADVANTAGE
        and nondegenerate
    )
    metric = utility if passed and valid_outputs == len(records) else 0.0
    return {
        "metric": float(np.clip(metric, 0.0, 1.0)),
        "validity": float(np.clip(validity, 0.0, 1.0)),
        "utility": float(np.clip(utility, 0.0, 1.0)),
        "efficiency": float(np.clip(efficiency, 0.0, 1.0)),
        "runtime_efficiency": float(np.clip(runtime_efficiency, 0.0, 1.0)),
        "generator_efficiency": float(np.clip(generator_efficiency, 0.0, 1.0)),
        "mean_generator_calls": float(mean_generator_calls),
        "worst_validity_bound": max(alpha_bounds, default=1.0),
        "superuniform_excess": float(worst_empirical_excess),
        "certified_superuniform_excess": float(worst_certified_excess),
        "worst_null_ks_plus": float(max(ks_plus_values, default=0.0)),
        "calibration_slack": float(max(applied_allowances, default=0.0)),
        "worst_validity_margin": float(max(validity_margins, default=1.0)),
        "strict_validity": int(strict),
        "validity_group_count": len(null_pvalues) + 1,
        "calibration": float(np.clip(calibration, 0.0, 1.0)),
        "mean_power": mean_power,
        "worst_decile_power": worst_decile_power,
        "mean_power_advantage": mean_power - CHANCE_POWER_LEVEL,
        "worst_power_advantage": worst_decile_power - CHANCE_POWER_LEVEL,
        "stress_superuniform_excess": max(stress_excesses, default=0.0),
        "stress_mean_power": (
            float(np.mean(stress_power_values)) if stress_power_values else 0.0
        ),
        "pvalue_support_size": support_size,
        "pvalue_nondegenerate": int(nondegenerate),
        "correctness": int(valid_outputs == len(outputs)),
    }

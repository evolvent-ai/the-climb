"""Power subject to a prespecified simultaneous null-rejection screen.

Passing means that excessive small p-values were not detected on this panel.
This is not an equivalence test or a universal validity certificate. The
binomial stochastic-domination argument requires each null rejection
probability at threshold q to be <= q; groups need not be independent.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import binom

FAMILYWISE_ERROR = 0.01
P_VALUE_GRID = (0.01, 0.025, 0.05, 0.10, 0.20, 0.50)
MIN_MEAN_POWER = 0.15


def closed_form_uniform_allowance(
    sample_size: int, threshold: float, checks: int
) -> float:
    """Largest accepted empirical excess under a Bonferroni binomial screen."""
    if sample_size < 1 or checks < 1 or not 0 < threshold < 1:
        raise ValueError("invalid null-screen parameters")
    critical = int(binom.ppf(1 - FAMILYWISE_ERROR / checks, sample_size, threshold))
    return critical / sample_size - threshold


def _ks_distance(values: np.ndarray) -> float:
    ordered = np.sort(values)
    n = len(ordered)
    return float(
        max(
            np.max(np.arange(1, n + 1) / n - ordered),
            np.max(ordered - np.arange(n) / n),
        )
    )


def score_suite(
    records: list[dict],
    outputs: list[dict],
    elapsed_s: float,
    *,
    reference_allowances: dict[str, float] | None = None,
) -> dict:
    if not records or len(records) != len(outputs):
        return {"metric": 0.0, "validity": 0.0, "utility": 0.0, "correctness": 0}
    nulls: dict[str, list[float]] = {"pooled": []}
    alternatives: dict[str, list[float]] = {}
    stress_nulls: dict[str, list[float]] = {}
    stress_alternatives: dict[str, list[float]] = {}
    valid_outputs, generator_calls = 0, 0
    support = set()
    for record, output in zip(records, outputs, strict=True):
        instance, truth = record["instance"], record["truth"]
        try:
            p = float(output["p_value"])
            calls = int(output["generator_calls"])
            ok = (
                output["status"] == "ok"
                and math.isfinite(p)
                and 0 <= p <= 1
                and 0 <= calls <= instance["generator_budget"]
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            p, calls, ok = 0.0, 0, False
        valid_outputs += int(ok)
        generator_calls += calls if ok else 0
        if ok:
            support.add(round(p, 12))
        family = truth["stratum"]
        if truth["is_null"]:
            if truth.get("is_stress"):
                stress_nulls.setdefault(family, []).append(p if ok else 0.0)
            else:
                nulls["pooled"].append(p if ok else 0.0)
                for group in truth["validity_groups"]:
                    nulls.setdefault(group, []).append(p if ok else 0.0)
        else:
            destination = (
                stress_alternatives if truth.get("is_stress") else alternatives
            )
            destination.setdefault(family, []).append(
                float(ok and p <= instance["alpha"])
            )

    checks = len(nulls) * (len(P_VALUE_GRID) + 1)
    margins, excesses, allowances = [], [], []
    ks_plus_values = []
    continuous_validity = True
    family_diagnostics = {}
    for group, values in nulls.items():
        if not values:
            return {"metric": 0.0, "validity": 0.0, "utility": 0.0, "correctness": 0}
        pvalues = np.asarray(values, dtype=np.float64)
        ordered = np.sort(pvalues)
        n_val = len(ordered)
        upper = np.arange(1, n_val + 1, dtype=np.float64) / n_val
        ks_plus = float(max(0.0, float(np.max(upper - ordered))))
        dkw_limit = math.sqrt(math.log(checks / FAMILYWISE_ERROR) / (2.0 * n_val))
        ks_plus_values.append(ks_plus)
        continuous_validity &= ks_plus <= dkw_limit
        for q in P_VALUE_GRID:
            excess = float(np.mean(pvalues <= q)) - q
            key = f"{group}@@{q:.3f}"
            allowance = (
                closed_form_uniform_allowance(len(values), q, checks)
                if reference_allowances is None
                else float(reference_allowances[key])
            )
            if not math.isfinite(allowance) or not 0 <= allowance <= 1:
                raise ValueError("invalid null-screen allowance")
            excesses.append(excess)
            margins.append(excess - allowance)
            allowances.append(allowance)
        if group.startswith("family:"):
            lower = np.arange(0, n_val, dtype=np.float64) / n_val
            family_diagnostics[group[7:]] = {
                "null_reps": len(values),
                "null_rejection_rate": float(np.mean(pvalues <= 0.1)),
                "ks_distance": float(max(np.max(upper - ordered), np.max(ordered - lower))),
            }

    powers = sorted(float(np.mean(values)) for values in alternatives.values())
    mean_power = float(np.mean(powers)) if powers else 0.0
    worst_power = (
        float(np.mean(powers[: max(1, math.ceil(len(powers) / 10))])) if powers else 0.0
    )
    utility = 0.65 * mean_power + 0.35 * worst_power
    # This tolerance only covers floating-point subtraction at k/n.
    validity = max(margins) <= 1e-15 and continuous_validity
    correctness = valid_outputs == len(records)
    for family, values in alternatives.items():
        family_diagnostics.setdefault(family, {}).update(
            alt_reps=len(values),
            power=float(np.mean(values)),
            power_se=math.sqrt(float(np.var(values)) / len(values)),
        )
    stress_excess = max(
        (
            float(np.mean(np.asarray(values) <= q)) - q
            for values in stress_nulls.values()
            for q in P_VALUE_GRID
        ),
        default=0.0,
    )
    stress_power = [float(np.mean(values)) for values in stress_alternatives.values()]
    return {
        "metric": utility
        if correctness and validity and mean_power >= MIN_MEAN_POWER
        else 0.0,
        "validity": float(validity),
        "utility": utility,
        "correctness": int(correctness),
        "mean_power": mean_power,
        "worst_decile_power": worst_power,
        "worst_validity_margin": max(margins),
        "superuniform_excess": max(excesses),
        "calibration_slack": max(allowances),
        "strict_validity": 1,
        "validity_group_count": len(nulls),
        "simultaneous_checks": checks,
        "mean_generator_calls": generator_calls / len(records),
        "stress_superuniform_excess": stress_excess,
        "stress_mean_power": float(np.mean(stress_power)) if stress_power else 0.0,
        "pvalue_support_size": len(support),
        "elapsed_s": float(elapsed_s),
        "families": family_diagnostics,
    }

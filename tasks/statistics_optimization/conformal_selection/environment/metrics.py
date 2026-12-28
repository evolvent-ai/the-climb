"""Finite-simulation FDR adequacy and confidence bounds for iid bounded FDP.

For fixed nonnegative lambda <= 1/q and E[X] <= q, the product of
1 + lambda*(X-q) over independent observations is a nonnegative e-value.
A fixed mixture is also an e-value. Markov and a union bound give the stated
familywise false-rejection guarantee. Non-rejection is not a risk certificate.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import logsumexp

FRACTIONS = np.asarray([1/128, 1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 3/4, 0.9, 0.99])


def log_evalue(values, null_mean: float, *, upper_alternative: bool) -> float:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("FDP observations must be a nonempty bounded vector")
    if not 0 < null_mean < 1:
        raise ValueError("test mean must be strictly between zero and one")
    difference = values - null_mean if upper_alternative else null_mean - values
    scale = null_mean if upper_alternative else 1 - null_mean
    log_products = np.log1p(FRACTIONS[:, None] * difference[None, :] / scale).sum(axis=1)
    return float(logsumexp(log_products) - math.log(len(FRACTIONS)))


def upper_bound(values, *, checks: int = 1, alpha: float = 0.01) -> float:
    if float(np.mean(values)) == 1.0:
        return 1.0
    low, high = float(np.mean(values)), 1 - 1e-12
    cutoff = math.log(checks / alpha)
    for _ in range(45):
        middle = (low + high) / 2
        if log_evalue(values, middle, upper_alternative=False) >= cutoff:
            high = middle
        else:
            low = middle
    return high


def summarize(rows: list[dict], *, checks: int | None = None, alpha: float = 0.01) -> dict:
    groups = {}
    for row in rows:
        groups.setdefault((row["stratum"], row["q"]), []).append(row)
    required_checks = len(groups) + len({q for _stratum, q in groups})
    if checks is None:
        checks = required_checks
    if checks < required_checks:
        raise ValueError("risk-test count must cover every cell and pooled check")
    results = {}
    for (stratum, q), items in groups.items():
        fdps = [item["fdp"] for item in items]
        log_e = log_evalue(fdps, q, upper_alternative=True)
        results[f"{stratum}|q={q:.2f}"] = {
            "n": len(fdps), "fdr": float(np.mean(fdps)),
            "fdr_upper": upper_bound(fdps, checks=checks, alpha=alpha),
            "log_evalue": log_e, "rejected": log_e >= math.log(checks / alpha),
            "power": float(np.mean([item["power"] for item in items])),
        }
    # Families have equal scientific weight even when their number of settings
    # differs. Within each family the settings and q levels have equal weight.
    family_settings = {}
    for stratum, _q in groups:
        family_settings.setdefault(stratum.split(":")[0], set()).add(stratum)
    setting_weights = {stratum: 1 / (len(family_settings) * len(settings))
                       for settings in family_settings.values() for stratum in settings}
    # Replicate-index blocks contain one independent dataset from every
    # stratum; their weighted average is iid across blocks, with macro FDR as mean.
    # Pooling heterogeneous individual FDPs as if iid would be incorrect.
    for q in sorted({row["q"] for row in rows}):
        blocks = {}
        for row in rows:
            if row["q"] == q:
                blocks.setdefault(row["replicate"], []).append(
                    row["fdp"] * setting_weights[row["stratum"]])
        sizes = [len(items) for items in blocks.values()]
        expected = len({row["stratum"] for row in rows})
        if any(size != expected for size in sizes):
            raise ValueError("incomplete balanced pooled blocks")
        fdps = [float(np.clip(np.sum(items), 0.0, 1.0)) for items in blocks.values()]
        log_e = log_evalue(fdps, q, upper_alternative=True)
        results[f"pooled|q={q:.2f}"] = {
            "n": len(fdps), "fdr": float(np.mean(fdps)),
            "fdr_upper": upper_bound(fdps, checks=checks, alpha=alpha),
            "log_evalue": log_e, "rejected": log_e >= math.log(checks / alpha),
        }
    powers = [value["power"] for value in results.values() if "power" in value]
    accepted = not any(item["rejected"] for item in results.values())
    q_count = len({q for _stratum, q in groups})
    power = float(sum(setting_weights[stratum] * results[f"{stratum}|q={q:.2f}"]["power"]
                      for stratum, q in groups) / q_count)
    worst = min(powers)
    return {"adequate": accepted, "power": power, "worst_power": worst,
            "metric": (0.8 * power + 0.2 * worst) if accepted else 0.0, "groups": results}


def score_suite(records: list[dict], outputs: list[dict], elapsed_s: float = 0.0) -> dict:
    """Recompute every selection outcome from protected target labels.

    Normalization in the candidate worker is only an early shape check; it is
    repeated here so malformed primitive outputs cannot forge trusted metrics.
    """
    if not records or len(records) != len(outputs):
        raise ValueError("the full input and output sequence is required")
    rows, repeats = [], {}
    seen = set()
    for record, output in zip(records, outputs, strict=True):
        truth = record["truth"]
        labels = np.asarray(truth["target_y"])
        positive = labels >= record["instance"]["outcome_threshold"]
        if not isinstance(output, dict) or output.get("status") != "ok":
            raise ValueError("candidate failed on a dataset")
        decisions = output.get("selected")
        if not isinstance(decisions, dict) or set(decisions) != {"0.05", "0.10"}:
            raise ValueError("missing operating point")
        identity = (truth["stratum"], truth["replicate"])
        repeat = int(truth["repeat"])
        if (*identity, repeat) in seen:
            raise ValueError("duplicate dataset execution")
        seen.add((*identity, repeat))
        for q_label, selected in decisions.items():
            if not isinstance(selected, list) or len(selected) > len(labels) or len(set(selected)) != len(selected):
                raise ValueError("invalid selected indices")
            if any(isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(labels) for index in selected):
                raise ValueError("selected index out of range")
            indices = np.asarray(selected, dtype=int)
            true = int(positive[indices].sum())
            key = (*identity, q_label)
            repeats.setdefault(key, {})[repeat] = set(selected)
            if repeat == 0:
                rows.append({"stratum": truth["stratum"], "replicate": truth["replicate"],
                             "q": float(q_label), "fdp": (len(selected) - true) / max(len(selected), 1),
                             "power": true / max(int(positive.sum()), 1)})
    n_cells = len({row["stratum"] for row in rows})
    score = summarize(rows, checks=2 * n_cells + 2)
    stability = []
    for pair in repeats.values():
        if set(pair) == {0, 1}:
            union = pair[0] | pair[1]
            stability.append(len(pair[0] & pair[1]) / len(union) if union else 1.0)
    return {**score, "validity": float(score["adequate"]), "correctness": 1,
            "failure_mode": "none" if score["adequate"] else "FDR_adequacy_rejected",
            "stability": float(np.mean(stability)) if stability else None,
            "nominal_upper_certified": int(all(value["fdr_upper"] <= float(key.rsplit("=", 1)[1]) for key, value in score["groups"].items())),
            "wall_sec": elapsed_s, "primary_datasets": len(rows) // 2,
            "executions": len(records), "rows": rows}

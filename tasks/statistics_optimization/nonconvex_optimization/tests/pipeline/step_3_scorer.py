"""Class-balanced target-hitting AUC for transformed Rosenbrock."""
from __future__ import annotations

from collections import defaultdict

from landscape_core import REGRET_TARGETS, query_budget, target_hitting_auc


def score_run(instance: dict, run: dict) -> float:
    budget = query_budget(instance)
    calls = run.get("calls", 0)
    claimed_budget = run.get("query_budget", -1)
    if (
        run.get("status") != "ok"
        or isinstance(calls, bool)
        or not isinstance(calls, int)
        or calls <= 0
        or calls > budget
        or isinstance(claimed_budget, bool)
        or not isinstance(claimed_budget, int)
        or claimed_budget != budget
    ):
        return 0.0
    target_hits = run.get("target_hits")
    if (
        not isinstance(target_hits, (list, tuple))
        or len(target_hits) != len(REGRET_TARGETS)
    ):
        return 0.0
    if any(
        hit is not None
        and (isinstance(hit, bool) or not isinstance(hit, int) or hit > calls)
        for hit in target_hits
    ):
        return 0.0
    try:
        return target_hitting_auc(target_hits, budget)
    except (TypeError, ValueError):
        return 0.0


def suite_score(instances: list[dict], scores: list[float]) -> float:
    if len(instances) != len(scores) or not scores:
        return 0.0
    grouped: dict[str, list[float]] = defaultdict(list)
    for instance, value in zip(instances, scores, strict=True):
        grouped[str(instance.get("stratum", "unknown"))].append(
            max(0.0, min(1.0, float(value)))
        )
    class_means = [sum(values) / len(values) for values in grouped.values()]
    return sum(class_means) / len(class_means)

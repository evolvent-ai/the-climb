"""Score traces: per-replay speedup over the co-run baseline and group means."""
from __future__ import annotations

import statistics

from flashinfer_bench import EvaluationStatus, Trace

import fixed_set

BASELINE = "task-dsa-baseline-trtllm-nosync"
GROUPS = ("single_pair", "small_batch", "high_batch")
ZERO_SCORES = {"correctness": 0, **{f"{group}_speedup": 0.0 for group in GROUPS}, "overall_speedup": 0.0}


def latencies(traces: list[Trace]) -> dict[str, dict[str, float | None]]:
    """{solution: {replay uuid: latency_ms, or None when the row did not pass}}."""
    rows: dict[str, dict[str, float | None]] = {}
    for trace in traces:
        passed = trace.evaluation.status == EvaluationStatus.PASSED
        latency = trace.evaluation.performance.latency_ms if passed and trace.evaluation.performance else None
        rows.setdefault(trace.solution, {})[trace.workload.uuid] = latency
    return rows


def speedups(rows: dict, name: str, workloads: list[Trace]) -> dict[str, float] | None:
    """Per-replay baseline/solution latency ratio; None unless both passed every replay."""
    base, mine = rows.get(BASELINE, {}), rows.get(name, {})
    ratios = {}
    for trace in workloads:
        uuid = trace.workload.uuid
        if not base.get(uuid) or not mine.get(uuid):
            return None
        ratios[uuid] = base[uuid] / mine[uuid]
    return ratios


def metric(rows: dict, name: str, workloads: list[Trace]) -> float | None:
    ratios = speedups(rows, name, workloads)
    return statistics.fmean(ratios.values()) if ratios else None


def grouped(rows: dict, name: str, workloads: list[Trace]) -> dict:
    ratios = speedups(rows, name, workloads)
    if ratios is None:
        return dict(ZERO_SCORES)
    by_group: dict[str, list[float]] = {group: [] for group in GROUPS}
    for trace in workloads:
        by_group[fixed_set.group_name(int(trace.workload.axes["num_tokens"]))].append(ratios[trace.workload.uuid])
    scores = {"correctness": 1, "overall_speedup": statistics.fmean(ratios.values())}
    scores.update({f"{group}_speedup": statistics.fmean(values) for group, values in by_group.items()})
    return scores


def baseline_leg_ratio(rows: dict, other_rows: dict, workloads: list[Trace]) -> float:
    """Median of (this leg's baseline latency / the other leg's) over the replays; 0 if a row is missing."""
    mine, theirs = rows.get(BASELINE, {}), other_rows.get(BASELINE, {})
    ratios = [mine[t.workload.uuid] / theirs[t.workload.uuid] for t in workloads
              if mine.get(t.workload.uuid) and theirs.get(t.workload.uuid)]
    return statistics.median(ratios) if len(ratios) == len(workloads) else 0.0

"""Score traces: the correctness bar, per-replay speedup, and group means."""
from __future__ import annotations

import statistics

from flashinfer_bench import EvaluationStatus, Trace

import fixed_set

from .step_2_runner import BASELINE, PROTOCOL

REQUIRED_MATCHED_RATIO = PROTOCOL["required_matched_ratio"]
GROUPS = ("short", "medium", "long")
ZERO_SCORES = {"correctness": 0, **{f"{group}_speedup": 0.0 for group in GROUPS}, "overall_speedup": 0.0}

def matched_ratio(trace: Trace) -> float | None:
    """The matched ratio the benchmark recorded for the row (lowbit evaluator), None when it recorded none."""
    correctness = trace.evaluation.correctness
    value = (correctness.extra or {}).get("matched_ratio") if correctness else None
    return None if value is None else float(value)


def passed(trace: Trace) -> bool:
    """The task's bar: status PASSED and the recorded matched ratio at or above PROTOCOL's. The denominator only needs to have run."""
    if trace.evaluation.status != EvaluationStatus.PASSED:
        return False
    if trace.solution == BASELINE:
        return True
    ratio = matched_ratio(trace)
    return ratio is not None and ratio >= REQUIRED_MATCHED_RATIO


def all_passed(traces: list[Trace], name: str) -> bool:
    rows = [trace for trace in traces if trace.solution == name]
    return bool(rows) and all(passed(trace) for trace in rows)


def matched_ratios(traces: list[Trace], name: str) -> dict[str, float]:
    """{replay uuid: recorded matched ratio}, 0.0 where the row recorded none."""
    return {trace.workload.uuid: matched_ratio(trace) or 0.0 for trace in traces if trace.solution == name}


def min_matched_ratio(traces: list[Trace], name: str) -> float:
    ratios = matched_ratios(traces, name)
    return min(ratios.values()) if ratios else 0.0


def latencies(traces: list[Trace]) -> dict[str, dict[str, float | None]]:
    """{solution: {replay uuid: latency_ms, or None when the row did not pass}}."""
    rows: dict[str, dict[str, float | None]] = {}
    for trace in traces:
        latency = trace.evaluation.performance.latency_ms if passed(trace) and trace.evaluation.performance else None
        rows.setdefault(trace.solution, {})[trace.workload.uuid] = latency
    return rows


def speedups(rows: dict, name: str, workloads: list[Trace]) -> dict[str, float] | None:
    """Per-replay denominator/solution latency ratio; None unless both have a latency on every replay."""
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
        by_group[fixed_set.group_name(int(trace.workload.axes["seq_len"]))].append(ratios[trace.workload.uuid])
    scores = {"correctness": 1, "overall_speedup": statistics.fmean(ratios.values())}
    scores.update({f"{group}_speedup": statistics.fmean(values) for group, values in by_group.items()})
    return scores


def baseline_leg_ratio(rows: dict, other_rows: dict, workloads: list[Trace]) -> float:
    """Median of (this leg's denominator latency / the other leg's) over the replays; 0 if a row is missing."""
    mine, theirs = rows.get(BASELINE, {}), other_rows.get(BASELINE, {})
    ratios = [mine[t.workload.uuid] / theirs[t.workload.uuid] for t in workloads
              if mine.get(t.workload.uuid) and theirs.get(t.workload.uuid)]
    return statistics.median(ratios) if len(ratios) == len(workloads) else 0.0

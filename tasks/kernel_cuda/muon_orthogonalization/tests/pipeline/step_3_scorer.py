"""Score traces: total-time ratio sum(t_base) / sum(t_cand) overall and per shape group."""
from __future__ import annotations

import statistics

from flashinfer_bench import EvaluationStatus, Trace

import fixed_set

BASELINE = "muon_quintic5_baseline"
GROUPS = ("square", "tall", "wide")
ZERO_SCORES = {"correctness": 0, **{f"{group}_speedup": 0.0 for group in GROUPS}, "overall_speedup": 0.0}


def latencies(traces: list[Trace]) -> dict[str, dict[str, float | None]]:
    """{solution: {case uuid: latency_ms, or None when the row did not pass}}."""
    rows: dict[str, dict[str, float | None]] = {}
    for trace in traces:
        passed = trace.evaluation.status == EvaluationStatus.PASSED
        latency = trace.evaluation.performance.latency_ms if passed and trace.evaluation.performance else None
        rows.setdefault(trace.solution, {})[trace.workload.uuid] = latency
    return rows


def _paired_latencies(rows: dict, name: str, workloads: list[Trace]) -> dict[str, tuple[float, float]] | None:
    """Per-case (baseline_ms, candidate_ms) pairs; None unless both passed every case."""
    base, mine = rows.get(BASELINE, {}), rows.get(name, {})
    pairs: dict[str, tuple[float, float]] = {}
    for trace in workloads:
        uuid = trace.workload.uuid
        if not base.get(uuid) or not mine.get(uuid):
            return None
        pairs[uuid] = (base[uuid], mine[uuid])
    return pairs


def speedups(rows: dict, name: str, workloads: list[Trace]) -> dict[str, float] | None:
    """Per-case baseline/solution latency ratio; None unless both passed every case."""
    pairs = _paired_latencies(rows, name, workloads)
    if pairs is None:
        return None
    return {uuid: base_ms / cand_ms for uuid, (base_ms, cand_ms) in pairs.items()}


def metric(rows: dict, name: str, workloads: list[Trace]) -> float | None:
    """Total-time ratio sum(t_base) / sum(t_cand) across all workloads."""
    pairs = _paired_latencies(rows, name, workloads)
    if not pairs:
        return None
    base_total = sum(base_ms for base_ms, _ in pairs.values())
    cand_total = sum(cand_ms for _, cand_ms in pairs.values())
    return base_total / cand_total


def grouped(rows: dict, name: str, workloads: list[Trace]) -> dict:
    """Total-time ratio overall and within each shape group (square, tall, wide)."""
    pairs = _paired_latencies(rows, name, workloads)
    if pairs is None:
        return dict(ZERO_SCORES)
    by_group: dict[str, list[tuple[float, float]]] = {group: [] for group in GROUPS}
    for trace in workloads:
        axes = trace.workload.axes
        by_group[fixed_set.group_name(int(axes["m"]), int(axes["n"]))].append(pairs[trace.workload.uuid])
    base_total = sum(base_ms for base_ms, _ in pairs.values())
    cand_total = sum(cand_ms for _, cand_ms in pairs.values())
    scores = {"correctness": 1, "overall_speedup": base_total / cand_total}
    for group, values in by_group.items():
        scores[f"{group}_speedup"] = sum(base_ms for base_ms, _ in values) / sum(cand_ms for _, cand_ms in values)
    return scores


def baseline_leg_ratio(rows: dict, other_rows: dict, workloads: list[Trace]) -> float:
    """Median of (this leg's baseline latency / the other leg's) over the cases; 0 if a row is missing."""
    mine, theirs = rows.get(BASELINE, {}), other_rows.get(BASELINE, {})
    ratios = [mine[t.workload.uuid] / theirs[t.workload.uuid] for t in workloads
              if mine.get(t.workload.uuid) and theirs.get(t.workload.uuid)]
    return statistics.median(ratios) if len(ratios) == len(workloads) else 0.0

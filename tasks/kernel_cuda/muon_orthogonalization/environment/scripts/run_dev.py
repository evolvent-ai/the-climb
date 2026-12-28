#!/usr/bin/env python3
"""Check and time the packed solution over the visible cases, as scoring does.

Two passes, the same two the grader runs. scripts/muon_quality.py judges
every case: both quality gates on a matrix synthesized from the case's axes,
then the two-call memo check on the rewritten tensor. The flashinfer-bench
benchmark then times the solution against the scoring baseline at the scored
protocol, on the same synthesized matrices: each selected case's is written
once to a temporary directory and loaded as the workload's input, as the
grader does.
`total_speedup_vs_baseline` (`sum(t_base) / sum(t_cand)`) is the number you are
scored on. A full run costs the whole benchmark; `--limit N` or
`--workload-index I` cover a subset while you iterate, and
scripts/profile_dev.py shows where the time goes.

Formal loop-test feedback returns a `scores` object with exactly these fields:
correctness, square_speedup, tall_speedup, wide_speedup, overall_speedup. `correctness` is 0 or 1; speedups are nonnegative
numbers rounded to 4 decimal places. Candidate failures return zeros.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch
from flashinfer_bench import Benchmark, BenchmarkConfig, TraceSet
from flashinfer_bench.compile import BuilderRegistry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import muon_quality
from pack_solution import pack_solution

DEFINITION = "muon_ns_orthogonalize_bf16"
BASELINE = "muon_quintic5_baseline"
DEVICE = "cuda:0"

# The scored protocol. atol turns the benchmark's own comparison against the
# definition's Newton-Schulz reference into a shape, dtype and finiteness
# check (a gate-passing output and the reference both have elements of
# magnitude below 1.4); the quality gates are muon_quality.py's.
PROTOCOL = {
    "timeout_seconds": 900,
    "profile_baseline": False,
    "warmup_runs": 10,
    "iterations": 50,
    "num_trials": 3,
    "atol": 4.0,
    "rtol": 1e-2,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--limit", type=int, metavar="N", help="run only the first N workloads")
    subset.add_argument(
        "--workload-index", type=int, metavar="I",
        help="run only workload I, the `index` each row reports (0-based, devset order)",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    return args


def select_workloads(all_workloads: list, args: argparse.Namespace) -> list:
    if args.workload_index is not None:
        if not 0 <= args.workload_index < len(all_workloads):
            sys.exit(f"run_dev: --workload-index {args.workload_index} is out of range; "
                     f"this devset has workloads 0..{len(all_workloads) - 1}")
        return [all_workloads[args.workload_index]]
    if args.limit is not None:
        return all_workloads[: args.limit]
    return all_workloads


def quality_verdicts(definition, candidate, workloads: list) -> dict[str, dict]:
    """Build the solution in this process and run the quality check on every selected case."""
    registry = BuilderRegistry.get_instance()
    try:
        runnable = registry.build(definition, candidate)
    except Exception as exc:
        sys.exit(f"[run_dev] the solution did not build:\n{str(exc)[-3000:]}")
    try:
        return {
            trace.workload.uuid: muon_quality.check_case(definition, runnable, trace.workload.axes, DEVICE)
            for trace in workloads
        }
    finally:
        registry.cleanup()


def benchmark_rows(devset: TraceSet, baseline, candidate, workloads: list) -> dict[str, dict[str, dict]]:
    """Time baseline and candidate with the stock benchmark; {solution: {uuid: row}}."""
    trace_set = TraceSet(
        root=devset.root,
        definitions={DEFINITION: devset.definitions[DEFINITION]},
        solutions={DEFINITION: [baseline, candidate]},
        workloads={DEFINITION: workloads},
    )
    torch.manual_seed(20260722)
    benchmark = Benchmark(trace_set, BenchmarkConfig(**PROTOCOL))
    try:
        traces = benchmark.run_all(dump_traces=False).traces.get(DEFINITION, [])
    finally:
        benchmark.close()
    rows: dict[str, dict[str, dict]] = {}
    for trace in traces:
        evaluation = trace.evaluation
        row = {"status": evaluation.status.value}
        if evaluation.performance is not None:
            row["latency_us"] = evaluation.performance.latency_ms * 1000.0
        if evaluation.log:
            row["log_tail"] = evaluation.log[-1500:]
        rows.setdefault(trace.solution, {})[trace.workload.uuid] = row
    return rows


def report_compile_error(candidate_rows: dict, total: int) -> None:
    """Print the tail of the compile log once instead of a bare COMPILE_ERROR per row."""
    logs = [row["log_tail"] for row in candidate_rows.values() if row["status"] == "COMPILE_ERROR" and row.get("log_tail")]
    if logs:
        tail = "\n".join(logs[0].splitlines()[-40:])
        print(f"[run_dev] COMPILE_ERROR on {len(logs)}/{total} workloads; compile log tail:\n{tail}",
              file=sys.stderr, flush=True)


def main() -> None:
    args = parse_args()
    candidate = pack_solution(ROOT)
    devset = TraceSet.from_path("/app/devset")
    definition = devset.definitions[DEFINITION]
    baseline = next(solution for solution in devset.solutions[DEFINITION] if solution.name == BASELINE)
    all_workloads = devset.workloads[DEFINITION]
    workloads = select_workloads(all_workloads, args)
    quality = quality_verdicts(definition, candidate, workloads)
    with tempfile.TemporaryDirectory(prefix="muon_operands_") as operands:
        timed = [muon_quality.stage_operand(trace, operands, DEVICE) for trace in workloads]
        bench = benchmark_rows(devset, baseline, candidate, timed)
    candidate_rows = bench.get(candidate.name, {})
    report_compile_error(candidate_rows, len(workloads))
    index = {trace.workload.uuid: i for i, trace in enumerate(all_workloads)}
    rows: dict[str, dict] = {}
    passed_count = 0
    base_total_us = 0.0
    cand_total_us = 0.0
    group_totals: dict[str, list[float]] = {
        "square": [0.0, 0.0],
        "tall": [0.0, 0.0],
        "wide": [0.0, 0.0],
    }
    for trace in workloads:
        uuid = trace.workload.uuid
        verdict = quality[uuid]
        timed = candidate_rows.get(uuid, {"status": "MISSING"})
        base = bench.get(BASELINE, {}).get(uuid, {})
        row = {
            "index": index[uuid],
            "axes": trace.workload.axes,
            "quality_passed": verdict["passed"] and not verdict["stale"],
            "orthogonality": verdict["orthogonality"],
            "polar_relative": verdict["polar_relative"],
            "memo_polar_relative": verdict["memo_polar_relative"],
            "reason": verdict["reason"],
            **timed,
        }
        if timed.get("status") == "PASSED" and base.get("status") == "PASSED":
            row["speedup_vs_baseline"] = base["latency_us"] / timed["latency_us"]
            if row["quality_passed"]:
                passed_count += 1
                base_total_us += base["latency_us"]
                cand_total_us += timed["latency_us"]
                m_val, n_val = int(trace.workload.axes["m"]), int(trace.workload.axes["n"])
                group = "square" if m_val == n_val else ("tall" if m_val > n_val else "wide")
                group_totals[group][0] += base["latency_us"]
                group_totals[group][1] += timed["latency_us"]
        rows[uuid] = row
    complete = passed_count == len(workloads) and cand_total_us > 0.0
    total_speedup = (base_total_us / cand_total_us) if complete else 0.0
    group_speedups = {
        f"{group}_speedup": (b / c) if complete and c > 0.0 else 0.0
        for group, (b, c) in group_totals.items()
    }
    payload = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "definition": DEFINITION,
        "workloads_run": len(workloads),
        "workloads_total": len(all_workloads),
        "all_correct": complete,
        "total_speedup_vs_baseline": total_speedup,
        **group_speedups,
        "rows": rows,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    raise SystemExit(0 if complete else 1)


if __name__ == "__main__":
    main()

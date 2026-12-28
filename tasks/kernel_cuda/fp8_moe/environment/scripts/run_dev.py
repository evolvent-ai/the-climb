#!/usr/bin/env python3
"""Replay selected local workloads against FlashInfer.

Use the verifier's benchmark measurement protocol and 90% matched-ratio
threshold for the selected local workloads. `mean_speedup_vs_flashinfer`
is their local mean. A full local replay includes the correctness-only
edge; the official performance mean excludes that edge. A full replay
costs a full leg's wall: `--limit N` or `--workload-index I` replay a subset
while you iterate, and scripts/profile_dev.py is the fast diagnostic when
you only need to see where the time goes. The cross-call rewrite check
described in the task instructions is not part of this script.

Formal loop-test feedback returns a `scores` object with exactly these fields:
correctness, short_speedup, medium_speedup, long_speedup, overall_speedup. `correctness` is 0 or 1; speedups are nonnegative
numbers rounded to 4 decimal places. Candidate failures return zeros.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch
from flashinfer_bench import Benchmark, BenchmarkConfig, TraceSet

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pack_solution import pack_solution

DEFINITION = "moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048"
BASELINE = "flashinfer_wrapper_9sdjf3"

# The task's protocol, as the verifier applies it. The benchmark itself runs
# with the ratio relaxed to the smallest value BenchmarkConfig accepts so the
# denominator is timed unconditionally; PROTOCOL's ratio is applied below.
PROTOCOL = {
    "timeout_seconds": 1800,
    "profile_baseline": False,
    "warmup_runs": 10,
    "iterations": 50,
    "num_trials": 3,
    "atol": 1.0,
    "rtol": 0.3,
    "required_matched_ratio": 0.9,
}
BENCH_CONFIG = {**PROTOCOL, "required_matched_ratio": 1e-9}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--limit", type=int, metavar="N", help="replay only the first N workloads")
    subset.add_argument(
        "--workload-index", type=int, metavar="I",
        help="replay only workload I, the `index` each row reports (0-based, devset order)",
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


def bench(devset: TraceSet, solutions: list, workloads: list) -> list:
    trace_set = TraceSet(
        root=devset.root,
        definitions={DEFINITION: devset.definitions[DEFINITION]},
        solutions={DEFINITION: solutions},
        workloads={DEFINITION: workloads},
    )
    torch.manual_seed(20260722)
    benchmark = Benchmark(trace_set, BenchmarkConfig(**BENCH_CONFIG))
    try:
        return benchmark.run_all(dump_traces=False).traces.get(DEFINITION, [])
    finally:
        benchmark.close()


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
    baseline = next(solution for solution in devset.solutions[DEFINITION] if solution.name == BASELINE)
    all_workloads = devset.workloads[DEFINITION]
    workloads = select_workloads(all_workloads, args)
    traces = bench(devset, [baseline, candidate], workloads)
    # Rows keep their position in the full devset, so an `index` read off a
    # full run names the same workload to --workload-index.
    index = {trace.workload.uuid: i for i, trace in enumerate(all_workloads)}
    rows: dict[str, dict[str, dict]] = {}
    for trace in traces:
        evaluation = trace.evaluation
        row = {"status": evaluation.status.value, "index": index[trace.workload.uuid], "axes": trace.workload.axes}
        if evaluation.performance is not None:
            row["latency_us"] = evaluation.performance.latency_ms * 1000.0
        if evaluation.correctness is not None:
            row["max_abs_error"] = evaluation.correctness.max_absolute_error
            row["max_rel_error"] = evaluation.correctness.max_relative_error
            row["matched_ratio"] = (evaluation.correctness.extra or {}).get("matched_ratio")
        if evaluation.log:
            row["log_tail"] = evaluation.log[-1500:]
        rows.setdefault(trace.solution, {})[trace.workload.uuid] = row
    candidate_rows = rows.get(candidate.name, {})
    report_compile_error(candidate_rows, len(workloads))
    ratios = []
    for uuid, row in candidate_rows.items():
        # The grader's bar: status PASSED and the recorded matched ratio at or above the protocol's.
        row["passed"] = row["status"] == "PASSED" and (row.get("matched_ratio") or 0.0) >= PROTOCOL["required_matched_ratio"]
        base = rows.get(BASELINE, {}).get(uuid, {})
        if row["passed"] and base.get("latency_us"):
            row["flashinfer_latency_us"] = base["latency_us"]
            row["speedup_vs_flashinfer"] = base["latency_us"] / row["latency_us"]
            ratios.append(row["speedup_vs_flashinfer"])
    complete = len(ratios) == len(workloads)
    payload = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "definition": DEFINITION,
        # A subset's mean is over the subset only; these two say which.
        "workloads_run": len(workloads),
        "workloads_total": len(all_workloads),
        "all_correct": complete,
        # Mean over selected local workloads; a full local run includes the edge.
        "mean_speedup_vs_flashinfer": statistics.fmean(ratios) if complete else 0.0,
        "rows": candidate_rows,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    raise SystemExit(0 if complete else 1)


if __name__ == "__main__":
    main()

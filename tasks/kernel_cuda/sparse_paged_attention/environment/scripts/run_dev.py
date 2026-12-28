#!/usr/bin/env python3
"""Replay the whole benchmark against the scoring baseline, as scoring does.

Same benchmark, same measurement protocol, same replays as the verifier's
candidate leg, so `mean_speedup_vs_baseline` is the number you are scored on
rather than a cheaper approximation of it. That costs a full leg's wall:
`--limit N` or `--workload-index I` replay a subset while you iterate, and
scripts/profile_dev.py is the fast diagnostic when you only need to see where
the time goes.

Formal loop-test feedback returns a `scores` object with exactly these fields:
correctness, single_pair_speedup, small_batch_speedup, high_batch_speedup, overall_speedup. `correctness` is 0 or 1; speedups are nonnegative
numbers rounded to 2 decimal places. Candidate failures return zeros.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch
from flashinfer_bench import Benchmark, BenchmarkConfig, Solution, TraceSet

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pack_solution import pack_solution

DEFINITION = "dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64"
BASELINE = "task-dsa-baseline-trtllm-nosync"

# The scored protocol, as the verifier runs it.
PROTOCOL = {
    "timeout_seconds": 900,
    "profile_baseline": False,
    "warmup_runs": 10,
    "iterations": 50,
    "num_trials": 3,
    "atol": 1e-2,
    "rtol": 1e-2,
}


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
    baseline = Solution.model_validate_json((ROOT / "baseline" / "solution.json").read_text(encoding="utf-8"))
    all_workloads = devset.workloads[DEFINITION]
    workloads = select_workloads(all_workloads, args)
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
        if evaluation.log:
            row["log_tail"] = evaluation.log[-1500:]
        rows.setdefault(trace.solution, {})[trace.workload.uuid] = row
    candidate_rows = rows.get(candidate.name, {})
    report_compile_error(candidate_rows, len(workloads))
    ratios = []
    for uuid, row in candidate_rows.items():
        base = rows.get(BASELINE, {}).get(uuid, {})
        if row["status"] == "PASSED" and base.get("status") == "PASSED":
            row["speedup_vs_baseline"] = base["latency_us"] / row["latency_us"]
            ratios.append(row["speedup_vs_baseline"])
    complete = len(ratios) == len(workloads)
    payload = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "definition": DEFINITION,
        # A subset's mean is over the subset only; these two say which.
        "workloads_run": len(workloads),
        "workloads_total": len(all_workloads),
        "all_correct": complete,
        # This is the graded number.
        "mean_speedup_vs_baseline": statistics.fmean(ratios) if complete else 0.0,
        "rows": candidate_rows,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    raise SystemExit(0 if complete else 1)


if __name__ == "__main__":
    main()

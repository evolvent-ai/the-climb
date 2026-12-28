#!/usr/bin/env python3
"""Replay the whole 88-shape benchmark and the task's checks, as scoring does.

Same flashinfer-bench protocol, same shapes, same checks (scripts/fht_checks.py)
as the verifier's candidate leg. The denominator differs: `mean_speedup_vs_baseline`
here divides by `fht_baseline`, the FP32 starter shipped in /app/devset, while
the score divides by the Dao fast-hadamard-transform build, which is far
faster. Read your own `latency_us` column as the number that transfers and
spend an `loop-test` call for the scored ratio. A full replay costs a full leg's
wall: `--limit N` or `--workload-index I` replay a subset while you iterate,
and scripts/profile_dev.py is the fast diagnostic when you only need to see
where the time goes.

Formal loop-test feedback returns a `scores` object with exactly these fields:
correctness, decode_speedup, mixed_speedup, prefill_speedup, overall_speedup. `correctness` is 0 or 1; speedups are nonnegative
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
import fht_checks
from pack_solution import pack_solution

DEFINITION = "fht_online_rotation_bf16"
BASELINE = "fht_baseline"
SEED = 20260722

# The scored protocol, as the verifier runs it.
PROTOCOL = {
    "timeout_seconds": 900,
    "profile_baseline": False,
    "warmup_runs": 10,
    "iterations": 50,
    "num_trials": 3,
    "atol": 5e-2,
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
    """The workloads to replay; rows keep their index in the full devset either way."""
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
    definition = devset.definitions[DEFINITION]
    baseline = next(s for s in devset.solutions[DEFINITION] if s.name == BASELINE)
    all_workloads = devset.workloads[DEFINITION]
    workloads = select_workloads(all_workloads, args)
    trace_set = TraceSet(
        root=devset.root,
        definitions={DEFINITION: definition},
        solutions={DEFINITION: [baseline, candidate]},
        workloads={DEFINITION: workloads},
    )
    torch.manual_seed(SEED)
    benchmark = Benchmark(trace_set, BenchmarkConfig(**PROTOCOL))
    try:
        traces = benchmark.run_all(dump_traces=False).traces.get(DEFINITION, [])
    finally:
        benchmark.close()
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
    passed = [uuid for uuid, row in candidate_rows.items() if row["status"] == "PASSED"]
    checks = {}
    if len(passed) == len(workloads):
        checks = fht_checks.check_solution(definition, candidate, workloads, Path(devset.root), SEED)
    ratios = []
    for uuid, row in candidate_rows.items():
        if uuid in checks:
            row["checks"] = checks[uuid]
        base = rows.get(BASELINE, {}).get(uuid, {})
        if row["status"] == "PASSED" and base.get("status") == "PASSED":
            row["speedup_vs_baseline"] = base["latency_us"] / row["latency_us"]
            ratios.append(row["speedup_vs_baseline"])
    complete = (
        len(ratios) == len(workloads)
        and len(checks) == len(workloads)
        and all(verdict["ok"] for verdict in checks.values())
    )
    payload = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "definition": DEFINITION,
        "workloads_run": len(workloads),
        "workloads_total": len(all_workloads),
        "all_correct": complete,
        "mean_speedup_vs_baseline": statistics.fmean(ratios) if complete else 0.0,
        "rows": candidate_rows,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    raise SystemExit(0 if complete else 1)


if __name__ == "__main__":
    main()

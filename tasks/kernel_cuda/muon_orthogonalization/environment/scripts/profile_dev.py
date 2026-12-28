#!/usr/bin/env python3
"""Profile one visible workload with NCU or a PyTorch/CUPTI fallback, on the
case's synthesized momentum matrix - the operand the quality check judges and
the benchmark times."""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from flashinfer_bench import TraceSet
from flashinfer_bench.agents import flashinfer_bench_run_ncu
from flashinfer_bench.bench.evaluators.utils import allocate_outputs
from flashinfer_bench.compile import BuilderRegistry
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from muon_quality import build_case, stage_operand
from pack_solution import pack_solution

DEFINITION = "muon_ns_orthogonalize_bf16"


def _torch_profile(candidate, dataset: TraceSet, trace, iterations: int) -> str:
    """Provider-safe CUDA timeline fallback when NCU counters are unavailable."""
    definition = dataset.definitions[DEFINITION]
    workload = trace.workload
    runnable = BuilderRegistry.get_instance().build(definition, candidate)
    try:
        device = "cuda:0"
        axes = workload.axes
        momentum, _ = build_case(
            int(axes["m"]),
            int(axes["n"]),
            int(axes["case_seed"]),
            int(axes["spectrum"]),
            device,
        )
        inputs = [momentum]
        with torch.no_grad():
            if runnable.metadata.destination_passing_style:
                outputs = allocate_outputs(definition, inputs, device)
                runnable(*inputs, *outputs)
            else:
                runnable(*inputs)
        torch.cuda.synchronize()
        activities = [
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
        with torch.profiler.profile(
            activities=activities,
            record_shapes=True,
            profile_memory=False,
            with_stack=False,
        ) as profiler:
            with torch.no_grad():
                for _ in range(iterations):
                    if runnable.metadata.destination_passing_style:
                        outputs = allocate_outputs(definition, inputs, device)
                        runnable(*inputs, *outputs)
                    else:
                        runnable(*inputs)
            torch.cuda.synchronize()
        return profiler.key_averages().table(
            sort_by="self_cuda_time_total",
            row_limit=40,
        )
    finally:
        runnable.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--workload-index", type=int, default=0)
    parser.add_argument("--set", default="detailed")
    parser.add_argument("--kernel-name")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument(
        "--backend",
        choices=("auto", "ncu", "torch"),
        default="auto",
        help="auto tries NCU and falls back to the PyTorch/CUPTI timeline",
    )
    parser.add_argument("--torch-iterations", type=int, default=3)
    args = parser.parse_args()
    dataset = TraceSet.from_path("/app/devset")
    workloads = dataset.workloads[DEFINITION]
    if args.list:
        for index, trace in enumerate(workloads):
            print(index, trace.workload.uuid, trace.workload.axes)
        return
    if not 0 <= args.workload_index < len(workloads):
        raise SystemExit("workload index is out of range")
    if args.torch_iterations < 1:
        raise SystemExit("--torch-iterations must be positive")
    candidate = pack_solution(ROOT)
    trace = workloads[args.workload_index]
    if args.backend != "torch":
        with tempfile.TemporaryDirectory(prefix="muon_operands_") as operands:
            output = flashinfer_bench_run_ncu(
                candidate,
                stage_operand(trace, operands, "cuda:0").workload,
                trace_set_path="/app/devset",
                set=args.set,
                kernel_name=args.kernel_name,
                timeout=args.timeout,
                max_lines=None,
            )
        print(output)
        if not output.startswith("ERROR:"):
            return
        if args.backend == "ncu":
            raise SystemExit(1)
        print(
            "NCU counters are unavailable from this provider; "
            "falling back to the PyTorch/CUPTI CUDA timeline.",
            file=sys.stderr,
        )
    try:
        print(_torch_profile(candidate, dataset, trace, args.torch_iterations))
    except Exception as exc:
        print(
            f"ERROR: PyTorch/CUPTI profiling failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()

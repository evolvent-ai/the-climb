#!/usr/bin/env python3
"""Profile one visible workload with NCU or a PyTorch/CUPTI fallback."""
from __future__ import annotations

import argparse
import fcntl
import sys
from pathlib import Path

from flashinfer_bench import TraceSet
from flashinfer_bench.agents import flashinfer_bench_run_ncu
from flashinfer_bench.bench.evaluators.utils import allocate_outputs
from flashinfer_bench.bench.utils import gen_inputs, load_safetensors
from flashinfer_bench.compile import BuilderRegistry
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pack_solution import pack_solution

DEFINITION = "fht_online_rotation_bf16"


def _torch_profile(candidate, dataset: TraceSet, trace, iterations: int) -> str:
    """Provider-safe CUDA timeline fallback when NCU counters are unavailable."""
    definition = dataset.definitions[DEFINITION]
    workload = trace.workload
    runnable = BuilderRegistry.get_instance().build(definition, candidate)
    try:
        safe_tensors = None
        if any(spec.type == "safetensors" for spec in workload.inputs.values()):
            safe_tensors = load_safetensors(
                definition, workload, Path("/app/devset")
            )
        device = "cuda:0"
        inputs = gen_inputs(definition, workload, device, safe_tensors)
        outputs = (
            allocate_outputs(definition, inputs, device)
            if runnable.metadata.destination_passing_style else []
        )
        with torch.no_grad():
            runnable(*inputs, *outputs)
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
                    runnable(*inputs, *outputs)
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
    # Builders share deterministic paths and cleanup deletes those paths. Keep
    # the lock outside the build tree and hold it through use and cleanup.
    with (ROOT / ".profile_dev.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.backend != "torch":
            output = flashinfer_bench_run_ncu(
                candidate,
                trace.workload,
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

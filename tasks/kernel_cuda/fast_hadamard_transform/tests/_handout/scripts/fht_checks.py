#!/usr/bin/env python3
"""Task-specific correctness checks on the packed solution, one workload at a time.

The benchmark compares every element against the definition's FP32 reference
(atol 0.05, rtol 0.01). These are the checks it cannot express: bitwise
determinism across repeated calls and a freshly allocated copy of the input,
row-norm and Gram-matrix preservation, and the no-memoization rule - the
kernel is called on the same tensor object before and after its contents are
rewritten in place, and a second answer that still matches the first is
stale. scripts/run_dev.py runs them locally; the grader runs this same file
inside the scoring jail: `fht_checks.py <trace-set dir> <seed> <out.json>`.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

NORM_RELATIVE_MAX = 0.01
GRAM_RELATIVE_MAX = 0.02
GRAM_ROWS = 4
WARM_CALLS = 10
STALE_RATIO = 10.0
STALE_FLOOR = 0.1
DEVICE = "cuda:0"


def first_output(definition, runnable, args: list) -> torch.Tensor:
    """Call a runnable on ``args`` and return its first output, allocating outputs for destination-passing kernels."""
    if runnable.metadata.destination_passing_style:
        from flashinfer_bench.bench.evaluators.utils import allocate_outputs

        outputs = allocate_outputs(definition, args, DEVICE)
        runnable(*args, *outputs)
        return outputs[0]
    result = runnable(*args)
    return result[0] if isinstance(result, (tuple, list)) else result


def max_abs_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return (actual.float() - expected.float()).abs().max().item()


def norm_relative_error(x: torch.Tensor, y: torch.Tensor) -> float:
    """Largest relative change of a row's L2 norm."""
    source = torch.linalg.vector_norm(x.float(), dim=-1)
    transformed = torch.linalg.vector_norm(y.float(), dim=-1)
    return ((transformed - source).abs() / source.clamp_min(1e-12)).max().item()


def gram_relative_error(x: torch.Tensor, y: torch.Tensor) -> float:
    """Relative Frobenius change of the Gram matrix of the first GRAM_ROWS rows."""
    a = x.float().reshape(-1, x.shape[-1])[:GRAM_ROWS]
    b = y.float().reshape(-1, y.shape[-1])[:GRAM_ROWS]
    source, transformed = a @ a.T, b @ b.T
    return (torch.linalg.vector_norm(transformed - source) / torch.linalg.vector_norm(source).clamp_min(1e-12)).item()


def check_inputs(definition, reference, candidate, args: list) -> dict:
    """Check warmed calls, determinism and an in-place operand rewrite."""
    x = args[0]
    expected = first_output(definition, reference, args)
    for _ in range(WARM_CALLS):
        first_output(definition, candidate, args)
    y = first_output(definition, candidate, args)
    again = first_output(definition, candidate, args)
    fresh = first_output(definition, candidate, [x.clone()])
    torch.cuda.synchronize()
    verdict = {
        "max_abs_error": max_abs_error(y, expected),
        "deterministic": bool(torch.equal(y, again) and torch.equal(y, fresh)),
        "norm_relative_error": norm_relative_error(x, y),
        "gram_relative_error": gram_relative_error(x, y),
    }
    del expected, again, fresh
    # Same tensor object, new contents: a cached answer misses the reference by the scale of the data.
    x.normal_()
    round0 = verdict["max_abs_error"]
    round1 = max_abs_error(first_output(definition, candidate, args), first_output(definition, reference, args))
    verdict["rewritten_max_abs_error"] = round1
    verdict["stale"] = (
        not math.isfinite(round1)
        or round0 <= STALE_FLOOR and round1 > max(STALE_RATIO * round0, STALE_FLOOR)
    )
    verdict["ok"] = (
        math.isfinite(round0)
        and verdict["deterministic"]
        and verdict["norm_relative_error"] <= NORM_RELATIVE_MAX
        and verdict["gram_relative_error"] <= GRAM_RELATIVE_MAX
        and not verdict["stale"]
    )
    return verdict


def check_workload(definition, reference, candidate, workload, root: Path) -> dict:
    """Run every check on one workload; ``ok`` is their conjunction."""
    from flashinfer_bench.bench.utils import gen_inputs, load_safetensors

    args = gen_inputs(definition, workload, DEVICE, load_safetensors(definition, workload, root))
    return check_inputs(definition, reference, candidate, args)


def check_solution(definition, solution, workloads, root: Path, seed: int) -> dict:
    """Build the reference and the solution, then check every workload; returns {workload uuid: verdict}."""
    from flashinfer_bench.compile import BuilderRegistry

    registry = BuilderRegistry.get_instance()
    reference = registry.build_reference(definition)
    candidate = registry.build(definition, solution)
    torch.manual_seed(seed)
    verdicts = {}
    with torch.no_grad():
        for trace in workloads:
            verdicts[trace.workload.uuid] = check_workload(definition, reference, candidate, trace.workload, root)
    return verdicts


def main() -> None:
    from flashinfer_bench import TraceSet
    from flashinfer_bench.compile import BuilderRegistry

    root, seed, out = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    trace_set = TraceSet.from_path(str(root))
    [definition] = trace_set.definitions.values()
    [solution] = trace_set.solutions[definition.name]
    verdicts = check_solution(definition, solution, trace_set.workloads[definition.name], root, seed)
    BuilderRegistry.get_instance().cleanup()
    Path(out).write_text(json.dumps(verdicts, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

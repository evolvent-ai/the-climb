"""Reject a candidate that answers from a cross-call cache.

The benchmark calls a solution many times on the same tensors, so a cache
keyed on tensor identity or address would hit on every iteration after the
first. This script calls the packed candidate on one set of tensor objects,
rewrites tensor contents, sparse indices, and the softmax scale in place, and
compares each current answer against the definition's reference. A working
kernel tracks the reference after every change; a stale answer is wrong by the
scale of the data.
"""
import json
import math
import sys
from pathlib import Path

import torch

STALE_RATIO = 10.0
STALE_FLOOR = 0.1
# The benchmark warms a solution up before timing, so the gate asks the same
# number of times before it compares.
WARM_CALLS = 10
REWRITTEN = (0, 1, 2, 3)  # q_nope, q_pe, ckv_cache, kpe_cache
DEVICE = "cuda:0"


def outputs_of(definition, runnable, args):
    if runnable.metadata.destination_passing_style:
        from flashinfer_bench.bench.evaluators.utils import allocate_outputs

        outputs = allocate_outputs(definition, args, DEVICE)
        runnable(*args, *outputs)
        return outputs
    result = runnable(*args)
    return list(result) if isinstance(result, (tuple, list)) else [result]


def snapshot_args(args):
    return [arg.clone() if isinstance(arg, torch.Tensor) else arg for arg in args]


def max_abs_error(actual, expected) -> float:
    if actual.shape != expected.shape:
        return math.inf
    actual, expected = actual.float(), expected.float()
    finite = torch.isfinite(actual) & torch.isfinite(expected)
    same_inf = torch.isinf(actual) & torch.isinf(expected) & (actual == expected)
    if not (finite | same_inf).all().item():
        return math.inf
    if not finite.any().item():
        return 0.0
    return (actual[finite] - expected[finite]).abs().max().item()


def stale_transition(round0: float, round1: float) -> bool:
    if not math.isfinite(round0) or not math.isfinite(round1):
        return True
    return round0 <= STALE_FLOOR and round1 > max(STALE_RATIO * round0, STALE_FLOOR)


def error_against_reference(definition, candidate, reference, args) -> float:
    reference_args = snapshot_args(args)
    actual = outputs_of(definition, candidate, args)
    expected = outputs_of(definition, reference, reference_args)
    # The pinned evaluator permits a non-DPS candidate to omit lse.
    if len(expected) != len(definition.outputs) or not 1 <= len(actual) <= len(expected):
        return math.inf
    return max(max_abs_error(x, y) for x, y in zip(actual, expected))


def main() -> None:
    from flashinfer_bench import TraceSet
    from flashinfer_bench.bench.utils import gen_inputs, load_safetensors
    from flashinfer_bench.compile import BuilderRegistry

    root, seed, out = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    trace_set = TraceSet.from_path(str(root))
    [definition] = trace_set.definitions.values()
    [solution] = trace_set.solutions[definition.name]
    registry = BuilderRegistry.get_instance()
    try:
        reference = registry.build_reference(definition)
        candidate = registry.build(definition, solution)
        torch.manual_seed(seed)
        verdicts = {}
        with torch.no_grad():
            for trace in trace_set.workloads[definition.name]:
                workload = trace.workload
                args = gen_inputs(definition, workload, DEVICE, load_safetensors(definition, workload, root))
                for _ in range(WARM_CALLS):
                    outputs_of(definition, candidate, args)
                round0 = error_against_reference(definition, candidate, reference, args)
                for index in REWRITTEN:
                    args[index].normal_()
                round1 = error_against_reference(definition, candidate, reference, args)
                stale = stale_transition(round0, round1)
                checks = {"tensors": {"round0": round0, "round1": round1, "stale": stale}}

                round0 = round1
                indices = args[4]
                num_slots = args[2].shape[0] * args[2].shape[1]
                shift = args[2].shape[1] if args[2].shape[0] > 1 else 1
                indices.copy_(torch.where(indices >= 0, (indices + shift) % num_slots, indices))
                round1 = error_against_reference(definition, candidate, reference, args)
                stale = stale_transition(round0, round1)
                checks["sparse_indices"] = {"round0": round0, "round1": round1, "stale": stale}

                round0 = round1
                scale = float(args[5])
                args[5] = scale * 2.0 if scale <= 1.0 else scale / 2.0
                round1 = error_against_reference(definition, candidate, reference, args)
                stale = stale_transition(round0, round1)
                checks["sm_scale"] = {"round0": round0, "round1": round1, "stale": stale}
                verdicts[workload.uuid] = {
                    "round0": checks["tensors"]["round0"],
                    "round1": round1,
                    "stale": any(check["stale"] for check in checks.values()),
                    "checks": checks,
                }
    finally:
        registry.cleanup()
    Path(out).write_text(json.dumps(verdicts, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

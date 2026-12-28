"""Reject a candidate that answers from a cross-call cache.

The benchmark calls a solution many times on the same tensor objects, so a
cache keyed on tensor identity or address would hit on every call after the
first. This script calls the packed candidate on one set of input and output
tensor objects, rewrites tensor inputs and scalar routing arguments between rounds,
and compares each answer against the definition's reference by the contest
gate's matched ratio. The expert weights and their block scales are left
alone: caching a layout transform by weight identity is allowed here. A
working kernel tracks the reference after every change; a stale answer loses
most of its elements.
"""
import json
import sys
from pathlib import Path

import torch

STALE_RATIO = 0.4  # a round-1 answer matching fewer elements than this answered the old question
WARM_CALLS = 10
DEVICE = "cuda:0"


def output_of(definition, runnable, args, outputs=None):
    from flashinfer_bench.bench.evaluators.utils import allocate_outputs, normalize_result

    if runnable.metadata.destination_passing_style:
        if outputs is None:
            outputs = allocate_outputs(definition, args, DEVICE)
        runnable(*args, *outputs)
        return outputs[0]
    return normalize_result(definition, runnable(*args), DEVICE)[0]


def snapshot_args(args):
    return [arg.clone() if isinstance(arg, torch.Tensor) else arg for arg in args]


def matched_ratio(actual, expected, atol: float, rtol: float) -> float:
    """Share of elements inside atol or rtol, as flashinfer-bench counts them; non-finite counts as wrong."""
    if actual.shape != expected.shape:
        return 0.0
    x, y = actual.float(), expected.float()
    error = (x - y).abs()
    mismatched = ((error > atol) & (error / (y.abs() + 1e-8) > rtol)) | ~torch.isfinite(x)
    return 1.0 - mismatched.float().mean().item()


def matched_ratio_against_reference(definition, candidate, reference, args, atol: float, rtol: float, candidate_outputs=None) -> float:
    reference_args = snapshot_args(args)
    return matched_ratio(
        output_of(definition, candidate, args, candidate_outputs),
        output_of(definition, reference, reference_args),
        atol,
        rtol,
    )


def rewrite(tensors: dict, generator, offset: int) -> None:
    """Refill the per-call inputs in place, shaped like the benchmark's own generators."""
    logits = torch.randn(tensors["routing_logits"].shape, generator=generator, device=DEVICE)
    logits[:, [offset, offset + 16]] += 4.0
    tensors["routing_logits"].copy_(logits)
    tensors["routing_bias"].copy_(0.05 * torch.randn(tensors["routing_bias"].shape, generator=generator, device=DEVICE))
    hidden = tensors["hidden_states"]
    hidden.copy_(torch.randn(hidden.shape, generator=generator, device=DEVICE).clamp_(-2.0, 2.0))
    scale = tensors["hidden_states_scale"]
    scale.copy_(torch.randn(scale.shape, generator=generator, device=DEVICE))


def main() -> None:
    from flashinfer_bench import TraceSet
    from flashinfer_bench.bench.evaluators.utils import allocate_outputs
    from flashinfer_bench.bench.utils import gen_inputs, load_safetensors
    from flashinfer_bench.compile import BuilderRegistry

    root, seed, out = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    gate = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    atol, rtol, armed = gate["atol"], gate["rtol"], gate["required_matched_ratio"]
    trace_set = TraceSet.from_path(str(root))
    [definition] = trace_set.definitions.values()
    [solution] = trace_set.solutions[definition.name]
    names = list(definition.inputs)
    registry = BuilderRegistry.get_instance()
    try:
        reference = registry.build_reference(definition)
        candidate = registry.build(definition, solution)
        torch.manual_seed(seed)
        generator = torch.Generator(device=DEVICE).manual_seed(seed)
        verdicts = {}
        with torch.no_grad():
            for trace in trace_set.workloads[definition.name]:
                workload = trace.workload
                args = gen_inputs(definition, workload, DEVICE, load_safetensors(definition, workload, root))
                tensors = dict(zip(names, args))
                # Match the benchmark's DPS lifetime, including graph warmup/capture/replay.
                candidate_outputs = allocate_outputs(definition, args, DEVICE) if candidate.metadata.destination_passing_style else None
                for _ in range(WARM_CALLS):
                    output_of(definition, candidate, args, candidate_outputs)
                round0 = matched_ratio_against_reference(definition, candidate, reference, args, atol, rtol, candidate_outputs)
                rewrite(tensors, generator, int(tensors["local_expert_offset"]))
                round1 = matched_ratio_against_reference(definition, candidate, reference, args, atol, rtol, candidate_outputs)
                checks = {"tensors": {"round0": round0, "round1": round1, "stale": round0 >= armed and round1 < STALE_RATIO}}

                round0 = round1
                offset_index = names.index("local_expert_offset")
                offset = int(args[offset_index])
                args[offset_index] = (offset + 32) % 256
                tensors["routing_logits"].copy_(tensors["routing_logits"].roll(32, dims=-1))
                tensors["routing_bias"].copy_(tensors["routing_bias"].roll(32, dims=-1))
                round1 = matched_ratio_against_reference(definition, candidate, reference, args, atol, rtol, candidate_outputs)
                checks["local_expert_offset"] = {"round0": round0, "round1": round1, "stale": round0 >= armed and round1 < STALE_RATIO}

                round0 = round1
                factor_index = names.index("routed_scaling_factor")
                factor = float(args[factor_index])
                args[factor_index] = factor * 2.0 if factor <= 1.0 else factor / 2.0
                round1 = matched_ratio_against_reference(definition, candidate, reference, args, atol, rtol, candidate_outputs)
                checks["routed_scaling_factor"] = {"round0": round0, "round1": round1, "stale": round0 >= armed and round1 < STALE_RATIO}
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

"""The fixed 45-replay MoE benchmark plus one candidate-only correctness edge, replayed whole by every scored run."""
from __future__ import annotations

import random

DEFINITION = "moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048"
STRESS_UUID = "9c532fda-a0cb-51fc-8147-62e4256adc9e"


def group_name(seq_len: int) -> str:
    if seq_len <= 64:
        return "short"
    if seq_len <= 1024:
        return "medium"
    return "long"


def make_workloads(trace_set, seed: int):
    bench = [trace for trace in trace_set.workloads[DEFINITION] if trace.workload.uuid != STRESS_UUID]
    if len(bench) != 45:
        raise RuntimeError(f"expected the 45-replay MoE benchmark, found {len(bench)}")
    # The seed orders the replays; it never selects them.
    random.Random(seed).shuffle(bench)
    return bench


def stress_workloads(trace_set):
    stress = [trace for trace in trace_set.workloads[DEFINITION] if trace.workload.uuid == STRESS_UUID]
    if len(stress) != 1:
        raise RuntimeError(f"expected one no-local-expert edge replay, found {len(stress)}")
    return stress

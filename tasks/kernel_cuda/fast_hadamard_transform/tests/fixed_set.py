"""The fixed FHT benchmark: every scored run replays the whole 88-shape set, in dataset order."""
from __future__ import annotations

DEFINITION = "fht_online_rotation_bf16"


def group_name(tokens: int) -> str:
    return "decode" if tokens <= 64 else ("mixed" if tokens <= 2048 else "prefill")


def make_workloads(trace_set):
    # 32 records repeat another record's shape on purpose: values are drawn
    # fresh per run, so equal axes are different data.
    workloads = list(trace_set.workloads[DEFINITION])
    if len(workloads) != 88:
        raise RuntimeError(f"expected the 88-shape FHT benchmark, found {len(workloads)}")
    return workloads

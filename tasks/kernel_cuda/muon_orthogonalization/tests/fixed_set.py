"""The fixed 189-case Muon benchmark; every case re-seeded from the run seed."""
from __future__ import annotations

import json
import random
import uuid


DEFINITION = "muon_ns_orthogonalize_bf16"
NAMESPACE = uuid.UUID("a8619d3b-d492-49db-9f06-e3fdcb62dc54")


def group_name(m: int, n: int) -> str:
    if m == n:
        return "square"
    return "tall" if m > n else "wide"


def make_workloads(trace_set, seed: int):
    workloads = list(trace_set.workloads[DEFINITION])
    if len(workloads) != 189:
        raise RuntimeError(f"expected the 189-case Muon benchmark, found {len(workloads)}")
    selected = []
    for trace in workloads:
        axes = dict(trace.workload.axes)
        # Both passes synthesize each case from case_seed - the quality check
        # in its jail, the runner once per run for the benchmark to time - so
        # every scored run judges and times fresh operands; the shape and
        # spectrum grid is unchanged. The seed orders the cases; it never
        # selects them.
        axes["case_seed"] = int(
            uuid.uuid5(NAMESPACE, f"case:{seed}:{trace.workload.uuid}").int % (2**31 - 1)
        ) + 1
        selected.append(
            trace.model_copy(update={"workload": trace.workload.model_copy(update={"axes": axes})})
        )
    _reject_repeated_questions(selected)
    random.Random(seed ^ 0x5A17).shuffle(selected)
    return selected


def _reject_repeated_questions(traces) -> None:
    """No two cases may pose the identical question.

    The dataset's workloads carry no input specs - the runner points each
    case at its synthesized operand file only after this check - so the axes
    are the case: two cases with equal axes are the same matrix twice, and
    one worker process serves a whole leg, where a repeated question could be
    answered from a cache.
    """
    seen: dict[str, str] = {}
    for trace in traces:
        workload = trace.workload
        question = json.dumps(workload.model_dump(mode="json", exclude={"uuid"}), sort_keys=True)
        if question in seen:
            raise RuntimeError(
                f"Muon cases {seen[question]} and {workload.uuid} resolve to the identical "
                "question - same shape, same spectrum, same case_seed"
            )
        seen[question] = workload.uuid

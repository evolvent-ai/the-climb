"""The fixed 23-replay DSA benchmark, replayed whole by every scored run."""
from __future__ import annotations

import random


DEFINITION = "dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64"


def group_name(num_tokens: int) -> str:
    if num_tokens <= 2:
        return "single_pair"
    if num_tokens <= 6:
        return "small_batch"
    return "high_batch"


def make_workloads(trace_set, seed: int):
    workloads = list(trace_set.workloads[DEFINITION])
    if len(workloads) != 23:
        raise RuntimeError(f"expected the 23-replay DSA benchmark, found {len(workloads)}")
    if len({group_name(int(t.workload.axes["num_tokens"])) for t in workloads}) != 3:
        raise RuntimeError("DSA benchmark lost a token-count group")
    # The seed orders the replays; it never selects them. Operand values are
    # regenerated per run from the same seed (torch.manual_seed in
    # tests/pipeline/bench_driver.py).
    #
    # gdn and muon assert that no two replays pose the same question, because
    # one worker process now serves a whole leg and a repeated question would
    # be answerable from a cache. That assertion would say nothing here: only
    # sparse_indices is recorded, and q_nope / q_pe / ckv_cache / kpe_cache
    # carry no input spec at all, so flashinfer_bench.bench.utils.gen_inputs
    # draws them from the ambient RNG with no seed of their own. Two replays
    # with identical axes are still different data, and a shape-keyed cache
    # is caught by ordinary correctness. What is NOT caught - one replay's
    # own tensor objects reused across its ~150 timed calls - is what
    # tests/pipeline/memo_gate.py exists for.
    random.Random(seed).shuffle(workloads)
    return workloads

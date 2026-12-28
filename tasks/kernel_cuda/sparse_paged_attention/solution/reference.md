# Sparse attention on B200

Original task implementation by [Huan-ang Gao (@c7w)](https://github.com/c7w),
introduced in [PR #44](https://github.com/evolvent-ai/Hundred-Climbs/pull/44).

This task optimizes the complete DeepSeek sparse paged-attention call for the
provided split KV-cache layout. The public set contains all 23 official MLSys
2026 replays, pinned to dataset revision
`5e832ce88dd1013032b22a0e942979d7d2769cc3`. Every evaluation replays the whole set
and regenerates query and cache values from a fresh run seed.

## Workload and numerical contract

The fixed dimensions are 16 heads, CKV 512, KPE 64, top-k 2048, and page size 64.
All records have 8462 pages. Token counts are 1 (one record), 2 (eight), 6 (three),
7 (three), and 8 (eight), grouped as 9 single/pair, 3 small-batch and 11 high-batch
records. The cache-length axis is fixed. This measures decode and small-prefill
attention over the public trace coverage.

The definition's FP32 reference determines output and log-sum-exp semantics.
The benchmark applies `atol=0.01`, `rtol=0.01` to every required output element.
A non-DPS solution may return a one-tuple containing output, or output and LSE;
a DPS solution writes both allocated buffers. The rewrite checker follows the
same API convention. It warms ten calls, rewrites all query/cache/index tensors
and changes `sm_scale`, then compares against the recomputed reference. A stale
or non-finite transition fails the run. It uses a 0.1 absolute-error floor and a
10x deterioration ratio. Finite probes cannot prove arbitrary programs stateless;
the contract requires every call to use the current operands.

## External reference methods

L1 is [Cong's CuTe DSL hybrid attention](https://github.com/luongthecong123/learn-cutedsl/tree/5fa97b2a552877ffa54c99ec518aefcb670eb1d0).
The full upstream source set is vendored, and `dsa_attn.py::run` selects its fused
and persistent computation. The adapter compiles and caches launches by the
supplied softmax scale. This repairs the upstream entry point's constant-scale
assumption while retaining its numerical body, tile geometry and dispatch.

L2 is [Dogacel's fused sparse attention](https://github.com/Dogacel/DeepSeek-Sparse-Attention-Kernels/tree/9734cf83fe82a61466a24e0e95e7f470dff7eb47).
All five vendored files match the pin. The entry point runs the row-parallel
small-token kernel for T <= 2 and a 16-way split/combine kernel with an atomic
barrier for larger batches. It retains the upstream BF16 partial accumulator,
launch geometry, scratch reuse and generation counters. The public maximum of
eight tokens bounds the resident grid for this B200-specific method.

These are complete external contest implementations, including agent-assisted
engineering; the labels do not establish that their authors worked unaided.
The source and configuration audit establishes strong pinned implementations
on this workload. It does not claim an exhaustive search over every possible
B200 schedule or all newer external work.

L3 is a Codex `gpt-6-astra` reference from 2026-09-10: row-parallel decode
for T <= 2 and a parallel tree over FP32 softmax partials for larger batches.
Its provenance records access to the task, grader, L1/L2 sources and prior artifacts.
Detailed provenance is in
`tests/ladder/l3/meta.yaml` and [September 10 L3 forge record](https://github.com/evolvent-ai/Hundred-Climbs/tree/e582bfedc259a80b1e5535d1bafe123c399a43a3/tasks/kernel_cuda/sparse_paged_attention/tests/ladder/artifacts/l3_forge_2026_09_10/).

## Measurement and interpretation

The denominator is `task-dsa-baseline-trtllm-nosync`, FlashInfer's TRTLLM sparse MLA
path with the static top-k upper bound. Its API requires an interleaved cache,
so the denominator assembles that layout from the two provided cache tensors
on every call. Historical decomposition attributed about 79% of its time to
that interleaving. Reported speedups therefore include reading the supplied
layout natively; they are not isolated speedups of the attention arithmetic.

The metric equally averages 23 same-leg denominator/candidate latency ratios.
Stock flashinfer-bench uses 10 warmups, 50 CUPTI iterations and 3 trials, flushing
L2 before timed calls. The candidate and reference legs each time their own
denominator on the same B200. Ambient clocks are not locked. Final scoring
reruns every rung; the calibration table documents strength rather than replacing
those measurements. The relative tie tolerance is 2%. Reference ordering and
L4 placement are recorded warnings; candidate correctness failures score zero.

L4 is the fixed signed engineering horizon `129.132695` (`gamma = 1.0`),
computed under the uniform four-kernel physical roofline template
`mean_i(baseline_latency_i / max(compulsory_bytes_i / measured_hbm_bw, necessary_flops_i / measured_bf16_throughput, pinned_launch_floor))`
with `pinned_launch_floor = 1.785 us`. Its large numeric ratio reflects two
workload properties noted above: (1) ~79% of the FlashInfer denominator time
goes to `torch.cat` layout interleaving on every call, and (2) small decode
token counts (`T in {1, 2}`) have tiny compulsory memory/FLOP footprints that
approach the `1.785 us` launch floor. The old hardware measurements remain in
[fixed L4 evidence](https://github.com/evolvent-ai/Hundred-Climbs/tree/e582bfedc259a80b1e5535d1bafe123c399a43a3/tasks/kernel_cuda/sparse_paged_attention/tests/ladder/artifacts/l4_freeze_2026_09_10/);
runtime does not measure new hardware terms. This is an optimistic dense-kernel
model, not a universal algorithmic lower bound.

## Current calibration and audit records

| Rung | Signed arithmetic mean | Receipt and provenance |
| --- | ---: | --- |
| L1 | 18.385990 | `tests/ladder/l1/meta.yaml` |
| L2 | 26.830293 | `tests/ladder/l2/meta.yaml` |
| L3 | 29.763788 | `tests/ladder/l3/meta.yaml` |

The active runtime contract is `tests/ladder/spec.json`; rung metadata links to
the exact source hashes and calibration receipts. The final image is pinned in
`task.toml`. September 2026 source reconciliation, full Harbor validation and reference
contract checks are preserved in [September 17 audit](https://github.com/evolvent-ai/Hundred-Climbs/tree/e582bfedc259a80b1e5535d1bafe123c399a43a3/tasks/kernel_cuda/sparse_paged_attention/solution/quality_audit_2026_09_17/).

Earlier task documents and metadata are preserved byte for byte under
[earlier task documents](https://github.com/evolvent-ai/Hundred-Climbs/tree/e582bfedc259a80b1e5535d1bafe123c399a43a3/tasks/kernel_cuda/sparse_paged_attention/solution/history/pre_quality_audit_2026_09_17/), with a checksum manifest. All
original dated evidence packages retain their bytes and meaning at their recorded
revisions.

The current shared installer builds bubblewrap 0.12.0 from its SHA-256-checked
upstream release, which includes the openat2 fallback. The compatibility fix preserves
upstream path-containment checks while allowing the candidate jail to start on
Modal's gVisor backend. The four kernel tasks use the same shared installer.

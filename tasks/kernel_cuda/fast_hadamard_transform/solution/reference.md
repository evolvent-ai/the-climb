# Reference methods

Original task implementation by [Huan-ang Gao (@c7w)](https://github.com/c7w),
introduced in [PR #44](https://github.com/evolvent-ai/Hundred-Climbs/pull/44).
The operator and public workload are defined in the [instruction](../instruction.md)
and [fixed definition](../environment/definition.json).

| Reference | Implementation and source |
| --- | --- |
| L1 | [Dao-AILab fast-hadamard-transform, `e7706faf`](https://github.com/Dao-AILab/fast-hadamard-transform/tree/e7706faf8d1c3b9f241e36860640ad1dac644ede). The upstream CUDA kernels, dispatch, and fused normalization cover both dimension families. It is also the timing denominator, so its relative speedup is exactly 1.0. |
| L2 | [HadaCore, `2391954b`](https://github.com/meta-pytorch/applied-ai/tree/2391954b19988bd76cf3c2ea84c1ce74b68d568b) ported and tuned for NVIDIA B200 (`sm_100a`, [`hadacore-b200.patch`](../tests/anchors/hadacore-b200.patch)): XOR-swizzled 1-CTA/row BF16 tensor-core FWHT with B200 occupancy launch configs for `d >= 4096` and a clean factorized two-pass tensor-core `hadamard_transform_28N` path (`FWHT_N` + `H_28` MMA) for `7168/14336/28672` (`~2.08×` over Dao L1 on B200). |
| L3 | Antigravity (2026-12-07) SM100 Blackwell dual-engine CUDA kernel (`sm100_ops.cuh`, `decode_p1.cuh`, `decode_planes.cuh`, `rev_fht.cuh`, `kernel.cu`): (1) reversed-factorization `[MA, P, 256]` bulk engine using column-chunked `cp.async.cg.L2::256B` into zero-padding 8-way XOR-swizzled SMEM, Phase-A `ldmatrix.x4.trans` + 2-MMA `H_32`/`H_16`/`H_28` + `stmatrix.x4` in overflow-safe BF16, and Phase-B `transform256 + H_P` with 100%-coalesced 512-byte `STG.128` (`WB`/`L1::no_allocate`/`CS`) and exact power-of-2 scale baking (`D ∈ {4096, 16384}`); (2) selective zero-pre-sync 2-group per-warp pipelined forward engine; and (3) latency-hiding decode engines with division-free SWAR circulant `H_28` hidden behind cold HBM loads, folded 1-MMA `K=32` decode, `PWarps=2` 32-warp cooperative plane reduction, and 16-warp `ParallelM` Phase-2; destination-passing style (`~3.40×` over Dao L1 on B200). Lineage and digests are recorded in [L3 metadata](../tests/ladder/l3/meta.yaml). |

The Dockerfile builds the two upstream extensions for SM100 using the retained
[architecture/B200 patches and wrappers](../tests/anchors/README.md), and installs
their upstream license notices with the vendor packages. The candidate jail
exposes Dao for its denominator; HadaCore is available only to the trusted
reference leg. `/opt/task_infra` is root-owned (`go-rwx`) after installation.

Each rung's canonical packed source is under `L1/`, `L2/`, or `L3/`.
The grader's `tests/_solution/` copies serve its independent reference run.
`solve.sh` installs the packed L3 source into `/app` using `install_l3.py`.

Final verification measures the starter and all three references live on the
same B200. Ratios use each leg's co-measured Dao denominator with stock
FlashInfer-Bench timing: 10 warmups, 50 CUPTI iterations, three trials, and an
L2 flush before each call. The 2% tie band is relative to the anchor, and
`horizon_index` requires strict L3 clearance (`score >= l3 + tie_for(l3)`).
Reference ordering and horizon anomalies are diagnostics; candidate correctness
failures score zero. CUPTI timing measures kernel execution rather than
compilation or complete application wall time.

The [current ladder specification](../tests/ladder/spec.json) retains the signed
L4 value `4.529354` (with `horizon.gamma = 1.0`) and its traffic/arithmetic
model, measured launch floor, and assumptions. It is an optimistic dense-kernel
engineering horizon, not a bound over all possible transform implementations.
Runtime reads the fixed value.

Historical [signatures and measurements](https://github.com/evolvent-ai/Hundred-Climbs/tree/e582bfedc259a80b1e5535d1bafe123c399a43a3/tasks/kernel_cuda/fast_hadamard_transform/tests/ladder/artifacts),
the [2026-09-17 audit](https://github.com/evolvent-ai/Hundred-Climbs/tree/e582bfedc259a80b1e5535d1bafe123c399a43a3/tasks/kernel_cuda/fast_hadamard_transform/solution/quality_audit_2026_09_17),
and [earlier metadata](https://github.com/evolvent-ai/Hundred-Climbs/tree/e582bfedc259a80b1e5535d1bafe123c399a43a3/tasks/kernel_cuda/fast_hadamard_transform/solution/history)
retain their original bytes at that fixed Git revision. Current metadata links
directly to those immutable records. Historical replay uses the original task
layout at the recorded revision.

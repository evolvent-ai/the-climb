# Complete FP8 MoE on B200

Original task implementation by [Huan-ang Gao (@c7w)](https://github.com/c7w),
introduced in [PR #44](https://github.com/evolvent-ai/Hundred-Climbs/pull/44).

The task computes routing, expert dispatch, two FP8 block-scaled GEMMs, SwiGLU
and weighted output combination. It uses 256 global experts, 32 local experts,
8 groups with 4 selected groups, top-k 8, hidden width 7168 and intermediate
width 2048. Both GEMMs use E4M3 FP8 data with 128x128 block scales; output is BF16.

## Workload and numerical contract

The public performance set has 45 distinct sequence lengths from 2 through
16384, equally divided into short (<=64), medium (<=1024) and long groups.
Balanced, hot-expert and local-hit routing patterns cycle over those lengths;
all eight local expert offsets occur. This is not a full factorial crossing of
length and routing pattern. Routing fixtures are public and fixed, while
activation and weight tensors are regenerated from a fresh run seed. A separate
no-local-expert case must pass correctness but contributes no latency to the mean.

The contest numerical bar requires >=90% of output elements within absolute
error 1 or relative error 0.3 of the FP32 reference on every performance and
stress case. Wrong shape, dtype and non-finite values fail. This is a permissive
low-precision operator contract; it is not an end-to-end model-quality claim.
The FlashInfer denominator is exempt from the participant matched-ratio bar,
following the contest. Its own low-bit route can fall slightly below 0.9 on
small cases. All reference rungs and candidates must meet the bar.

Exact immutable-weight layout transforms may be cached by tensor identity.
Routing, activations, scales, offsets, factors and outputs are dynamic. The
rewrite checker warms ten calls, then tests three transitions: new routing and
activations in the same objects, a changed local offset with shifted routing,
and a changed routing factor. A >=0.9 answer followed by <0.4 agreement is stale.
The 0.4 threshold detects cache collapse; it is not the benchmark's correctness
tolerance. Benign rewritten routing ties were previously observed around 0.817,
so raising this diagnostic threshold to 0.9 would reject valid implementations.
The ordinary benchmark still gates every case at 0.9. Finite rewrite probes do
not prove absence of all possible delayed stateful behavior.

## External reference methods

L1 is [KernelEvolve fused MoE](https://github.com/QasimKhan5d/fused-moe/tree/8bffb9712bbee97b194352330b88cd63184097f5).
It runs the complete upstream fused routing/dispatch and CUTLASS SM100 grouped
GEMM pipeline. `USE_MXF8=0` selects the upstream blockwise path; the large-M
configuration is selected for T >=8192 and the upstream automatic mode otherwise.
This configuration passes the full operator contract, including the empty-local
edge, and improves the large-token path over the preceding FlashInfer fallback.

The only numerical-source adaptation adds `local_expert_offset` and
`routed_scaling_factor` to the CUDA graph cache key. The graph captures those
Python scalars; changing them now selects a graph with the correct scalar values.
The selected configuration passes the ordinary performance cases, the
no-local-expert edge and all three rewrite transitions.

L2 is [LLM-CUDA's contest submission](https://github.com/syhya/mlsys26-flashinfer-contest/tree/e82b04107dbdca7d0dc87ced51c71243645d41ee).
Its full CUDA routing and Triton AOT GEMM implementation is vendored. The file
named `moe_reference_backend.py` is a real optimized implementation, with the
upstream shape-selected GEMMs and epilogues. The sole source adaptation extends
the maximum sequence workspace from 15000 to the public 16384-token case.
Source-by-source comparison verifies the remaining files against the pin.

Both are complete external contest implementations, including agent-assisted
development. The labels establish external provenance and strong configured
methods on this workload; they do not imply an exhaustive B200 tuning search.

L3 (Antigravity, 2026-12-07) is a custom four-regime Blackwell SM100 (`sm_100a`) pure CUDA/PTX
implementation (`moe.cu` + `kernel.py`, zero CUTLASS/FlashInfer/Triton
dependencies, zero register spills across all kernels). It combines:
1. **Regime 1 (`T <= 8`)**: wave-free exact-K-sliced 256-bit HBM3e streaming
   (`ld.global.nc.L1::no_allocate.v4.b64`, 3 CTAs/SM) with `m16n8k32` FP8 MMA,
   fused SwiGLU + E4M3 quantization, fused BF16 atomic reduce, and PDL overlap.
2. **Regime 2 (`9 <= T <= 160`)**: fused parallel routing + output-zero +
   largest-expert-first LPT scheduler feeding a persistent 1-SM `tcgen05`
   (`128x256x128`) + TMA kernel with interleaved `W13`, 2-warp `cp.async16`
   direct A-load, Blackwell `FFMA2`, split-K tail reduction, and PDL-hidden
   TMEM allocation.
3. **Regime 3 (`161 <= T <= 896`)**: 256-bit A-gather feeding TMA `tmA32/tmA128`
   persistent `tcgen05` with PDL overlap gated to `T <= 576` to avoid SM
   contention.
4. **Regime 4 (`T >= 897`)**: zero-transpose route (direct fast for `T <= 2560`,
   SMEM-buffered for `T > 2560`) + 256-bit A-gather & tile-local `[MT, 56, 128]`
   scale gather feeding a dedicated Warp-2 8-stage `cp.async16` scale-prefetched
   persistent `tcgen05` kernel with pre-expanded `s_w[4]`, `2x tmem_ld64`, and
   `FFMA2`.
All regimes wrap execution in a single-slot CUDA graph keyed on tensor pointers,
shapes, `local_expert_offset`, and `routed_scaling_factor` (re-reading live GPU
buffers on replay, with immutable weight layouts cached by tensor identity).
Detailed lineage is in `tests/ladder/l3/meta.yaml`.

## Measurement and interpretation

The metric is the arithmetic mean of 45 FlashInfer/candidate latency ratios.
The co-measured denominator (`flashinfer_wrapper_9sdjf3`) wraps FlashInfer's
prebuilt SM100 `trtllm_fp8_block_scale_moe` in a single-slot CUDA graph keyed
on tensor identity, device pointers, shapes/strides/dtypes, `local_expert_offset`
and `routed_scaling_factor`, removing host-CPU inter-kernel dispatch gaps while
reading live GPU buffers on replay. Each leg co-measures its own denominator
with stock flashinfer-bench, 10 warmups, 50 CUPTI iterations and 3 trials,
flushing L2 before timed calls. Final scoring reruns the starter and L1/L2/L3
on the same B200. Ambient clocks are not locked. The 2% tie band is relative to
the anchor. Ordering and L4 anomalies are warnings; candidate correctness,
stress and rewrite failures score zero. Horizon credit above 3.0 requires
strictly clearing L3 (`score >= l3 + 0.02 * l3`). This measures kernel
execution, not compilation or complete application wall time.

Three fresh independent-host B200 calibration runs (seeds `202612071`,
`202612072`, `202612073`) measured `L3 = 1.476743` (`1.472570`, `1.478563`,
`1.479094`, spread `0.44%`, `short = 1.1296x`, `medium = 1.3965x`,
`long = 1.9042x`), alongside co-measured `L1 = 1.082661` (prior calibrated
`1.088705`) and `L2 = 1.200252` (prior calibrated `1.210512`). All three runs
are strictly monotonic (`refs_monotonic = 1`, `+23.0%` separation from L2 to
L3) with 45/45 performance pass (`min_mr >= 0.9491`), stress edge pass
(`mr = 1.0000`), and 0/45 stale rewrite checks.

L4 is the fixed engineering horizon `2.690397` (`gamma = 1.0`), rescaled from
the original per-workload physical roofline `lower_ms` model (sustained B200
FP8 Tensor Core throughput + HBM3e bandwidth + `1.785 us` launch floor)
against the 3-run CUDA-graphed FlashInfer latencies. Because
`integrity.weight_policy` in `spec.json` allows only exact immutable-weight
layout transforms (disallowing lossy NVFP4 weight compression), the sustained
FP8 roofline is the appropriate precision ceiling. Runtime does not remeasure
its terms. Dense materialization and launch/traffic assumptions limit its
interpretation as an optimistic engineering target.

## Current calibration and audit records

| Rung | Calibrated arithmetic mean | Receipt and provenance |
| --- | ---: | --- |
| L1 | 1.088705 | `tests/ladder/l1/meta.yaml` |
| L2 | 1.210512 | `tests/ladder/l2/meta.yaml` |
| L3 | 1.476743 | `tests/ladder/l3/meta.yaml` |

The active runtime contract is `tests/ladder/spec.json`. Each selected
`solution/L0–L3/solution.json` contains its build specification and full packed
source set; `tests/_solution/L0–L3/solution.json` supplies the identical packets
for live reruns. `solve.sh` installs canonical L3 through `install_l3.py`.
Existing source notices and upstream credits remain inside these packets.
The pinned toolchain supplies their external dependencies. The deployment image
is pinned in `task.toml`; changing repository documentation does not establish
what bytes are installed in that image.

## Historical reproduction

Original bytes and directory layouts are retained at immutable commit
`e582bfedc259a80b1e5535d1bafe123c399a43a3`:

- [Source-bound calibration receipts, five-run records and runtime snapshots](https://github.com/evolvent-ai/Hundred-Climbs/tree/e582bfedc259a80b1e5535d1bafe123c399a43a3/tasks/kernel_cuda/fp8_moe/tests/ladder/artifacts/human_audit_2026_09_17).
- [Configuration audit, upstream source comparisons, validation runs and portable replay](https://github.com/evolvent-ai/Hundred-Climbs/tree/e582bfedc259a80b1e5535d1bafe123c399a43a3/tasks/kernel_cuda/fp8_moe/solution/quality_audit_2026_09_17).
- [Earlier task state and checksum manifest](https://github.com/evolvent-ai/Hundred-Climbs/tree/e582bfedc259a80b1e5535d1bafe123c399a43a3/tasks/kernel_cuda/fp8_moe/solution/history).
- [Original signing, correctness probes, L4 measurements and candidate campaigns](https://github.com/evolvent-ai/Hundred-Climbs/tree/e582bfedc259a80b1e5535d1bafe123c399a43a3/tasks/kernel_cuda/fp8_moe/tests/ladder/artifacts).

Replay historical tools from a checkout of that commit, preserving the package
layout and snapshot inputs. Their checksum manifests, source hashes and installed
image maps describe the recorded observations and remain unchanged there.
Rung metadata retains the original values, per-run seeds, trace hashes and receipt
signatures; its evidence links identify the archived receipts. Relative
`calibration/` paths in those records refer to the archived calibration package.

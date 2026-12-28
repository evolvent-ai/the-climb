# FP8 MoE

Optimize the complete single-rank DeepSeek-V3/R1 MoE operator on one NVIDIA
B200: routing, local token dispatch, GEMM1, SwiGLU, GEMM2 and routing-weighted
accumulation. The machine provides 32 CPUs, 96 GiB RAM and 64 GiB storage.

Read `/app/definition.json` for the exact signature, tensor shapes, FP8 block
scales, routing, normalization and local-expert semantics. The operator uses
256 global and 32 local experts, top-8 routing, hidden width 7168 and
intermediate width 2048, and returns BF16 output. Preserve that contract.

Every performance and edge case must match the FP32 reference on at least
90% of output elements within `atol=1` or `rtol=0.3`. Shape, dtype, NaN/Inf
and required-workload failures score zero. Exact layout transforms of
immutable expert weights may be cached by tensor identity; routing logits/bias,
activations/scales, offsets, routing factors and outputs remain dynamic and
cannot be memoized across calls. Formal evaluation warms each performance
replay with ten calls, then checks in-place routing/activation rewrites,
changed local offsets with shifted routing, and changed routing factors.
Weights remain fixed. A transition is stale if the preceding answer matches
at least 90% of elements but the changed-input answer matches fewer than 40%;
any stale transition scores zero. The ordinary benchmark still requires 90%
on every performance and edge case. The FlashInfer denominator is exempt
from this participant matched-ratio gate.

Maximize the arithmetic mean of co-measured FlashInfer latency divided by
candidate latency over the 45 performance replays in `/app/devset`. The
no-local-expert edge is required for correctness and excluded from this mean.
All workloads are public, with fresh activation and weight operands each run.
Shape, length, histogram and offset specialization is allowed. Final reward
compares the metric with live references and a fixed engineering horizon.

Edit `/app/config.toml` and sources under `/app/solution/`; keep the definition
and fixed scripts unchanged. Read `/app/scripts/pack_solution.py` for build
settings and source limits. Return the output tensor, or enable
`destination_passing_style` and fill the output buffer supplied after the
inputs. Only immediate files in the selected source directory are packed;
include all dependencies there. Supported source extensions are `.py`, `.cu`,
`.cuh`, `.cpp`, `.c`, `.h`, `.hpp`, `.cc` and `.cxx`. Scoring restores fixed
files and regenerates `solution.json` from current sources and configuration.
Scoring uses a pinned interpreter in fresh offline environments
with no `/app`; development packages, prebuilt binaries and
warm caches are absent. Benchmark, rewrite and edge checks each build the
solution separately, with compilation charged to their wall time. From `/app`,
run `python scripts/run_dev.py` for local checks or
`python scripts/profile_dev.py --help` for profiling. The local full-suite
mean includes the correctness-only edge; the official performance mean does not.
`/app/scripts/run_dev.py` records the timing settings; its benchmark omits
the formal rewrite check. The co-measured FlashInfer denominator
(`flashinfer_wrapper_9sdjf3`) runs CUDA-graphed `trtllm_fp8_block_scale_moe`
with prebuilt SM100 kernels, eliminating host launch-gap overhead across
short and medium sequence lengths.

Candidate benchmark/rewrite share 2200 seconds; the edge has 1900 seconds,
and each benchmark call has an 1800-second timeout. At the end of the task, the
reference leg adds 2900 seconds, giving 7000 seconds across all legs.

## Feedback

`loop-test submit` runs the full candidate benchmark, rewrite check and edge case.
It returns aggregate validity and speedups; the feedback fields are documented
in `/app/scripts/run_dev.py`. Candidate failures return zeros without per-case
diagnostics. You have ten calls, each capped at 4200 seconds;
launched calls count even if failed or cancelled. Feedback uses research time.
Keep the original `loop-test submit` session alive to collect its result. Use
`loop-test --help` for progress and cancellation commands. When you finish the
task, the candidate protocol runs again with live references. This sets your score
without using a feedback call. Setup and cleanup count toward the 7,200-second
(2-hour) total, and the leg limits still apply.

`loop-test` reports caught evaluation failures as `ok:false`
with `evaluation_failed` or `evaluation_timeout` and no scores.
The attempt still counts; detailed evaluator diagnostics remain private.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.

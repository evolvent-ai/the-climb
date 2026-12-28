# Muon reference methods and evidence

Original task implementation by [Huan-ang Gao (@c7w)](https://github.com/c7w),
introduced in [PR #44](https://github.com/evolvent-ai/Hundred-Climbs/pull/44).
The current scientific contract is defined by the delivered `definition.json`
and `scripts/muon_quality.py`, with the fixed grid in `tests/prepare_dataset.py`.
The FP32 polar target precedes BF16 input rounding. All 189 cases are re-seeded
for each scored run; quality and timing use the same operands.

## Selected implementations

- L1 is [Turbo-Muon](https://huggingface.co/tboissin/newton_schulz_triton/tree/86a8da0a94f8633b5a3d6dbdc7367b8822770747):
  AOL preconditioning, four Newton–Schulz steps and fused Triton kernels in eager
  BF16. The packed source retains the upstream forward numerical definitions.
  Its paper, authors, source revision and MIT attribution are recorded in
  [the L1 metadata](../tests/ladder/l1/meta.yaml) and embedded source.
- L2 is [Dao-AILab Gram Newton-Schulz v0.1.6](https://github.com/Dao-AILab/gram-newton-schulz/tree/e45d0aca7083cb275c9a303220c05c4abecd9187):
  Polar Express coefficients, FP16 and the quack/CuTeDSL symmetric-GEMM backend,
  with `gram_newton_schulz_reset_iterations=[]`. The full upstream numerical
  definitions and coefficients are retained. See [the L2 metadata](../tests/ladder/l2/meta.yaml)
  and embedded MIT notices; Docker pins its quack and CUTLASS DSL dependencies.
- L3 is the spectrum-agnostic Blackwell SM100 reference synthesized by
  Antigravity on 2026-12-20 and described in [the L3 metadata](../tests/ladder/l3/meta.yaml).
  It dispatches strictly on matrix geometry (zero spectrum classifiers, zero
  low-rank shortcuts, zero cross-call input-value caching) and combines pure
  SM100 CUDA C++ kernels (compiled directly via `nvcc` + `ctypes`, no `ninja`
  dependency) with custom CuTeDSL SM100 kernels:
  - `k <= 1024`: Coupled Gram-space `[5, 5, 5]` Polar Express using FP32-acc
    Gram, FP16 cuBLAS SYRKs, and CUDA `b=16` block power-iteration norm.
  - `k == 2048`: Coupled Gram-space `[5, 5, 5]` Polar Express using custom
    SM100 `(128x128)` 1-SM FP16 symmetric GEMMs (`quack`) and fused CUDA
    BF16→FP8 + SM100 FP8 symmetric Gram on rectangular shapes (`l > k`).
  - `4096x14336 / 14336x4096`: Coupled Gram-space `[5, 5, 5]` Polar Express
    with vectorized CUDA BF16→FP8, SM100 FP8 symmetric initial Gram, fused-C
    SM100 FP16 symmetric GEMMs, and exact BF16 projection `O = F @ V`.
  - `4096x4096 / 8192x8192`: Four-stage `[5, 5, 5, 3]` PSD-completed NVFP4
    X-space Polar Express with analytical fixed global scales (zero per-stage
    amax), coalesced dual-orientation NVFP4 quantize/transpose with L2
    `atomicAdd` diagonal accumulation, lower-triangle symmetric `E`-prep,
    zero-transpose streaming `poly_quant_r_fast` with fused `s_inv` absorption,
    and a custom CuTeDSL SM100 NVFP4 `GemmDiagResSm100` epilogue eliminating
    the intermediate 134 MB `P` buffer.
  - Memo-safe zero-copy CUDA Graph capture/replay reading live `M` on every call.

### 2026-12-20 Live B200 L3 Recalibration (3 Independent Seeds)

Co-measured on NVIDIA B200 (SM100) under the unchanged 189-case `flashinfer-bench`
CUPTI protocol (`warmup_runs=10`, `iterations=50`, `num_trials=3`, L2 flush):

| Seed | L1 | L2 | L3 (new) | L3 square / tall / wide | `refs_monotonic` | `horizon_above_l3` | L3 worst `orth` / `polar_rel` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `2026121901` | `1.319787×` | `1.674217×` | `4.690995×` | `4.609×` / `4.929×` / `4.656×` | `1` | `1` | `0.5267` / `0.2441` (cold `149.2s`, `189/189`, `stale=0`) |
| `2026121902` | `1.315612×` | `1.668933×` | `4.632419×` | `4.572×` / `4.870×` / `4.547×` | `1` | `1` | `0.5175` / `0.2438` (`189/189`, `stale=0`) |
| `2026121903` | `1.326564×` | `1.669107×` | `4.690667×` | `4.641×` / `4.906×` / `4.599×` | `1` | `1` | `0.5212` / `0.2437` (`189/189`, `stale=0`) |
| **3-seed mean** | **`1.320654×`** | **`1.670753×`** | **`4.671360×`** | **`4.607×` / `4.902×` / `4.601×`** | **`3/3`** | **`3/3`** | **`<= 0.5267` / `<= 0.2441` (`1,512/1,512` evals, `0` stale)** |

Additional out-of-distribution stress check (independent Haar factors, `k - 8`
singular values spanning `[0.5, 1.0]` plus `8` small singular values at `0.05`
on `4096x4096` and `8192x8192`, 3 seeds + 10-warm-call same-pointer rewrites):
**6/6 passed** (`max orth = 0.4156 <= 0.58`, `max polar_rel = 0.2378 <= 0.32`).

Each `L1–L3/solution.json` contains the selected single `kernel.py` and build
specification. `solve.sh` always installs canonical L3 through `install_l3.py`;
the final verifier independently loads the mirrored `tests/_solution/L1–L3`
JSON and reruns all three references. Artifact/source hashes and original
calibration signatures remain in the corresponding metadata. The task uses
live reference measurements, rather than substituting the recorded scores.

The metric is the total-time ratio `sum(baseline_latency) / sum(candidate_latency)`
across all 189 cases (and within each of `square`, `tall`, and `wide`), where the
baseline is production `torch.compile`'d five-step quintic Newton–Schulz. Quality
requires every original and rewritten input across all three conditioning families
(Haar log-spaced `0.10` and `0.06`, plus structured non-Haar Walsh–Hadamard
equal-row-norm Zipf, capped-Zipf, and rank-5 spiked spectra) to pass both gates
(`orthogonality <= 0.58`, `polar_relative <= 0.32`).

L4 is the sustained NVIDIA B200 NVFP4 physical roofline `20.367020` (with
`gamma = 1.0`, consistent with SM100 NVFP4 Tensor Core execution and unified
with the FHT/MoE/DSA sustained hardware convention): for each case `(m, n)`
with `k = min(m, n)` and `L = max(m, n)`, it charges the minimum initial
symmetric Gram (`k^2 * L` FLOPs), two symmetric `k x k` inverse-sqrt GEMMs
(`6 * k^3` FLOPs), and final dense polar projection (`2 * k^2 * L` FLOPs) at
sustained B200 NVFP4 throughput (`6.0 PFLOPS`), bounded below by one BF16 input
read plus one BF16 output write at sustained HBM3e bandwidth (`6.5 TB/s`) and
the pinned `1.785 us` launch floor (`sum_i t_roofline = 29.2681 ms` vs the
2026-12-20 3-seed baseline sum mean `596.103 ms` -> `20.367020`, per-seed
`20.434 / 20.259 / 20.408`). Runtime does not remeasure its terms.

## Historical reproduction and image identities

Original bytes and directory layouts are retained at immutable commit
`e582bfedc259a80b1e5535d1bafe123c399a43a3`:

- [Source-bound calibration receipts, traces and portable replay](https://github.com/evolvent-ai/Hundred-Climbs/tree/e582bfedc259a80b1e5535d1bafe123c399a43a3/tasks/kernel_cuda/muon_orthogonalization/tests/ladder/artifacts/human_audit_2026_09_17).
- [Haar repair, coefficient-design programs and original L4 receipt](https://github.com/evolvent-ai/Hundred-Climbs/tree/e582bfedc259a80b1e5535d1bafe123c399a43a3/tasks/kernel_cuda/muon_orthogonalization/tests/ladder/artifacts/repair_2026_09_17).
- [Configuration audit and its image/run readbacks](https://github.com/evolvent-ai/Hundred-Climbs/tree/e582bfedc259a80b1e5535d1bafe123c399a43a3/tasks/kernel_cuda/muon_orthogonalization/solution/quality_audit_2026_09_17).
- [Earlier validation package](https://github.com/evolvent-ai/Hundred-Climbs/tree/e582bfedc259a80b1e5535d1bafe123c399a43a3/tasks/kernel_cuda/muon_orthogonalization/solution/validation_2026_09_17),
  whose source checks target its saved `92e0e0d8` revision and recorded image.
- [Pre-audit state](https://github.com/evolvent-ai/Hundred-Climbs/tree/e582bfedc259a80b1e5535d1bafe123c399a43a3/tasks/kernel_cuda/muon_orthogonalization/solution/history)
  and [retired formulations and earlier signed records](https://github.com/evolvent-ai/Hundred-Climbs/tree/e582bfedc259a80b1e5535d1bafe123c399a43a3/tasks/kernel_cuda/muon_orthogonalization/tests/ladder/artifacts).

Replay the historical tools from a checkout of that fixed commit, preserving
their package-relative layout and original snapshot inputs. Their checksum
manifests and recorded source/image identities describe those observations.
The pinned image is specified in `task.toml`; dated evidence packages record
the images used for those runs.

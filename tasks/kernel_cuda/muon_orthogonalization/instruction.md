# Muon Orthogonalization

Implement `muon_ns_orthogonalize_bf16` on one NVIDIA B200 with 16 CPUs and
64 GiB RAM. Given a finite, nonzero BF16 matrix, return a same-shaped BF16
approximation to its rectangular polar factor `U @ V.T`. The target is never
an input. Momentum, weight decay, parameter updates and distributed Muon are
outside this task.

Read `/app/definition.json` for the tensor and entrypoint contract and
`/app/scripts/muon_quality.py` for the generator and exact checks. Every case
must have semi-orthogonality spectral error at most `0.58` and relative
Frobenius distance to the target at most `0.32`. The Gram matrix is `O.T @ O`
for tall matrices and `O @ O.T` for wide ones. The target is the FP32 polar
factor before BF16 input rounding. Shape/dtype errors, non-finite outputs,
build/runtime failures or any failed quality or benchmark row invalidate the
submission.

Maximize total-time ratio `sum(baseline_latency) / sum(candidate_latency)` over
all 189 public cases in `/app/devset`, covering nine shapes, three non-trivial
conditioning families (Haar log-spaced floors `0.10` and `0.06`, plus structured
non-Haar Walsh–Hadamard equal-row-norm Zipf, capped-Zipf, and rank-5 spiked
spectra) and seven replicates. The same total-time ratio is reported within each
shape group (`square`, `tall`, `wide`). The baseline is BF16 five-step quintic
Newton–Schulz with Frobenius normalization, short-side Gram products and
`torch.compile`. Each scored run re-seeds all cases and uses the same operands
for quality and timing. Caching input-derived results or outputs across calls is
prohibited. After warm calls, quality checks rewrite the same input tensor and
require both quality gates again.

Edit `/app/solution/` and `/app/config.toml`; keep the definition and fixed
scripts unchanged. Read `/app/scripts/pack_solution.py` for build settings
and source limits, and `/app/scripts/run_dev.py` for local quality/timing
settings. Return `(O,)`, or fill the supplied output tensor when
`destination_passing_style` is enabled. Only files directly in the selected
source directory are packed; keep the entry, helpers and headers together
and use relative imports for Python/Triton siblings. Scoring repacks current
sources and config; an old `solution.json` is not the submission. Development
has a writable `/app/.venv`. Scoring uses `/opt/fib-venv`
in a cold offline environment with no `/app` or persistent writable state;
build from packed sources and installed scoring dependencies, since development
packages and caches are absent. From `/app`, run `python scripts/run_dev.py`;
the development scripts' `--help` lists subset and profiling options.
Compilation counts against evaluation time.

Candidate quality and timing have separate 600/2300-second limits;
reference quality and timing have 900/3200 seconds. Their sum is 7000 seconds;
operand staging and orchestration also consume the final verification budget.

## Feedback

`loop-test submit` runs all 189 candidate quality and timing checks, returning
aggregate validity and speedups. The feedback fields are documented in
`/app/scripts/run_dev.py`. Candidate failures return zeros without case-level
details. You have ten calls, each capped at 3000 seconds; launched
calls count even if failed or cancelled. Feedback uses research time. Keep the
original `loop-test submit` session open to collect the result. Use `loop-test
--help` for progress and cancellation. After you finish, the checks run again with
the three live references and your result is scored against the fixed horizon.
This run has a 7,200-second (2-hour) total limit, including setup and cleanup. The
leg limits still apply. This run does not use a feedback call.

`loop-test` reports caught evaluation failures as `ok:false`
with `evaluation_failed` or `evaluation_timeout` and no scores.
The attempt still counts; detailed evaluator diagnostics remain private.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.

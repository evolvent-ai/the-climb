# Fast Hadamard Transform

Implement `fht_online_rotation_bf16` on one NVIDIA B200 with 16 CPUs and
64 GiB RAM. Map a contiguous BF16 tensor `x[num_tokens, d]` to the same shape
and dtype:

```text
y = x H_d / sqrt(d)
d ∈ {4096, 8192, 16384, 32768, 7168, 14336, 28672}
```

Read `/app/definition.json` for the exact tensor and transform contract,
including the orientation and order of the Dao `had_28_will` factor. That
factor is orthogonal but not symmetric; applying the forward transform twice
is not an inverse test.

Every output element must match the FP32-accumulate reference with
`atol=0.05, rtol=0.01`. The public `/app/scripts/fht_checks.py` also requires
bitwise repeatability, row L2 relative change at most `0.01`, and relative
Frobenius change at most `0.02` in the first four rows' Gram matrix. Every
workload must pass. Each call must use its current input: input-derived values
and outputs cannot be cached across calls. Input-independent constants,
compiled modules, dispatch choices and public-shape specialization are allowed.

Maximize the arithmetic mean of co-measured Dao fast-hadamard-transform
latency divided by candidate latency over all 88 public records in
`/app/devset`, with equal weight per record and fresh operands. There is no
held-out split. Timing uses CUPTI kernel time with L2 flushes and unlocked
GPU clocks.

Edit `/app/config.toml` and sources under `/app/solution/`; keep the definition
and fixed scripts unchanged. Read `/app/scripts/pack_solution.py` for build
settings and source limits, and `/app/scripts/run_dev.py` for local checks
and timing settings. The starter returns `(y,)`; destination-passing builds
fill the supplied output tensor. Only files directly in the selected source
directory are packed: keep the entry file, helpers and headers together, use
`<filename>::<symbol>`, and use relative imports for Python/Triton siblings.
Scoring restores fixed files and repacks current sources; an old `solution.json`
cannot replace them. Scoring uses the pinned
interpreter in a fresh offline environment with no `/app` or persistent writable
state; include required sources because development packages and caches are
absent. Run `python scripts/run_dev.py` from `/app`; its FP32-starter speedup
is not the scored Dao speedup. Use the development scripts' `--help` for
options and `--backend torch` when profiling list-returning solutions.

Candidate timing and correctness checks share 2300 seconds; the final
candidate/reference inference legs share 7000 seconds.

## Feedback

`loop-test submit` rebuilds the packed sources and runs all 88 candidate records
and correctness checks, returning aggregate validity and speedups. The feedback
fields are documented in `/app/scripts/run_dev.py`. Candidate failures return
zeros without per-case details. You have ten calls,
each capped at 2400 seconds; launched calls count even if failed or cancelled.
Feedback uses research time. When you finish, the kernel is checked again and
scored against live references within a 7,200-second (2-hour) total wall,
including setup and cleanup; the leg limits also apply within that total.
It does not spend a feedback call. Keep the original submit session alive to
collect its result; use `loop-test --help` for progress and cancellation commands.

`loop-test` reports caught evaluation failures as `ok:false`
with `evaluation_failed` or `evaluation_timeout` and no scores.
The attempt still counts; detailed evaluator diagnostics remain private.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.

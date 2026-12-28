# Sparse Paged Attention

Optimize DeepSeek-V3.2 sparse paged attention on one NVIDIA B200 with 16 CPUs
and 64 GiB memory. Implement `dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64`;
read `/app/definition.json` for the exact signature, shapes, dtypes, padding
and base-2 log-sum-exp contract.

For each token and query head, gather the rows `Kc` and `Kp` selected by
`sparse_indices` from the paged compressed key/value and positional-key caches.
Compute `scores = sm_scale * (q_nope @ Kc.T + q_pe @ Kp.T)` and
`output = softmax(scores) @ Kc`: compressed keys also supply the values.

Every workload must pass with `atol=1e-2, rtol=1e-2`. A return-style solution
may return `(output,)` or `(output, lse)`; only returned outputs are checked.
A destination-passing solution receives both buffers and must produce both.
Candidate compile, execution, shape, dtype, non-finite or numerical failures
score zero. Every call must use its current tensors and scale; shape-based
specialization is allowed, but input-derived values and outputs cannot persist
across calls. Formal evaluation warms the solution, rewrites query/cache/index
tensors in place, changes `sm_scale` and checks the new answers.

Maximize the arithmetic mean of the 23 per-workload speedups over the
co-measured FlashInfer baseline. Note that the co-measured baseline concatenates
`ckv_cache` and `kpe_cache` (`torch.cat(..., dim=-1)`, ~624 MB) on every call,
which accounts for roughly 79% of its latency — eliminating that copy alone
already yields ~5×, so competitive sparse attention kernels achieve substantially
higher speedups over the baseline. All replays in `/app/devset` are public and
fixed; every scored run uses the complete set with fresh query/cache operands
and a fresh run seed. There is no held-out set.

Edit `/app/solution/<source_dir>/` and the `[build]` section of
`/app/config.toml`; keep the definition, fixed scripts and baseline unchanged.
Read `/app/scripts/pack_solution.py` for build settings and source limits,
and `/app/scripts/run_dev.py` for local timing settings. Only immediate files
in the selected source directory are packed; keep the entry, helpers and
headers together, use `<filename>::<symbol>`, and use relative imports for
Python/Triton siblings. The grader restores fixed files and repacks current
sources and configuration; editing `solution.json` cannot replace them.
Development has a writable venv. Scoring uses the pinned
grader interpreter in a fresh offline environment with no `/app`, development
packages, prebuilt binaries or warm caches; vendor required source dependencies
into the packed directory. An untouched starter scores zero at final evaluation.
From `/app`, run `python scripts/run_dev.py` for local checks; the development
scripts' `--help` lists subset and profiling options. For output-only or
list-returning solutions, profile with `--backend torch`; the pinned NCU
backend requires `(output, lse)` or destination-passing outputs.

Candidate timing and rewrite checks share 2900 seconds; final candidate and
live-reference work shares 7000 seconds. A trusted numerical failure may
retry once with a fresh seed within the same budgets.

## Feedback

`loop-test submit` runs the full candidate benchmark and rewrite checks,
returning aggregate validity and speedups. The feedback fields are documented
in `/app/scripts/run_dev.py`. Candidate failures return zeros without
per-workload diagnostics; trusted benchmark failures may
return an error instead. You have ten calls, each capped at 3000 seconds;
launched calls count even if failed or cancelled. Feedback uses research time.
Keep the original `loop-test submit` session open to collect the result. Use
`loop-test --help` for progress and cancellation. After you finish, the checks run
again with live references for scoring. This run has a 7,200-second (2-hour) total
limit, including setup and cleanup. The shared candidate and reference budgets
above still apply. This run does not use a feedback call.

`loop-test` reports caught evaluation failures as `ok:false`
with `evaluation_failed` or `evaluation_timeout` and no scores.
The attempt still counts; detailed evaluator diagnostics remain private.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.

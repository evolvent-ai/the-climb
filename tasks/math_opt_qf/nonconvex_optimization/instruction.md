# Nonconvex Optimization

Develop a first-order optimizer for shifted, rotated, nonlinearly warped, and
ill-conditioned smooth nonconvex functions on `[-5,5]^n` spanning three diverse
families (`transformed_rosenbrock`, `transformed_quartic_valley`, and
`transformed_levy_like`) with unknown nonzero optimal value offsets `f*`. Your
optimizer sees bounds, a query budget, an independent seed, and objective values
and gradients from the oracle. The realized transformations, family assignments,
optimal value offsets, and source seeds remain hidden.

Edit `/app/optimizer.py`, `/app/config.yaml`, and helper modules under `/app`.
The fixed `interface.py`,
`evaluate.py`, `landscapes.py`, `numpy_policy.py` and `problem_description.txt`
are restored before scoring. Read `/app/interface.py` and
`/app/problem_description.txt` for the optimizer API and query accounting.
Return a finite length-`n` vector within the supplied bounds. `optimizer.py` and
`config.yaml` must be regular files of at most 256,000 and 200,000 bytes;
the configuration must be a YAML mapping.

Feedback and final normally rerun current source with `/app/.venv`. Prepare
dependencies there beforehand; scoring is offline, installs no packages, and
makes source and the venv read-only. Use `/tmp` for temporary writes.

Each submission attempts to snapshot top-level `/app/*.py`, `config.yaml`,
`tnc_config.yaml`, and optional `/app/l3/` and `/app/tnc_native/` directories.
If required files are missing, non-regular or oversized, or `optimizer.py`
cannot compile, only the newest available captured snapshot is tried. It must
pass the same source checks; older snapshots are not tried. Recovery runs in a
temporary working directory with the original `/app/.venv`; snapshots do not
preserve dependencies.

The fixed private panel has 36 cases across 18 equally weighted cells: dimensions
640/2,560/10,240, nominal axis ratios 100/10,000, and asymmetry beta 0/0.2/0.5,
with two realizations per cell distributed evenly across the three smooth
nonconvex families (12 cases per family) and variable orthogonal block widths in
`{24, 32, 40, 48}`. `/app/data` contains 36 independent development cases. Read
`/app/problem_description.txt` for the distribution and normalization, and
`/app/landscapes.py` for the public generator. Official query budgets are
dimension-matched: 6,000 queries at dimension 640, 4,000 at 2,560, and 2,500 at
10,240, with wall caps of 60/120/210 seconds by increasing dimension. Returning
early is allowed.

Maximize target-hitting AUC. The first query `q_t` reaching a normalized-regret
target contributes `(B-q_t+1)/B`, where `B` is the query budget; unreached targets
contribute zero. Average over the 13 targets `1e0, 1e-1, ..., 1e-12`, then within
each cell and equally across cells. Higher is better. Candidate crashes, invalid
output, no valid query, and per-case timeouts score zero for that case; completed
cases retain credit. Missing cases, unrecovered source failures, input integrity
failures, broken harnesses, trusted-oracle errors, and complete-evaluation timeouts
invalidate the whole evaluation. Candidate-reported measurements are ignored.

For a public run (graded candidate processes run single-threaded BLAS):

```bash
OPENBLAS_NUM_THREADS=1 python /app/evaluate.py /app/data/rosenbrock_d640_c2_a2_01_d640.json
```

Development has 16 CPUs. Each candidate evaluation receives four CPUs and an
8 GiB soft and hard virtual address-space limit. Final evaluation compares the
candidate against precomputed signed reference anchors measured on the same
blind final panel and hardware contract. Stop background numerical jobs before
timing-sensitive feedback; agent processes are cleaned up before final
verification.

## Feedback

`loop-test submit` runs the complete evaluation on a disjoint frozen feedback
panel with the same 18-cell structure, budgets, checks and metric as final
verification, returning aggregate `optimization`. Final verification runs on a
separate blind private final panel derived from a distinct root so feedback
never queries final. You have ten calls, each capped at 5,340 seconds with a
5,100-second evaluation budget; launched calls count even if failed, timed out
or cancelled. Feedback uses research time; collect the result in the original
live session. Keep `loop-test submit` alive with a sufficient tool timeout
(`loop-test status` cannot replay lost stdout), and leave submitted files in
`/app` unchanged until `submit` returns so case scores reflect a single revision. Final verification separately reruns the candidate, compares
precomputed signed reference anchors and sets the score within a 7,200-second
(2-hour) total wall, including setup and cleanup. The evaluation and per-case
limits also apply within that total. This run does not use a feedback call.
Use `loop-test --help` for other operations.

Evaluator exceptions or missing/nonfinite aggregate metrics return
`{"ok":false,"error":"evaluation_failed"}` with no scores and a nonzero exit;
a typed evaluator deadline returns `evaluation_timeout`. These calls still count.
Completed scientific zero scores and the declared candidate penalties remain
numeric feedback.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.

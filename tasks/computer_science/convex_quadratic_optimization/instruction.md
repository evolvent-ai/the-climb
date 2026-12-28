# Convex Quadratic Optimization

Develop `/app/solver.py` to solve convex quadratic programs with convex quadratic
inequalities and box bounds. `/app/problem.py` defines the public case schema
and arithmetic; `/app/problem_description.txt` describes all eight instance
profiles, coefficient representations and scoring equations. `/app/data`
contains two development cases per profile.

The fixed interface loads a case and editable `/app/config.yaml`, then calls:

```python
def solve(case: dict, time_limit_s: float, seed: int,
          config: dict, report_checkpoint) -> numpy.ndarray:
    ...
```

Return a finite vector of shape `(case["dimension"],)`. You may call
`report_checkpoint(x)` at most 12 times with vectors of the same shape; the
return value is an additional final checkpoint. Progress earns credit only
when the parent receives a complete vector. Malformed output or excess
checkpoint calls invalidate the run. Any numerical solver is permitted.

Each case has a **120-second process wall cap** on one H100 80GB, eight CPU
cores and 32 GiB host memory. Case loading and coefficient reconstruction run
before importing `solver.py`; the parent timestamps checkpoints relative to the
post-load ready marker, so solver imports, GPU transfers, optimization and
serialization count toward the scored clock while the 120-second process cap
remains a hard guardrail. `time_limit_s` is the remaining wall budget on entry
to `solve`. Returning early is allowed; a crash, non-finite output or timeout
gives that case zero credit.

The grader recomputes objective, constraint and box errors in float64 against
private KKT certificates. It rewards the time at which each of ten logarithmic
quality targets is first attained: target `k` contributes
`max(0, 1 - first_hit_time_k / 120)`, or zero if missed. Their mean is the case
score. Four cases per profile make 32 private cases, aggregated as
`0.8 * mean(profile_scores) + 0.2 * min(profile_scores)`. The public contract
explains the certified `1e-14` floor and the target mapping. Certificate-derived
quantities remain grader-private.

Run a development case with:

```bash
python /app/evaluate.py --instance /app/data/qcqp_j_b_01.npz --time-limit 120
```

It reports objective and feasibility diagnostics, without the private official
score. `loop-test submit` runs the complete frozen 32-case feedback evaluation
and returns `{"scores":{"qcqp_quality":...}}`. When you finish, final
verification runs a separate frozen 32-case final panel derived from a distinct
fixed phase root (same eight profiles, four cases per profile, checks and
metric), then applies the signed ladder.
The scientific evaluation budget is **5,100 seconds** inside a **5,340-second**
feedback call cap. Final verification has a **7,200-second (2-hour) total wall**,
including setup, evaluation, checks and cleanup; the scientific and per-case
limits also apply within that total. Trusted source, manifest, certificate or
signature failures and total-budget exhaustion invalidate the evaluation.
There are **10 submissions**; failed and cancelled
calls count. `loop-test status` and `loop-test cancel` are free. `loop-test submit`
returns its result only to the submitting client: keep the client alive with a
`>= 7200s` tool timeout and redirect stdout to a unique log file, because `status`
cannot replay a lost result.

Evaluator exceptions or missing/nonfinite aggregate metrics return
`{"ok":false,"error":"evaluation_failed"}` with no scores and a nonzero exit;
a typed evaluator deadline returns `evaluation_timeout`. These calls still count.
Completed scientific zero scores and the declared candidate penalties remain
numeric feedback.

You may edit `solver.py`, `config.yaml`, and add helper modules under `/app`.
`loop-test` and the submitted solver use a separate environment from `/app/.venv`.
Each scored process runs offline in a read-only,
unprivileged environment with only its own compact case visible. Fixed interface,
evaluation and problem files are restored before scoring.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.

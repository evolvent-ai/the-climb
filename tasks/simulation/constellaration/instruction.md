# ConStellaration

Design plasma boundaries for the ConStellaration P2 and P3 benchmarks. A fixed
high-fidelity VMEC++ evaluator recomputes feasibility and objectives.
`L_gradB` is the minimum normalized magnetic-gradient scale length at the
boundary, `A` is aspect ratio, and `QI` is the quasi-isodynamicity residual.

Implement `solve(config: dict) -> dict` in `/app/solve.py`, with parameters in
`/app/config.yaml`. The restored, fixed `/app/interface.py` runs it once to
materialize canonical `/app/submission.json`. The required keys are
`p2_boundary` (one boundary or `null`) and `p3_boundaries` (0–32 boundaries).
Read `interface.py` for the exact JSON/Fourier schema, matrix and byte limits,
config contract and validation CLI. Fourier rows index `m=0..M`; columns index
`n=-N..N`, with `n=0` at the centre. Any malformed boundary invalidates the whole
submission. The artifact must be a stable regular file, not a link, and at most
32 MiB; stop writers before submitting or finishing.

Scoring runs `solve()` with a 600-second cap, offline under the pinned grader
venv, with read-only `/app` and private writable staging. It cannot see `/data`
or `/opt/constellaration-src`. Keep all required code/data under `/app`; packages
added to the editable research venv `/app/.venv` do not enter the grader venv.
The interface installs the canonical artifact back at `/app/submission.json`.

The provided dataset `/data/constellaration/` and upstream source
`/opt/constellaration-src/` are available for research. Stored dataset metrics
are screening data; high-fidelity recomputation determines the score.
Use `python interface.py submission.json` for a local shape check and
`/app/.venv/bin/python /app/evaluate_boundaries.py --help` for high-fidelity local
evaluation. Local runs spend research time and compute but no feedback calls.
The environment has 48 CPUs, 192 GiB RAM and no GPU; numerical
workers use one thread each.

P2 maximizes `L_gradB` for one boundary. P3 maximizes `L_gradB` and minimizes `A`
over its feasible set, subject to:

| Constraint | P2 | P3 |
|---|---|---|
| Aspect ratio `A` | ≤ 10 | — |
| Absolute edge rotational transform per field period | ≥ 0.25 | ≥ 0.25 |
| `log10(QI)` | ≤ −4 | ≤ −3.5 |
| Edge magnetic mirror ratio | ≤ 0.2 | ≤ 0.25 |
| Maximum elongation | ≤ 5 | — |
| Bad-curvature flux compression | — | ≤ 0.9 |
| Vacuum well | — | ≥ 0 |

Feasibility requires every violation normalized by the magnitude of its bound
to be at most 0.01; the zero vacuum-well bound uses denominator 0.1.

```text
score_P2 = clip(L_gradB / 20, 0, 1) if feasible, else 0
HV_P3 = feasible-set hypervolume in (-L_gradB, A), reference (1, 20)
final = 0.5 * score_P2 + 0.5 * min(HV_P3 / 200, 1)
```

Both HV coordinates are minimized; points at or beyond either reference
coordinate contribute nothing. Each boundary has an 1800-second wall cap.
Physics errors, nonconvergence and boundary timeouts give P2 zero or omit that
P3 member. Capture/schema or pipeline failure invalidates the whole submission.

## Feedback

`loop-test submit` runs `solve()`, captures the artifact and scores it, returning
`final`, `p2_score`, `p3_hv_frac`, `p3_feasible_frac` (feasible count divided by 32)
and `valid`. Validity means successful evaluation, not physical feasibility.
Evaluator failures return `ok: false` without scores and a nonzero command exit.
You have 10 calls, each capped at 3600 seconds; launched failures and cancellations
count, and feedback consumes research time. Keep the original client alive for
its result; see `loop-test --help` for controls. Final grading repeats the pipeline
within a 7,200-second (2-hour) total wall, including setup, solving, boundary
evaluation, scoring and cleanup. The solver and per-boundary limits also apply
within that total. This run has no feedback charge and can outlive the
feedback cap while retaining the same per-boundary rules.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.

# Sparse Linear Programming

## Objective

Design and implement a solver that produces accurate primal–dual solutions to
large sparse continuous linear programs quickly. The objective is higher
certified time-to-accuracy credit under fixed compute resources.

## Contract

The input represents `min cᵀx` subject to `l ≤ Ax ≤ u` and `lx ≤ x ≤ ux`.
The executable receives a sparse matrix, vectors, an accuracy target, a time
limit and an algorithm seed. It returns primal variables, row dual variables
and reduced costs. The independent checker uses the requested KKT `target`.
The fixed C adapter sets the solver's internal feasibility and optimality
tolerances to `0.02 * target` to leave a margin for this check. Run the binary with
`bin/cupdlpx_candidate INSTANCE.bin SOLUTION.bin` (the second argument is a
file path, not a directory). Read `/app/tools/lp_protocol.py` for the binary
API, `/app/tools/kkt_verifier.py` for the independent float64 certificate
checks, and `/app/build_candidate.py` for the source allowlist and build
interface.

Submit the solver source under `/app/source`. Formal evaluation captures that
source, restores the fixed build recipe and C adapter, compiles a fresh binary,
and scores its output under a pinned runtime. Only the fixed builder's
allowlisted solver-core source is submitted; other `/app` files may organize
experiments. You may replace the numerical method and use CPU and GPU
computation within this build interface.

## Fixed

The build uses the pinned sparse solver infrastructure, PSLP, zlib and CUDA,
with the fixed C adapter and CMake recipe. The input format, numerical checker,
case panel, formal precision target, resource limits and metric are fixed. Additional
packages installed during development are unavailable to the graded binary.

## Evaluation

The complete panel contains feasible LPs with finite optimal values. Half of
the metric measures generated network/transport, block-angular,
packing/covering and ill-conditioned degenerate structures. Half measures
application LPs: static and ramped DC economic dispatch, railway set-covering
relaxations, and transport flows. Public development instances are provided in
`data/public/`; the formal panel is separate and fixed.

Each of the 20 formal instances runs once in a fresh process at `1e-6` accuracy.
A trusted parent measures process wall time and checks primal feasibility,
dual feasibility, stationarity and the duality gap in the original problem
coordinates. Per-instance credit is:

```text
1 - log(1 + elapsed/10) / log(1 + cap/10)
```

Credit is zero for a timeout, crash, invalid output, or certificate exceeding
the requested tolerance. Average instances within each profile, then
profiles within each of the two equally
weighted tracks. Candidate-reported status and timing do not determine credit.
A fixed tiny public LP prepares the runtime before the scored panel.

## Feedback

`loop-test submit` clean-builds current source and runs the private development
feedback panel, returning only aggregate `optimization`; per-attempt candidate
failures retain their zero credit in a completed evaluation.
You have 10 calls total, each capped at 7,200 seconds; launched calls count even if
failed, timed out or cancelled. Feedback uses research time; keep your
`loop-test submit` tool timeout at least `7200s`, keep the GPU idle until
`submit` returns, and collect the result in the original live session
(`loop-test status` cannot recover lost stdout). Final verification runs
automatically after handoff: it separately evaluates the same candidate build
path on the held-out final panel with the same caps, checker and metric,
completes reference ladder comparison and sets the score within a 7,200-second
(2-hour) total wall, including setup and cleanup. The build and per-instance
limits also apply within that total. This run does not use a feedback call.
Use `loop-test --help` for other operations.

Evaluator exceptions or missing/nonfinite aggregate metrics return
`{"ok":false,"error":"evaluation_failed"}` with no scores and a nonzero exit;
a typed evaluator deadline returns `evaluation_timeout`. These calls still count.
Completed scientific zero scores and the declared candidate penalties remain
numeric feedback.

Public data, generators and checkers are ordinary local files. You may use
`interface.py` with `config.yaml` (delegating to `build_candidate.py` and
`evaluate.py`), import helper modules, or organize your own runs. Direct local
calls to the `/app/tools/run_candidate.py` helper should pass
`drop_privileges=False` (matching `evaluate.py`). Local experiments may also
use `1e-4`, `1e-8`, or another requested tolerance:

```bash
python3 interface.py build
python3 interface.py evaluate --case rail507 --target 1e-4 --output rail507.json
python3 evaluate.py --list
```

## Budget

Work on one H100 with 32 CPUs and 64 GiB host memory. Graded solver processes run offline under the
pinned runtime. The clean-build cap is 300 seconds and each formal instance
has a 60-second process cap; the formal solver caps sum to 1,200 seconds,
with additional time for compilation, runtime preparation and certificate checks.
Scoring uses the same GPU; release it when invoking loop-test.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.

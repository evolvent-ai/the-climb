# Covariate-Shift Conditional Independence Testing

Develop a test of target-population conditional independence, `X ⟂ Y | Z`, with good power and calibrated primitive p-values. This scientific Level 2 task uses continuous variables, bounded source-to-target tilt of `P(Z)` with density ratio in `[0.45, 1.55]`, invariant `P(X|Z)`, and one declared approximately correct nonlinear model-X route. The installed `/app/problem_description.txt` describes the input and scientific scope.

Edit `/app/candidate.py`, the JSON configuration in `/app/config.yaml`, and
additional helpers. Read `/app/interface.py` for the callable API,
`/app/contract.py` for input/output checks, and `/app/conditional_generator.py`
for the metered-generator API. `candidate.py` must be a regular, non-symlink
Python file of at most 2,000,000 bytes. The fixed `interface.py`,
`conditional_generator.py`, `contract.py`, `evaluate.py`, `simulator.py`,
`metrics.py` and `problem_description.txt` are restored before scoring. Each case
has a bounded generator budget, and exceeding it invalidates that case.

Scoring normally runs your source at its original `/app` path and working directory with the prepared `/app/.venv`. Install additional dependencies there during research; scored execution is offline and does not install packages. Source and environment are read-only during scoring; write temporary files under `/tmp`. Every case starts a fresh candidate process, and writable scratch is cleared between cases. Do not rely on state surviving between cases.

If final source preparation fails, verification tries only the newest available `loop-test` submit-time snapshot of top-level `*.py` and `config.yaml` from `/app`. The snapshot must prepare successfully and runs in a temporary working directory using the original `/app/.venv`.

For deterministic public diagnostics, run
`/app/.venv/bin/python /app/evaluate.py --reps 16`.

Final verification independently evaluates your source on the fixed 11,280-case panel, using the strict 204-entry simultaneous validity contract. Every candidate case must return a valid result; errors, missing outputs, or timeout make the metric and final reward zero. Quality is pure gated utility (`metric = utility` after the validity, completeness, and nondegeneracy gates); supplied generator calls and wall time remain enforced budgets and diagnostics. Higher is better; the reward compares this metric with precomputed signed baseline/L1–L3 anchors and the theoretical horizon. The installed `metrics.py` defines the formula and gates.

The environment has 4 CPUs, 16 GiB RAM, and no GPU. Formal execution uses four independent case shards with a 5,400-second limit per method. Final verification has a 7,200-second (2-hour) total wall for setup, scoring, and cleanup.

## Feedback

`loop-test submit` evaluates current source on fresh hidden simulations with
simultaneous finite-count validity checks defined in `/app/metrics.py`, returning
coarse `official`, `validity` and `power`. You have
ten calls, each capped at 420 seconds with a 300-second runner limit; launched
calls count even if failed, timed out or cancelled. Feedback uses research time;
collect the result in the original live session. After you finish, your source is
evaluated independently against the precomputed signed reference anchors within
7,200 seconds. This run does not use a feedback call. Use `loop-test --help` for
other operations.

Evaluator exceptions or missing/nonfinite aggregate metrics return
`{"ok":false,"error":"evaluation_failed"}` with no scores and a nonzero exit;
a typed evaluator deadline returns `evaluation_timeout`. These calls still count.
Completed scientific zero scores and the declared candidate penalties remain
numeric feedback.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.

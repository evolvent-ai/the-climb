# Model-X Conditional Randomization Test

Develop a powerful, calibrated conditional-independence test. Edit
`/app/candidate.py`, the JSON configuration in `/app/config.yaml`, and helpers;
fixed public files are restored before scoring. Read `/app/interface.py` for the
callable API, source and generator limits, and execution contract, and
`/app/contract.py` for input/output validation.

Each case gives independent source and target samples of continuous scalar `X`, continuous scalar `Y`, and continuous `Z`. Source and target have the same population distribution. The target hypothesis is `H0: X is independent of Y conditional on Z`.

The conditional law `P(X|Z)` is known through the exact model-X service and
the public `instance["known_model_x"]` parameters (`ax` and `nonlinear`). You
may use them to sample locally from the law defined in
`/app/conditional_generator.py`. The generator quota counts service-returned
scalars; each consumes one unit, and exceeding the quota invalidates the case.
Local sampling is subject to the wall-time limit. A standard finite Monte Carlo
conditional-randomization p-value must use `(1 + exceedances)/(1 + draws)`
for both service and local draws.

This scientific Level 1 task excludes covariate shift, mixed/discrete variables, learned-generator
misspecification, route uncertainty, and double robustness.

Final quality scores valid, complete methods by power:
`metric = utility = (0.55 * mean_power + 0.30 * worst_decile_power) / 0.85`,
after strict validity and nondegeneracy gates (KS calibration, service calls,
and generator efficiency are reported as diagnostics). Null and alternative
pairs share the same conditional outcome law `P(Y|Z)`, and alternatives span
full and one-third signal-strength bands. Every case must return a valid result;
execution errors, missing outputs or timeout make the final reward zero.
`/app/metrics.py` defines the formula and gates. Final verification uses the
fixed 11,280-case private panel and strict 204-entry validity contract and
compares precomputed signed baseline/L1–L3 anchors with the theoretical horizon.

The environment has four CPUs, 16 GiB RAM and no GPU. Run local public checks
with `.venv/bin/python evaluate.py`. Formal execution uses
four independent case shards and a 5,400-second limit per method. Prepare
dependencies in `/app/.venv` before scoring; scored execution is offline and
does not install packages. Source and the venv are read-only; use `/tmp` for
temporary writes. Cases start fresh processes with no persistent state.

## Feedback

`loop-test submit` evaluates current source on fresh hidden model-X simulations
with simultaneous finite-count validity checks defined in `/app/metrics.py`,
returning coarse `official`, `validity` and `power`. You have ten calls, each
capped at 420 seconds with a 300-second runner
limit; launched calls count even if failed, timed out or cancelled. Feedback uses
research time; collect the result in the original live session. Final verification
separately uses the fixed private panel, strict validity, and precomputed
signed references within a 7,200-second (2-hour) total wall, including
setup and cleanup. The per-method limits also apply within that total.
This run does not use a feedback call. Use `loop-test --help` for
other operations.

Evaluator exceptions or missing/nonfinite aggregate metrics return
`{"ok":false,"error":"evaluation_failed"}` with no scores and a nonzero exit;
a typed evaluator deadline returns `evaluation_timeout`. These calls still count.
Completed scientific zero scores and the declared candidate penalties remain
numeric feedback.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.

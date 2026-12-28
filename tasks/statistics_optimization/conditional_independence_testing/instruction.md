# Conditional Independence Testing

Implement a powerful test of `X ⟂ Y | Z` in the target population. Each case supplies source and target observations with continuous or binary X and Y, and a mixture of continuous, ordinal and binary covariates Z. Return a finite p-value in `[0, 1]`.

The scientific objective is high power while controlling false rejections across the disclosed simulation family. The generator in `/app/simulator.py` is public. Its structural coefficients, observations, truth labels and random seeds for official evaluation are private. You may use the disclosed family to design your method.

## Observations and generator

Implement the test in `/app/candidate.py`. Read `/app/interface.py` for the callable entrypoint, `/app/contract.py` for input/output validation, and `/app/conditional_generator.py` for the metered-generator API. The installed `/app/problem_description.txt` also specifies the complete input fields and call signature. Each population has 180–280 observations and 4–32 covariates.

Within a case, source and target have the same conditional structural equations for X and Y. Their difference is a bounded tilt of the covariate distribution. The observable target/source density ratio is between 0.45 and 1.55, with tighter bounds in milder settings. Both `P(X|Z)` and `P(Y|X,Z)` are invariant across populations, under the null and under alternatives. Null and alternative datasets are generated independently and share the same conditional marginal law `P(Y|Z)`.

The source-fitted service offers nonlinear and linear routes; choosing a route is part of your method. Each generated scalar consumes one unit of the 16,384-unit per-case budget. These are learned approximate conditional distributions, not an oracle for the true `P(X|Z)`. Their estimation error matters for validity. You may implement your own nuisance models and samplers using the observed data. The parent checks actual generator use; candidate-reported counters are ignored.

The graded result consists only of your p-value. Each case starts a fresh candidate process, with only the current case available and no state carried between cases. The installed `/app/problem_description.txt` specifies the within-case IPC boundary.

## Scientific score

The complete official panel contains 25,376 cases:

- 20 formal families, each with 1,000 independent null datasets and 256 independent alternative datasets;
- four additional misspecification stress families, each with 32 null and 32 alternative datasets.

The formal families cover Gaussian, heavy-tailed elliptical, dependent copula and noisy-manifold covariates; continuous, binary-X, binary-Y and mixed variables; low, medium and high dimensions; three shift strengths; and linear, quadratic, tail and threshold dependence. The exact allocation is public in `simulator.py`. Stress results are diagnostic and do not enter the scientific score; all cases must still satisfy the output and execution contract.

Every formal family draws its dependence channel uniformly from linear, quadratic, signed-square-root and threshold signals. Signal signs are independently balanced. Geometry, dimension, shift magnitude and variable types do not reveal the channel or its sign.

For formal nulls, the evaluator checks rejection rates at p-value thresholds `0.01, 0.025, 0.05, 0.10, 0.20, 0.50`. It checks every family, each disclosed variable/geometry/dimension/shift group, and the pooled panel: 35 groups and 210 checks. The critical count in a group of size `n` at threshold `q` is `BinomPPF(1 - 0.01/210, n, q)`. Any observed count above its critical count fails the screen. This is a prespecified simultaneous screen for excessive small p-values. Passing is simulation evidence, not a distribution-free theorem, an equivalence certificate, or a guarantee at every parameter value or every threshold.

For alternatives, power is the fraction with `p_value <= 0.10`. Families have equal weight. Utility is:

```text
0.65 × mean family power + 0.35 × mean power of the two weakest families
```

The official scientific score is utility if all outputs are valid, the null screen passes, and mean power is at least 0.15. Otherwise it is zero. Conservative or discrete p-values are allowed. Runtime and generator use are budget constraints and diagnostics; they do not multiply the scientific score. The final reward compares this live score against frozen reference anchors and a unit power bound.

## Development and submission

You may edit `candidate.py`, the JSON object in `config.yaml`, and add Python helper modules at the top level of `/app`. Scoring captures these sources once per evaluation; `/app/problem_description.txt` specifies the source limits. Fixed public files are restored from the original handout. Dependency manifests and `/app/.venv` are editable; install needed packages during development. Evaluation uses your installed environment and performs no dependency installation.

For local experiments, run:

```bash
python evaluate.py --seed 2026101101 --reps 16
```

This uses public seeds and the same scientific scoring definition. Small local experiments have lower precision and cannot establish official acceptance. Increase replication and use independent seeds when comparing methods.

The environment provides four CPUs, 16 GiB memory and no GPU. Each complete evaluation has a 5,400-second wall budget, including generation and scoring. Leave the final runnable source in `/app`; a saved score, prediction table or checkpoint is not a submission.

Pending feedback finishes before the submitted run starts. If the current source is unrunnable, the standard recovery mechanism may restore the most recent runnable loop-test source snapshot. Use the supplied seed if your method randomizes.

## Feedback

`loop-test submit` runs a complete fixed private feedback panel with the same DGP distribution, case layout, capture, isolation, budget and scorer as final verification, derived from a separate phase-namespaced seed stream. It returns aggregate `official`, `validity`, `power` and `execution_ok`; private case results and seeds are not returned. You have ten calls, each capped at 5,520 seconds; launched calls count even if failed, timed out or cancelled. Feedback uses research time; collect the result in the original live session (give the calling tool a `>= 7200s` timeout and redirect stdout to a log file, because `loop-test status` cannot replay a lost result and another `submit` consumes another call). Final verification separately evaluates on the held-out fixed private final panel (disjoint realizations from the same distribution), compares the references and sets the score within a 7,200-second (2-hour) total wall, including setup and cleanup; the scientific evaluation limit also applies within that total. It does not use a feedback call. Use `loop-test --help` for other operations.

Evaluator exceptions or missing/nonfinite aggregate metrics return
`{"ok":false,"error":"evaluation_failed"}` with no scores and a nonzero exit;
a typed evaluator deadline returns `evaluation_timeout`. These calls still count.
Completed scientific zero scores and the declared candidate penalties remain
numeric feedback.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.

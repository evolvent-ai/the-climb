# High-Dimensional Inference

In the linear model `y = X_complete beta + epsilon`, you observe responses,
partially observed covariates with missing entries zero-filled, and their
observation mask. Develop simultaneous confidence intervals for the six supplied
linear contrasts `theta_j = c_j^T beta`.
Edit `/app/candidate.py`, `/app/config.yaml`, and helper modules. `candidate.py`
must be a regular, non-symlink file of at most 2,000,000 bytes. Fixed public files
are restored before scoring. Read `/app/interface.py` for the callable API and
execution contract, and `/app/contract.py` for input/output validation.

Level 3 keeps strict sparsity, the linear response, iid rows, and entrywise MAR
from Level 2, and adds heavy-tailed covariates and errors. The private and
public tail families guarantee a finite absolute moment of order 4.25; no
sub-Gaussian guarantee is made. The first three covariates are fully observed
MAR anchors, the unknown propensity is at least 0.35, `model_family=linear`,
and `dependence.kind=iid`. Approximate sparsity, latent factors, row/network
dependence, logistic models, and partially linear models are excluded.

The preregistered ranges are `100 <= n <= 192`, `256 <= p <= 500`, `p>n`,
`3 <= ||beta||_0 <= 15`, exactly six contrasts, and contrast support at most
three. Local signals use `a*sqrt(log(p)/n)` for
`a in {0.72,1.00,1.38}`. Public tails include Student-t, symmetric Pareto, and
skewed-t regimes; the exact private nuisance parameters are randomized.

The target is 95% simultaneous coverage. The grader applies a preregistered
nominal adequacy test to 57 primary groups: 32 covariance-by-tail groups,
24 covariance-by-scale groups, and the pooled panel. Each null hypothesis says
that the group's average probability of any of the six intervals missing its
truth is at most 0.05. Independent-Bernoulli Hoeffding-binomial tail tests allocate a total
false-rejection budget of 0.01 to the screen and 0.04 to the full panel.
Coordinate miss rates are diagnostics. Public development uses the same test.

Passing means that nominal adequacy was not rejected. It does not certify
95% coverage. The grader reports observed miss rates and separate simultaneous
confidence intervals for the group-average risks: 99% at the screen and 96%
at the full panel, with at least 95% simultaneous coverage over both looks.
These groups average
several fine cells; they do not certify every covariance/tail/scale/signal
combination. At 288 cases per covariance-by-tail group, the full test first
rejects at 28 misses; its theoretical power is about 59% against a 10% common
miss risk and 99.7% against a 15% risk. These Monte Carlo limitations are part
of the contract. Reference methods cannot increase the nominal error limit.
Only procedures passing adequacy and informativeness checks earn utility for
width, center error, local power, tail/scale robustness, and seed stability.
The informativeness check tests whether interval centers predict the randomized
local-effect sign better than chance across independent datasets, at a 0.001
false-pass level. Fixed symmetric or asymmetric envelopes receive no credit.

Evaluation crosses eight covariance families, four tail families, three
scales/sparsity settings, and three signal bands. Toeplitz correlation 0.9 and
equicorrelation 0.8 at n=100, p=500 extend the six existing covariance families.
There are 32 independent replicates per fine cell: 288 cells, 9,216 ordinary
cases, plus 96 stability cases. The initial 2,304-case screen is a subset of
this panel and rejects nominal inadequacy or execution/schema failures.
The recovery and width gates are applied to the complete panel. Survivors also
complete the same stability and public diagnostics.
Each case runs in a fresh child. The supplied contrast coordinates are sampled
before coefficient support; zero, local, and strong effects occupy randomized
contrast rows.

For public development, run `python /app/evaluate.py --reps 16`.
Truth and self-reported scores are ignored.

Candidate evaluation uses four CPU cores in both paths. After the session ends,
the candidate and L1–L3 run concurrently on separate four-CPU allocations, with 16
CPUs and 64 GiB in total. Loop-test evaluates only the candidate. Stop background numerical
jobs before a timing-sensitive loop-test call. Any processes still running when
you finish are stopped before the comparison with L1–L3.

## Feedback

`loop-test submit` runs the same complete fixed panel, candidate seeds, strict
adequacy tests, width normalization, stability and diagnostics as final
verification. It returns `official`, `coverage` and `width_power`; `coverage`
is nominal adequacy, and one is not a coverage certificate. You have ten calls,
each capped at 5,340 seconds with a 5,100-second evaluation budget; launched
calls count even if failed, timed out or cancelled. Feedback uses research time;
collect the result in the original live session. Final verification separately
repeats candidate evaluation, applies the frozen baseline and live reference
ladder, and sets the score within a 7,200-second (2-hour) total wall, including
setup and cleanup. The candidate evaluation limit also applies within that
total. This run does not use a feedback call.
Feedback and final share the fixed panel, so reruns are not independent
confirmation samples. Use `loop-test --help` for other operations.

Evaluator exceptions or missing/nonfinite aggregate metrics return
`{"ok":false,"error":"evaluation_failed"}` with no scores and a nonzero exit;
a typed evaluator deadline returns `evaluation_timeout`. These calls still count.
Completed scientific zero scores and the declared candidate penalties remain
numeric feedback.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.

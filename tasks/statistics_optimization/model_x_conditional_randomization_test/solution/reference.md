# Reference methods and release status

This is the scientific Level 1 reconstruction task for FrontierStats Problem 1.
Source and target observations are exchangeable, all formal variables are
continuous, and each case publishes the known correct `exact` X|Z generator.
The paired null and alternative share Z, X, nuisance parameters, Y noise, and
signal strength within each population; the null draws an independent twin X
residual so P(Y|Z) is identical under H0 and H1. Alternatives split evenly
between the full strength band and a one-third strength band, preserving
identical source and target population laws.
Covariate shift, mixed/discrete variables, generator misspecification, route
uncertainty, and double robustness are outside this task's scientific scope.

The fixed panel contains 20 formal families, 10,000 null cases and 1,280
alternatives across five domain-separated blocks, for 11,280 total cases. It
contains no stress families. Validity uses an algorithm-independent exact-uniform
binomial/Clopper--Pearson contract with 204 checks at six p-value thresholds.
Candidates supply primitive p-values; the grader never recalibrates a submitted
ranking. Power enters utility only after simultaneous validity and
nondegeneracy pass; calibration and generator efficiency are reported as
diagnostics. This is an empirical claim over the disclosed DGP family,
not a distribution-free finite-sample theorem.

## Selected references

`L1`, `L2`, and `L3` are algorithmic reference anchors within scientific Level 1.
Their selected source and `solve.sh` installer are retained; final verification
scores submissions against precomputed signed fixed-panel anchors under
`ladder_mode=precomputed` (`score.value` is bound to signed receipts by
`solution/sign_release.py`).

- **L1:** a clean-room Monte Carlo model-X CRT with source-fitted X nuisance,
  an omnibus residual statistic, and 29 resamples by default. The corrected
  Monte Carlo p-values lie on the grid `k/30`, which contains the public
  significance level `alpha = 0.10`. Its method context is Shah and Peters,
  *The Hardness of Conditional Independence Testing and the Generalised
  Covariance Measure*, [doi:10.1214/19-AOS1857](https://doi.org/10.1214/19-AOS1857).
- **L2:** the retained shift-compatible implementation extends L1's statistic
  with additional nonlinear features. Formal cases here have identical source
  and target laws. Niu, Chakraborty, Dukes, and Katsevich,
  *Reconciling Model-X and Doubly Robust Approaches to Conditional Independence
  Testing*, [doi:10.1214/24-AOS2372](https://doi.org/10.1214/24-AOS2372), provides
  method context; this adaptation does not reproduce that paper or its theorem.
  The linked [GCM package](https://cran.r-project.org/package=GeneralisedCovarianceMeasure)
  implements a compared method family, not canonical code for that paper.
- **L3** pools source and target observations. The model-X conditional
  location and scale are public. The reference draws 399 local samples
  from this law, applies the same outcome weights to each statistic and
  reports `(1 + exceedances) / 400`. Ties count against rejection.

## Reference calibration

The fixed v6 scoring panel has 11,280 cases. In baseline, L1, L2 and L3
order the measured utilities are 0.000000000, 0.414154412, 0.445496324, 0.810615809.
The values above are rounded for display. Scoring uses the full precision
measurements. A failed validity check gives zero. L4 is 1 and γ is 1.

All eight historical submissions remain in the comparison. A valid submission
clears L3 when its utility exceeds the fixed reference by more than 0.01.

The fixed methods require independent review and validation. For this
revision, the validation sample has five independently generated blocks
(`audit_roots_v6_pool.json`). Pool the individual predictions once, with
2,500 nulls and 320 alternatives in each of 20 families. Apply the same
238 simultaneous checks at the actual sample sizes, the power floors and
the 0.01 minimum gap. Do not average scores or select blocks. This
validation determines reference eligibility only. The scoring panel
and its 11,280-case validity profile stay fixed.
The scoring panel, in-task feedback and independent validation remain
separate. The release state is recorded in `tests/ladder/spec.json`.

The fixed release input is kept outside the repository. The image build
checks it against `tests/final_panel.py`.

## Historical comparisons

The current
source-bound review is recorded in
`tests/ladder/artifacts/l3_independent_review.json`.

The historical pre-patch v6 [reference evidence](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/resolve/d3afca232e2982e0bcd509e4f4ca0c66e257e342/archives/objects/020f6b3c07a322d9f1a720e3f55384b6f6d66680794c4d2f9f49e021cba160c9) recorded one official panel and five
independent audit panels, each evaluating baseline, L1, L2, and L3 on all
11,280 cases with the original 5,400-second method limit. Those pre-patch
official L1/L2/L3 metrics were 0.552771, 0.600641, and 0.827444, with validity
1 on every panel and passing the registered adjacent-gap requirement.
Baseline validity was recorded separately from its strict-validity indicator.
Those measurements predate the matched-null and power-only metric fix and do
not qualify the patched task.

## Maintenance and history

Historical source-review
requests and their original bundle inputs remain in the
[immutable task history](git:a227673d9e3a8b427f14fb7cca927786fe0b9a7d:tasks/math_opt_qf/model_x_conditional_randomization_test).
The release signer consumes an explicit source-bound review record through
`--l3-review`.

Superseded audit-v2--v4 manifests, invalidated v4 development summaries, earlier
reviews, and former duplicate documentation retain their exact bytes in
[commit f6d04ca5](git:f6d04ca5bde4b316c7c9b97374d9305d91342b24:tasks/math_opt_qf/model_x_conditional_randomization_test).
The v4 quadratic alternative depended on a realized batch mean and was
invalidated; its measurements do not transfer to the rowwise v5 generator.

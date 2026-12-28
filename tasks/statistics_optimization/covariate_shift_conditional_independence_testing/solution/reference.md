# Reference design

This is the scientific Level 2 extension for FrontierStats Problem 1. All
formal variables are continuous. Target P(Z) is obtained from the same
case-level source base law by the declared bounded tilt; the exact density ratio
lies in [0.45, 1.55]. P(X|Z) is invariant and one approximately correct nonlinear
model-X route is declared. Mixed variables, route uncertainty, simultaneous
generator misspecification, and full double robustness are excluded.

The fixed panel contains 20 formal families, 10,000 null cases and 1,280
alternatives across five domain-separated blocks, for 11,280 total cases. It
contains no stress families. Validity uses an algorithm-independent exact-uniform
binomial/Clopper--Pearson contract at six p-value thresholds. Power and
calibration enter utility only after simultaneous validity and nondegeneracy pass.

L1, L2 and L3 are algorithmic reference methods. The default L3 in
`solve.sh` estimates conditional scale from the source population. It
uses target residual rotations to compare several association statistics
jointly. The observed statistic and 2,047 rotations enter the same rank
calculation. Ties count against rejection.

## Reference calibration

The fixed v4 scoring panel has 11,280 cases. In baseline, L1, L2 and L3
order the measured utilities are 0.000000000, 0.606730256, 0.661413639, 0.920023028.
The values above are rounded for display. Scoring uses the full precision
measurements. A failed validity check gives zero. L4 is 1 and γ is 1.

All eight historical submissions remain in the retrospective comparison.
The L3 method must pass independent review and achieve strict validity
on the scoring panel and on every independent validation sample. Each
adjacent gap must be at least 0.01. A submission clears L3 when its valid
utility exceeds the L3 reference by more than 0.01.

The five new samples in `audit_roots_v4_r2.json` use the original generator,
sample counts and audit protocol. Their ordered fingerprints identify the
new batch. The earlier commitments remain in `audit_roots_v4.json`.
The scoring panel, in-task feedback and independent validation remain
separate. The release state is recorded in `tests/ladder/spec.json`.

Earlier calibration and review records remain at the immutable
[e582bfedc solution revision](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:tasks/math_opt_qf/covariate_shift_conditional_independence_testing/solution).

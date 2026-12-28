# QCQP reference design

The task compares GPU methods for convex quadratic objectives, convex quadratic
inequalities and box bounds. Six structured profiles vary curvature, constraint
dependence, operator shape and active-set geometry; two dense controls follow
the rAPDB construction. The [task overview](../README.md) summarizes the
experimental adaptations and source credits, with an immutable source receipt.

Feedback and final use separate fixed panels of 32 cases, four per profile. Independent
coefficient and planting seeds generate each case and its private KKT certificate;
optimizer seeds derive separately. Structured schema-4 inputs reconstruct their
large factors from public metadata, while dense inputs store realized arrays.
The trusted loader checks compact-input, realized-coefficient and certificate
hashes before scoring. Candidate inputs contain the complete problem, including
`constraint_scale_i = row_scale_i + abs(rhs_i)`, but no planted solution,
multipliers, optimum, zero-start error or score endpoints.

## Reference methods

`bundle.json` lists each method's complete runtime source and configuration.
`reference_bundle.py` validates, hashes and installs that bundle; `solve.sh`
selects L1, L2 or L3. The protected `_solution` mirror supplies the same methods
to maintainer calibration. Published-method labels describe algorithm origins:
the implementations were written with maintainer-assisted Codex and reviewed
against those sources, rather than copied from the authors' code.

The public starter uses fixed row-normalized projected primal-dual steps and
keeps an objective incumbent after reaching its feasibility tolerance.

### L1: APDB-yx with fixed restart

The implementation follows Aybat and Wang, arXiv:2605.29291v1, Section 2.2:
dual-first updates, Euclidean box/nonnegative-dual projections, exact quadratic
nonlinear backtracking, `mu=0`, `eta=.7`, `c_alpha=.4` and `delta=.5`. It uses
`sigma=gamma*tau`, `theta=previous_sigma/sigma`, `alpha=.4/sigma` and the accepted
nonmonotone rule `next_tau=tau*sqrt(1+tau/previous_tau)`.

The selected configuration uses gamma multiplier 1 and last-iterate restart
every 400 accepted steps, selected from the disclosed six-setting development
grid of multipliers `{.1,1,10}` and restart periods `{0,400}`. Task adaptations
remove public row scaling, set `gamma=(m/n)*gamma_multiplier`, inspect progress
every 20 accepted steps and bound checkpoint emission. A KKT residual ranks
incumbents. Public feasibility and a diagonal-Lagrangian gap estimate at
`1e-14` permit immediate return with the associated multipliers; the method
also stops at its deadline, exhausted backtracking or 50,000 accepted steps.

The numerical variant omits a finite dual-ball projection. The paper's
compact-dual, weighted-average theorem does not certify this variant; adaptive
smoothed-gap restart is a separate method.

### L2: conventional predictor-corrector IPM

The independent implementation uses the primal-dual Newton equations in Boyd
and Vandenberghe, *Convex Optimization*, Section 11.7, and Mehrotra's affine
predictor, cubic centering and complementarity corrector
([DOI:10.1137/0802028](https://doi.org/10.1137/0802028)). Auxiliary inequality
slacks permit an infeasible start. Fraction-to-boundary steps use .995; box
bounds use representable strict interior endpoints from `nextafter`.

It factors the Lagrangian Hessian and small constraint Schur complement
separately, using Woodbury when total factor dimension is smaller than variable
dimension and primal Cholesky otherwise. Slack/dual ratios stay in the small
Schur system. This source is independent of L3. Its auxiliary-slack and step
choices do not reproduce Boyd Algorithm 11.2's residual backtracking, so that
algorithm's globalization guarantee is not claimed.

L2 keeps the best point by its public error estimate and returns when public
feasibility and normalized diagonal-Lagrangian gap are at most `5e-15`, after
120 Newton iterations, or at its remaining compute deadline.

For L1 and L2, dropping PSD factor curvature gives a separable quadratic
minorant of the Lagrangian; minimizing it over the box is an objective lower
bound in exact arithmetic. Float64 evaluation has no interval rounding. Near
machine precision this is an empirical stopping estimate; the trusted scorer
independently determines attained error. Original confirmation measurements,
including failures and differences from trusted truth, remain archived.

### L3

The reference combines dense Newton and active-set solves with a GPU
predictor-corrector and preconditioned conjugate-gradient iterations on
structured inputs. The solver checks critical residuals and lower bounds
in double precision. The bundle contains solver.py, gpu_backend.py and
config.yaml. Its digest covers the complete file list and source bytes.

### L4 and signed anchors

Each of ten targets earns the remaining fraction of a 120-second case
budget at its first valid hit. A miss earns zero. The suite combines 80%
of the mean profile score and 20% of the worst profile score. The upper
bound is 1 and the horizon exponent γ is 1.

Final evaluation compares the candidate with four precomputed anchors.
The baseline, L1, L2 and L3 each completed the same final panel on a single
H100 under the same numerical policy. The [private release receipt](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/resolve/46f2a7891af9902c4d7f3d8194ac97f4dc957117/archives/objects/ba8135472fedb4d94e3c8d085b5f421f6a65d2f08d45c127b9832332700adbe5)
binds the input and certificate manifest, scores, source digests and evidence.
The [ladder specification](../tests/ladder/spec.json) selects the active anchors.

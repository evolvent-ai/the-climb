# Conformal Selection under Unknown Covariate Shift

This task implements scientific Level 2 of FrontierStats issue #214: labeled
source training/calibration data, unlabeled target auxiliary and discovery
covariates, unknown covariate shift, and no target-label acquisition.

## Scientific settings

The 36 public settings comprise six outcome laws crossed with two overlap
regimes and two sample sizes (24 settings), plus twelve literature-motivated
settings. Public outcome laws are linear, smooth nonlinear, and interaction
binary regression; Poisson counts; additive Student-t(3) regression; and
heteroskedastic Student-t(3) regression. Protected evaluation adds 8
undisclosed settings from two hidden nonlinear, heteroskedastic, skewed, and
mixture conditional outcome families crossed with the two overlap regimes and
two sample sizes, for 44 total settings across eight outcome families.
Thresholds define the selected event. Parameters and active coordinates vary
across independent datasets. Public settings use the covariate-shift generator
in `simulator.py`, while the 8 hidden strata in `tests/hidden_generator.py` use
undisclosed covariate-shift mechanisms and hidden outcome laws while preserving
shared $P(Y \mid X)$ across source and target.

| Covariate design | Response laws | Dimension | Settings |
| --- | --- | ---: | ---: |
| Correlated Gaussian mixture, medium/large samples | All six | 8/16 | 24 |
| Centered uniform marginals from a Gaussian AR(1) copula, correlation .9 | Linear and smooth binary | 10 | 4 |
| Standardized multivariate t(3), shared radial scale per row | Additive and heteroskedastic Student | 8 | 4 |
| Four random active coefficients in the Gaussian mixture | Additive and heteroskedastic Student | 48 | 4 |

Every design includes moderate and limited overlap. The medium and extra
settings have 400 training, 640 calibration, 800 auxiliary and 192 discovery
observations. Large settings have 800, 1280, 1600 and 384. Sparse coefficients
have a 2.5--3.5 signal-radius distribution. The copula transform is
sqrt(12)*(Phi(Z)-.5); heavy-tailed features are Z/sqrt(chi-square(3)), which has
unit marginal variance.

In the public settings, all base covariate laws p0 are centrally symmetric. An
odd preference score gives pi(-x)=1-pi(x), hence E[pi(X)]=1/2, source density
2*pi*p0 and target density 2*(1-pi)*p0. The exact normalized target/source ratio
is (1-pi)/pi. Inclusion floors .15 and .05 give finite ratio bounds 17/3 and 19.
Hidden strata use undisclosed asymmetric nonlinear covariate-shift mechanisms
with bounded overlap and normalized importance ratios while preserving shared
$P(Y \mid X)$ across source and target. Estimated weights are clipped at
[1/25,25]; the oracle diagnostic uses the unclipped exact ratio. The outcome law
conditional on X is shared between populations.

Jin and Candes, *Model-free selective inference under covariate shift via
weighted conformal p-values*, [arXiv:2307.09291v2](https://arxiv.org/abs/2307.09291v2),
[DOI 10.1093/biomet/asaf066](https://doi.org/10.1093/biomet/asaf066), motivates the
strong copula correlation axis. *Optimized Conformal Selection: Powerful
Selective Inference After Conformity Score Optimization*,
[arXiv:2411.17983v1](https://arxiv.org/abs/2411.17983v1), motivates heavy-tailed
features and sparse high-dimensional signals. These are adapted experimental
axes, including dimension 48 as a resource choice. They do not reproduce every
paper setting or transfer an exchangeability theorem to covariate shift.
The [source record](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/resolve/89d430c495811c0dc465cf3c8646455c95eb115b/archives/objects/972de06dcafd62172871fc4b1b578fca3f833ef93a03e22fcaddb6727b233d59)
contains primary TeX source hashes and adaptation details.

## Fixed reference procedures

L1 is hypothesis-conditional WCS, Algorithm 2, using null-only calibration.
L2 is full clipped-calibration WCS, Algorithm 1. Both use homogeneous randomized
pruning and independent continuous tie breakers with one consistent augmented
ordering. Their rung identities are fixed; the ladder denotes these published
benchmark controls rather than universal dominance across statistical methods.
The earlier *Selection by Prediction with Conformal p-values*,
[JMLR 24(244)](https://www.jmlr.org/papers/v24/22-1176.html), provides the clipped-
score motivation. Implementations were written from the displayed equations;
no upstream code was copied.

Both human controls receive the same training-only predictor and density-ratio
portfolios, validation split, tuning objective, random streams and nominal
fraction 1.0. Predictors include regularized linear/nonlinear logistic models,
LightGBM histogram boosting for binary and absolute-error losses, Huber regression,
Poisson regression for eligible counts, and a response-family posterior model.
Outcome models fit on a stratified source-training split. A logistic stack
with regularization C=.1 learns from their predictions on the held-out part
of source training; each component then refits on all source training data.
Density ratios use source-training versus target-auxiliary classifiers,
validation log loss and class-prior correction. Calibration and discovery
observations do not enter these fits. Outcome tree predictors use LightGBM 4.6.0
with an 80-iteration budget, seven leaves, learning rate .20, minimum leaf size
15 and L2 penalty 2.0.
The density-ratio portfolio uses three logistic classifiers and a LightGBM
binary classifier with a 100-iteration budget, learning rate .08, seven leaves,
minimum leaf size 15, L2 penalty 2.0 and 255 histogram bins. Validation log loss
selects the classifier, which refits on all source-training and target-auxiliary
observations. All trees use deterministic single-thread computation; both
human controls share the same complete model portfolio and fitting schedule.

Models with the same training partition and feature basis reuse their exact
feature matrices and fitted standardization. Validation and full-training
partitions have separate prepared designs, and queries use only the scaler
fitted on that partition. Reuse is confined to a single procedure call;
independent datasets share no fitted state.

Equations (5)--(8) are followed literally, including the focal weight w_j in
auxiliary p-values. The inspected canonical Python repository uses w_k there.
The exact-weight theorem does not certify nominal risk with estimated ratios.
The model stack is not an implementation of Optimized Conformal Selection.

The starter uses standardized linear ridge prediction and unweighted null-class
conformal p-values with BH. L3 is the exact final submission from the October 7
native Codex Astra/max run. It combines Student-t location models, binary
likelihood model averaging and Poisson models with approximate coefficient
uncertainty. It fits the permitted source training and calibration labels and
ranks target observations by estimated null probability. A public-simulation
training procedure learns penalties for maximizing estimated recall minus a
penalty times estimated FDP. At inference, covariates and fitted outcome-family
weights determine the allocation; protected labels and setting identities are
unavailable. This allocation rule is specific to the public simulation families
and has empirical FDR adequacy evidence rather than a distribution-free theorem.
The [independent qualification](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/resolve/89d430c495811c0dc465cf3c8646455c95eb115b/archives/objects/54feb72c4d73137f21d1b8c75694229cf65de61e349d478d88d79fe160bd50a8)
records complete evaluations of the selected L1/L2/L3 sources.

## Statistical estimands and precision

One independent dataset contributes one FDP and recall at each of q=.05/.10.
Each of the 44 settings uses 2,560 independent datasets, with 32 repeated calls
using fresh candidate seeds for stability. Each protected panel therefore has
112,640 independent datasets, 114,048 calls and 225,280 primary FDP/recall
records. Repeated calls never increase the risk sample count.

Each of the eight response families (six public plus two undisclosed protected
families) has weight 1/8. Within a family, settings and q levels have equal
weight. Utility is .8 times this macro recall plus .2 times the minimum
setting/q recall, and is zero on any detected FDR violation or execution
failure. The twelve literature-motivated settings are unequally distributed
among response families; this weighting prevents their count from changing a
family's scientific weight. Pooled FDR uses the same family/setting weights
within each replicate block. Independent blocks, rather than heterogeneous
individual FDPs, are the pooled statistical units.

For X in [0,1] and E[X]<=q, products of 1+lambda*(X-q), for fixed
0<=lambda<=1/q, are nonnegative e-values over independent replicates. The fixed
mixture in `metrics.py` remains an e-value. Markov's inequality and a union bound
control false rejection at familywise alpha=.01 across 88 setting/q tests and
two pooled tests (90 checks total). Inverted lower-tail tests give simultaneous
upper bounds. Passing is non-rejection, not certification of nominal FDR.
Feedback reuse permits adaptation to a fixed feedback panel, so final
verification and scientific qualification use separate independent panel roots
frozen after method selection.

Detection power depends on the FDP law. For Bernoulli mean .0625, the q=.05 test
has only about .0246 rejection probability at 2,560 replications; the
[power evidence](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/resolve/89d430c495811c0dc465cf3c8646455c95eb115b/archives/objects/7a04987528d4939babe8936312eea873b7cf86ccaf0403f1bfa6557d0c4db041)
records the distribution-specific precision limits.

L4=1 is a perfect-information recall upper bound because every recall is in
[0,1]. It is a class-3 bound with gamma=1.0, not a measured conformal method.

## Reproduction and execution

From the task root, `bash solution/solve.sh L3` installs the selected reference
into `/app`; substitute `L1` or `L2` for either human control. The installer
copies `candidate.py`, `config.yaml` and the helper closure declared by
[`reference_bundle.py`](reference_bundle.py). Use the pinned task image and its
scientific dependency lock. The installed reference runs through the same fixed
`/app/interface.py`, source capture and evaluator as a submission.

Feedback and final scoring use separate deterministic protected panel roots
(disjoint datasets and seeds) with the same source capture, sixteen single-CPU
workers, 6,900-second evaluator wall and failure semantics. The sandbox requests and caps 16 CPUs with 64 GiB. The feedback
wrapper allows 7,140 seconds and the verifier 7,200 seconds. Runtime contributes
no continuous score term. Precomputed references bind complete formal source,
inputs, image and budgets. Baseline is measured once; five independent ordering
audits rerun L1/L2/L3. Methods run serially within each 16-CPU calibration sandbox.
Ordinary loop-test and final evaluation execute only the submitted candidate.

The image pins numerical dispatch, including `OPENBLAS_CORETYPE=Haswell` and
`NPY_DISABLE_CPU_FEATURES=AVX512F,AVX2,FMA3`. Precomputation relies on recorded
finite-input parity in that runtime for the
[starter and human controls](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/resolve/89d430c495811c0dc465cf3c8646455c95eb115b/archives/objects/3f63e1f4a61ec7fd60761e7873928f6a29c7b11ccd6971e609d27461c01212a4)
and the [selected L3](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/resolve/89d430c495811c0dc465cf3c8646455c95eb115b/archives/objects/32d6aeb0e5ca17458cf472372f92692b56fd4444b4bec2585df4134691c29462).
That evidence covers only the measured sources and CPU placements. Hardware
and contention affect runtime and timeout exposure for future submissions.

Each worker uses the shared `candidate_exec.py` jail. A data-blind supervisor
preloads the pinned scientific runtime and forks a fresh candidate process per
dataset. Inputs and outputs go directly to that child; candidate-installed
packages do not enter the scoring runtime. Submitted source modules are allowed.
Descendants and temporary state are cleared between calls, affinity changes are
blocked, and numerical libraries use one thread in reference runs. Captured
source manifests and the dependency lock bind the scoring computation.

[`tests/ladder/spec.json`](../tests/ladder/spec.json) identifies the signed
release receipt; [`tests/release.py`](../tests/release.py) verifies its linked
qualification, preregistration, formal report and five audit reports against
their original hashes and current method/protocol bindings. The qualification
receipt preserves the native source lineage. The
[research index](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/resolve/89d430c495811c0dc465cf3c8646455c95eb115b/archives/objects/122204e320ef6aceed65cfd6760155c271e8cdac46feb6cb2ea92202d201264a) contains
the original scientific and acceptance evidence, and the
[calibration procedure](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/resolve/89d430c495811c0dc465cf3c8646455c95eb115b/archives/objects/66c9f753043cb3be47fdaf50c94fb85e2c7b88134b656c750ccc20ec430e479b)
defines the source-freeze and release contract for a new runtime.

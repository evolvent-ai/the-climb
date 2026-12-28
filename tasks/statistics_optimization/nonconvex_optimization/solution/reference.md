# Reference methods and scoring

The evaluation covers transformed Rosenbrock, quartic valley and Lévy-like
objectives on the box [-5, 5] in each coordinate. The optimizer receives
objective values and exact gradients. The minimizer, optimal value offset,
family assignment and realized transformations stay private. Orthogonal
block widths vary among 24, 32, 40 and 48. Zero asymmetry bypasses the inner
rotation and applies the identity warp.

Each panel has 12 cases per family. Two realizations in each of 18 cells
cover all combinations of three dimensions, nominal axis ratios 100 and
10,000 and asymmetry parameters 0, 0.2 and 0.5. Feedback and final evaluation
derive separate roots and freeze separate cases and optimizer seeds. The
public generator and input fingerprints are pinned in [task.toml](../task.toml).

| Dimension | Value-and-gradient calls | Wall limit per case |
| --- | --- | --- |
| 640 | 6,000 | 60 seconds |
| 2,560 | 4,000 | 120 seconds |
| 10,240 | 2,500 | 210 seconds |

The first hit at query q earns (B − q + 1) / B for a target and budget B.
Missed targets earn zero. The evaluator averages the 13 target credits,
then averages cases within each cell and weights all 18 cells equally.
The evaluator processes the entire panel even when a candidate fails on an
individual case. A missing case, failed integrity check or incomplete run
cannot establish a release anchor.

## Methods

- The baseline applies projected normalized-gradient momentum, decaying
  steps and periodic perturbation restarts.
- L1 uses single-start SciPy 1.16.2 L-BFGS-B with exact gradients, 50
  curvature pairs and box bounds.
- L2 uses SciPy 1.16.2 TNC from zero with exact gradients and up to 50 inner
  conjugate-gradient iterations. A status-2 continuation can set the step
  tolerance to zero within the original query and time budgets.
- L3 uses differences of observed gradients to estimate local structure
  and coordinate transformations, then applies projected quasi-Newton
  refinement. All calls share the same budget. The bundle lists the entry
  point, configuration and 52 helper modules.
- L4 is the theoretical maximum of 1. The horizon exponent γ is 1.

## Verification

The candidate receives four CPUs and an 8 GiB address-space limit. Each
complete evaluation has a 5,100-second budget. Final verification compares
the candidate with four precomputed anchors measured separately on the same
36-case final panel under the same evaluator and budgets. It reads exact
signed scores from the ladder metadata. Each measured bundle must match
the installed source bytes. The older installation mapping describes a
retired bundle and cannot substitute for the current source digest.

The [ladder specification](../tests/ladder/spec.json) binds the active
[private release receipt](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/resolve/0125c0274f5168f2fd76ae0167f5beb200bdc4e4/archives/objects/a69466987c8a0bb75065b42a7e92f5cf5b172ebfa3823d793efedef30398eaab). The protected build loads the
declared objects by their SHA-256 digests and verifies the panel and protocol.

## Algorithm references

L-BFGS-B is grounded in Byrd, Lu, Nocedal, and Zhu,
[DOI 10.1137/0916069](https://doi.org/10.1137/0916069).
Truncated-Newton background is Nash, *Newton-Type Minimization via the Lanczos
Method*, [DOI 10.1137/0721052](https://doi.org/10.1137/0721052).
The actual TNC implementation is
[SciPy 1.16.2 `_tnc.py`](https://github.com/scipy/scipy/blob/v1.16.2/scipy/optimize/_tnc.py)
and its [C implementation](https://github.com/scipy/scipy/blob/v1.16.2/scipy/optimize/tnc/tnc.c),
which supplies bound handling, preconditioned CG, finite-difference Hessian-vector
products from supplied gradients, scaling, and line search.

# Density Functional Approximation Optimization

## Problem

Write an exchange-correlation density functional that makes Kohn-Sham DFT predict molecular
energy differences accurately across chemistry — barrier heights, isomerizations, noncovalent
interactions, bond dissociation, self-interaction-error probes and 3d transition-metal
diatomics. Your functional's energy density and its derivatives must be pointwise functions of
the local spin densities, their squared gradients and the kinetic-energy densities. Input
batches contain independent quadrature points. Higher score is better.

## What you are given

| Path | What it is |
|---|---|
| `metagga_functional.py` | The submission. A starter implementation of the entry point: the local spin-density approximation, which ignores the gradient and kinetic-energy information it is handed. |
| `interface.py` | **Fixed.** The evaluation entrypoint — loads your functional, drives the calculations, composes the energy differences, reports errors. The grader restores the original before scoring, so editing it cannot change your score. |
| `dft_protocol.py` | **Fixed.** The injection mechanism and the frozen self-consistent-field protocol: initial guesses, convergence ladder, tie tolerance, dispersion term. Same restore rule. Read it — it tells you exactly what your functional has to survive. |
| `data/` | 63 labelled entries over 149 structures: geometry, charge, multiplicity, basis, and the reference energy difference for each entry. |

`interface.py` and `dft_protocol.py` carry the full contract in their module docstrings; the
signature and the essentials are repeated below, the details are not.

## Submission

The entry point is

```python
exchange_correlation(rho, sigma, tau, *, spin_polarized, xp) -> (exc, vrho, vsigma, vtau)
```

called on every batch of quadrature points of every self-consistent iteration. With
`spin_polarized=True` (every graded calculation is unrestricted) the inputs are `rho (N,2)`,
`sigma (N,3)` — the three spin combinations of the squared density gradient — and `tau (N,2)`,
the positive-definite kinetic energy density. You return `exc (N,)`, the energy density **per
particle**, and the three derivatives of the energy density **per volume**, `n * exc`, with
respect to each input channel. `metagga_functional.py` documents this convention in full.
`xp` is the array module the inputs live in — write your math against it.

Optionally define `get_d4_parameters() -> dict` returning damping parameters
(`s6 s8 s9 a1 a2 alp`) for the dispersion correction added on top of your converged energy.
Omit it and no dispersion term is added.

You may replace `metagga_functional.py` and add Python helpers alongside it in `/app`.
`interface.py` and `dft_protocol.py` are fixed and restored before scoring.
Helper `.py` files next to the functional travel with the submission.

**Held-out evaluation.** Your functional is rerun from source in this same
environment on a larger held-out set, using the fixed protocol for full
self-consistent calculations. Saved energies and evaluation results are recomputed.

**No entry in `data/` is graded.** The held-out set is disjoint from what you were given: same
kinds of chemistry, same level of theory, different reactions. `data/` is a development set in
the strict sense — driving its errors to zero is worth only what transfers.

## Metric

Entries are grouped into subsets by chemistry. For each subset the mean absolute error over its
entries, in kcal/mol, is mapped onto `[0,1]` against two fixed reference error levels measured
in this environment:

```
s_k = clip( (h_k - MAE_k) / (h_k - l_k),  0, 1 )
score = sum_k N_k s_k / sum_k N_k          (N_k = entries in subset k)
```

`h_k` (the 0 end) and `l_k` (the 1 end) are per-subset constants. `l_k` is set 30% below the
error of a strong reference method from a *more expressive* functional class than yours, so 1.0
is a ceiling, not a target.

**An entry whose calculation produces no usable energy is assigned an absolute error of `4 * h_k`** — four times its
subset's zero point. That applies
whenever any structure the entry depends on fails: the convergence ladder exhausts every initial
guess, the energy is not finite, your kernel raises, or the point exceeds its wall-clock cap.
Numerical robustness across ~30 orders of magnitude of density is part of the job, not a detail.

The point's calculation limit covers molecule construction, initial guesses, the complete
SCF solution search, diagnostics and the post-hoc dispersion term. An overrun discards the
whole point, including an earlier converged solution. The worker's bounded response and
termination grace does not extend that limit.

Two integrity checks are measured from the re-run, not trusted. If your kernel returns
non-finite values, the score is **0**. If your returned potentials do not agree with the
numerical derivatives of your returned energy density within the probe's tolerance, the
submission is also **invalid and scores 0**. Both checks run before the expensive SCF sweep.

## Feedback

`loop-test submit` reruns the complete held-out evaluation with a 5,400-second
scientific wall inside the 6,000-second call cap. There are **10 submissions**;
failed and cancelled calls count. `loop-test status` and `loop-test cancel` are
free. Wait for the blocking command's JSON result before ending the session.

Feedback includes mean absolute error (lower is better, two decimal places)
and normalized accuracy (higher is better, three decimal places) for
`barrier_heights`, `isomerization`, `noncovalent`, `thermochemistry` and
`transition_metal`. It also reports `valid`, `kernel_consistent` and
`scf_success_rate`. A completed kernel-contract rejection reports MAEs of 999.0,
accuracies of 0.0 and `valid` of 0. After you finish, your functional is rerun
using the same protocol within a
7,200-second (2-hour) total wall, including setup, the scientific sweep, checks
and cleanup. The sweep and per-point limits also apply within that total.

Evaluator exceptions or missing/nonfinite aggregate metrics return
`{"ok":false,"error":"evaluation_failed"}` with no scores and a nonzero exit;
a typed evaluator deadline returns `evaluation_timeout`. These calls still count.
Completed scientific zero scores and the declared candidate penalties remain
numeric feedback.

`python interface.py selfeval` evaluates the public data without a call limit;
`--limit N` bounds that run. `python interface.py probe` checks the kernel's
shapes, finiteness and derivative consistency without an SCF sweep.

## Rules

1. Your functional may use only the local values passed to `exchange_correlation` at each
   quadrature point. No orbitals, density matrix, atomic positions or identities, exact
   exchange, nonlocal terms, or dependence on other points in the batch. Do not inspect or
   modify the SCF driver's runtime state. The numerical probes check shapes, finiteness and
   derivative consistency; these scientific restrictions also remain submission rules.
2. No per-structure or per-entry special-casing, and no lookup of reference values. The scored
   quantity is the functional's behaviour as a function of the local variables.
3. The dispersion correction is a fixed post-hoc additive term. It never enters the
   self-consistent cycle, and re-damping it is not a substitute for a better functional.
4. **Determinism is recommended, not required.** Both `loop-test` and the final grade come from
   re-running your functional; nondeterminism only adds variance between the number you
   measured and the number you get.
5. Anything not forbidden is allowed.

## Environment

Your workspace is `/app` and its venv `/app/.venv` is yours: you may
add packages with `uv add`. The environment provides one H100 GPU, 16 CPU cores
and 128 GiB host memory. Scientific calculations use your venv on that hardware.
Each full evaluation can take up to **90 minutes**, and a single point has a
**900-second** calculation limit. Plan feedback calls
within that wall budget. The unlimited local self-eval over the 63 labelled entries supports
iteration between full evaluations.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.

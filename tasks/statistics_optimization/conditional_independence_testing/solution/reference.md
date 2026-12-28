# Reference methods and scientific scope

This task studies finite-sample conditional-independence testing over a disclosed simulation family with mixed variables and bounded covariate shift. It does not claim a distribution-free conditional-independence theorem. The learned conditional service is approximate, even though the structural mean functions are disclosed.

The fixed scoring panel, independent reference qualification and five audit panels serve different purposes. [CALIBRATION.md](CALIBRATION.md) distinguishes their results from earlier measurements.

## Published sources and their actual implementation role

L1 is the residual-covariance d0 construction within Algorithm 2 / Section 2.3 of Liu, Katsevich, Janson and Ramdas, *Fast and Powerful Conditional Randomization Testing via Distillation*, Biometrika 109(2), 277–293, [arXiv:2006.03980](https://arxiv.org/abs/2006.03980), [DOI:10.1093/biomet/asab039](https://doi.org/10.1093/biomet/asab039). L2 uses the same paper's general dCRT algorithm with a four-channel omnibus statistic. The canonical [Distillation-CRT repository](https://github.com/moleibobliu/Distillation-CRT) exists.

Both implementations compute outcome distillation without target X and estimate X distillation from source observations only. Those fitted quantities remain fixed when target X is resampled. The plus-one rank p-value follows the algorithm. The two controls have identical nuisance code and Monte Carlo budgets. L2's additional nonlinear statistics target alternatives with little residual covariance; the difference is methodological rather than a lower sampling budget for L1.

The compact regression dictionary uses disclosed structural covariates, typed linear/logistic fits and a low-dimensional heteroscedastic scale model. Source and target use the same response mechanism in the revised generator, so pooling outcome data is scientifically consistent. These are task adaptations of the published framework, not copies of the authors' experimental code or claims to reproduce its numerical results. L2's four transformed-X correlations are not the paper's dI interaction statistic. Each metadata record makes that distinction explicit.

Shah and Peters' *The Hardness of Conditional Independence Testing and the Generalised Covariance Measure*, [arXiv:1804.07203](https://arxiv.org/abs/1804.07203), specifies studentized residual products and, in Section 3.2, a correlated Gaussian maximum. It provides context for residual-based tests; the selected human references here use dCRT.

Niu, Chakraborty, Dukes and Katsevich's *Reconciling Model-X and Doubly Robust Approaches to Conditional Independence Testing*, [arXiv:2211.14698](https://arxiv.org/abs/2211.14698), analyzes dCRT/GCM asymptotic relations and post-lasso regression. Its canonical [symcrt-manuscript repository](https://github.com/Katsevich-Lab/symcrt-manuscript) is recorded at commit `901d5411deee09309f843d86dd5934fceceb8907`. This theoretical comparison does not establish universal dominance of dCRT over GCM.

L3 uses the reviewed public_v2 adaptation. It pools source and target observations, screens covariate terms symmetrically, and estimates conditional moments. It combines three residual contrasts with a nonlocal prior and uses seeded random signs to calibrate the statistic with leverage-adjusted residual products. The original Astra run supplied the configuration. [Source records](edited_sources_v2.json) document the two edits and [L3 metadata](../tests/ladder/l3/meta.yaml) identifies the selected implementation. L4 is the unit upper bound on power utility, with γ = 1.

## Cases, statistics and feedback

The versioned panel has 20 formal families with 1,000 null and 256 alternative datasets each, plus 256 stress datasets: 25,376 cases. These repetitions improve the null-screen precision and family-power precision. They are not sleeps or repeated evaluation of identical data. Source and target obey the same rowwise SEM in both hypotheses. Null and alternative cases have independent observations. Covariate geometry, dimension, variable types, dependence shape and shift severity are separately represented.

The evaluator checks 35 null groups at six p-value thresholds and adds a one-sided Dvoretzky–Kiefer–Wolfowitz (DKW) check for each group. These 245 checks share the 0.01 familywise error budget. The 210 binomial checks bound rejection counts at the grid points. The other 35 bound the maximum excess of the empirical CDF over the uniform CDF. A pass supplies evidence for the simulated family at the available sample sizes.

The panel size balances statistical resolution with complete-run latency on the observed CPU hosts. With 245 checks and familywise error 0.01, at threshold 0.05 a family fails above 79/1,000 rejections, and the pooled screen fails above 1,124/20,000. This finite resolution is a limitation of the screen. The [panel sizing record](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:tasks/math_opt_qf/conditional_independence_testing/development/pr231_quality/panel_sizing.json) preserves the runtime observations and precision comparison.

Utility is 0.65 times equal-family mean power plus 0.35 times the mean of the two weakest family powers. Mean power below 0.15, a failed null screen or malformed outputs gives zero. Conservative/discrete p-values are legitimate. The one-sided CDF check gates validity. Runtime and service use are diagnostics. Neither p-value support cardinality nor closeness to a uniform distribution earns reward.

Feedback and final scoring use separate phase-specific seeds and ordering on fixed panels from the same distribution. They share the candidate interface, generator budget and statistical code. The independent qualification sample and five audit panels are reserved for evaluating reference methods.

## Research use and limits

This benchmark measures whether an agent can build an effective conditional-independence test under an explicit model of the data. It requires managing false positives and power together, handling mixed variables and nonlinear dependence, and using an estimated conditional law responsibly. The matched-budget dCRT rungs provide reproducible methodological comparisons. The generator's bounded covariate shift changes the distribution of Z while preserving the conditional SEM and overlapping support, so pooling source and target outcome observations is allowed by this model.

The source and target share conditional laws in this simulation. Pooling uses that assumption. Adaptive regression, residual confounding and influential observations can affect size. Claims about broader robustness require evidence on additional mechanisms, support conditions and levels of misspecification.

## Precomputed references

The candidate always runs live. Baseline and reference scores may be frozen because quality contains no time or latency term. Calibration executes the same complete four-worker production jail, with the same dependencies, numeric environment and 5,400-second budget. Receipts bind source, protocol, private-panel fingerprint, input/output fingerprints, image and execution resources. Source or scientific changes invalidate the anchors.

The frozen starter belongs in `spec.test_oracle.rung_anchors`; it must not add another full execution to each participant's final verification. Reference source copies remain private because the in-image calibration command actively uses them. Final precomputed scoring reads signed metadata and receipts, not reference code. A signed image must reproduce the anchor through complete loop-test/final parity checks before acceptance.

Original measurements, including failed and superseded experiments, are preserved at the [immutable archive revision](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:tasks/math_opt_qf/conditional_independence_testing). Replay those records in their original layout. The current release bindings remain in `tests/ladder/artifacts/`; see [CALIBRATION.md](CALIBRATION.md) for their retained source archives and complete archived measurement records.

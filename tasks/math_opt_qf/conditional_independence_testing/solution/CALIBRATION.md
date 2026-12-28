# Reference calibration

## Current candidate

The selected L3 is the reviewed public_v2 adaptation described in
[reference.md](reference.md). It retains the prior configuration and uses the
[reviewed source changes](edited_sources_v2.json). On a separate qualification
panel, public_v1 measured 0.846143 and public_v2 measured 0.854482. Both passed
the validity checks.

The 25,376-case scoring panel gave these anchors. Scoring uses full precision.

| Starter | L1 | L2 | L3 | L4 | γ |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.514639 | 0.723857 | 0.843047 | 1 | 1 |

The starter ran correctly and received zero because it failed the null screen.
Each independent audit uses a separate 25,376-case input shared by the four
implementations. [The audit manifest](audit_roots_v11_r2.json) pins all five
inputs. The fixed and audit reports, review and execution receipts are bound
by the signed ladder metadata under `tests/ladder/`. The verifier checks 210
binomial thresholds and 35 one-sided DKW bounds. It uses all 245 checks when
allocating the familywise error budget.

## Historical Astra calibration

Everything below records the earlier method, its protocol and its own scores.
The original archives remain available for reproducing those measurements.

The original signed and calibration image identities are preserved in the immutable production and qualification records linked below. The signed image reproduced the same evaluator protocol, executor, reference bundles and numerical runtime, followed by matching full-panel input/output fingerprints and scores for all four references. Current deployment is pinned in `task.toml`; these observations describe the original measured release.

Every run evaluates 25,376 datasets: 20 formal families × (1,000 null + 256 alternative), plus 256 diagnostic stress datasets. loop-test and final use the identical private five-block panel. Each sandbox has a four-CPU request and hard limit and a 16-GiB request and hard limit. Release acceptance requires complete runs in 180–5,400 seconds. The participant's evaluation budget is 5,400 seconds, with ten feedback submissions allowed.

| Reference | Fixed-panel metric | Five-root audit range | loop-test (min) | Harbor final (min) | Reward |
|---|---:|---:|---:|---:|---:|
| baseline: Starter | 0.000000 | 0.000000–0.000000 | 49.02 | 41.26 | 0 |
| L1: Scalar residual-correlation dCRT | 0.518213 | 0.515430–0.540908 | 43.84 | 43.93 | 1 |
| L2: Four-channel maximum dCRT | 0.720820 | 0.712080–0.729414 | 47.84 | 46.72 | 2 |
| L3: Native Astra conditional test | 0.881924 | 0.864727–0.888916 | 54.28 | 53.37 | 3 |

L1–L3 pass correctness and the 210-check null screen on every audit root and on the fixed panel. The starter completes correctly but fails the null screen, giving scientific metric zero. Utility is 0.65 mean formal-family power plus 0.35 mean power of the two weakest families. Mean power below 0.15 also gives zero. The class-1 L4 horizon is the definitional unit-utility bound; it is an evaluator-only truth bound, not a participant reference algorithm.

The separate native-source qualification completed all cases in 62.02 minutes with metric 0.892314, correctness 1 and validity 1. The release includes 36 complete evaluations: 20 audit measurements, one independent qualification, four fixed-panel reference measurements, three pre-sign production checks, and eight signed-image loop-test/Harbor repeats. Repeats deliberately share the fixed panel for parity; these are 36 executions, not 36 independent panels.

### Methods and provenance

L1 and L2 adapt the dCRT framework with identical nuisance fits and 999 conditional draws. Their statistics differ. These rungs are benchmark reference anchors and do not claim a universal ranking of published methods. See `reference.md` and the individual metadata for exact paper attribution and adaptation details.

L3 retains candidate.py and config.yaml byte-for-byte from native Astra trial `task__TyPeE8H`. Provider evidence reports the requested and observed model as gpt-6-astra; max reasoning was requested, while the gateway did not report response effort. The retained `native_v2_scaffold_audit.json` records the completed main agent and its interrupted read-only child, which contributed no implementation or review.

Independent gpt-6-sol review of the exact source and current-image qualification approved the anchor with notes and one minor scope observation. Both requested and observed reviewer identities are recorded. The full [request, response and normalized review](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:tasks/math_opt_qf/conditional_independence_testing/development/pr231_quality/independent_review_v3) remain in the immutable archive; the signed review remains in `tests/ladder/artifacts/l3_independent_review.json`.

### Scientific interpretation

The formal claim is empirical validity and power over the disclosed random-parameter DGP family. Covariate shift changes P(Z) while preserving the conditional SEM and overlapping support. L3 uses public structural functions and priors. Passing the finite null screen is not a distribution-free theorem or a guarantee at every nuisance parameter.

The four misspecification stress families are diagnostic and do not enter the scientific score. In independent L3 qualification, `stress_superuniform_excess` was 0.4875: the largest empirical null-CDF excess over the tested nominal thresholds was substantial. This is not a false-positive rate at one particular threshold. The stress result limits claims about broader model-misspecification robustness. Research on that robustness would require those distributions to participate in formal validity requirements and additional generalization experiments.

### Evidence

- The complete [signed production package](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:tasks/math_opt_qf/conditional_independence_testing/development/pr231_quality/signed_measurements_v8) preserves all 200 files, including stdout/stderr, captured applications, source archives, resource plans, collection receipts and observed image maps. Its original [index](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:tasks/math_opt_qf/conditional_independence_testing/development/pr231_quality/signed_measurements_v8/index.json) binds 199 files; SHA-256: `54c1962043877a4e5a36f5e68c7027060a041ae07f4016125a39dc71faebdbad`.
- Companion [signed acceptance](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:tasks/math_opt_qf/conditional_independence_testing/development/pr231_quality/signed_acceptance.json) SHA-256: `b8639ccfed67f6dc54f51e6a8e6eb66992871a0f5f709a0b1b0b709fda8c8a39`; [source archive verification](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:tasks/math_opt_qf/conditional_independence_testing/development/pr231_quality/signed_source_archives_verified.json) SHA-256: `9cf585bb98c68d8707d4bf7592a7dae38673aabdc27c62bd999135f71260f312`. The latter records matching source files for all eight signed-image runs.
- The complete [qualification, five-root and pre-sign package](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:tasks/math_opt_qf/conditional_independence_testing/development/pr231_quality/immutable_measurements_v7) preserves all 28 captured source archives with their original [index](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:tasks/math_opt_qf/conditional_independence_testing/development/pr231_quality/immutable_measurements_v7/index.json) and [archive verification](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:tasks/math_opt_qf/conditional_independence_testing/development/pr231_quality/immutable_measurements_v7/source-archives-verified.json). The signed aggregate audit and fixed-panel reports remain in `tests/ladder/artifacts/`.
- `development/pr231_quality/release_source_freeze.json`, `qualification_commitment.json`, `native_v2_source_freeze.json`, `native_v2_scaffold_audit.json` and `immutable_qualification_evidence.json` remain inputs to provenance, signing, evidence generation, independent review or CI. The native-evidence builder resolves the exact archived task prefix through the catalog mapping and enforces every original hash; the frozen manifest is unchanged.
- The historical [oracle](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/resolve/89d430c495811c0dc465cf3c8646455c95eb115b/archives/objects/dcf02a2625cdd9cabcd9df6e56bba61737b077ca015f3a5891aa58e8c66c6943) and [NOP](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/resolve/89d430c495811c0dc465cf3c8646455c95eb115b/archives/objects/cabf893293f21e5986f4b7681fd575ed252b021c4960797348aef8e81e2262cf) evidence remains signed and source-bound. Their [original reports](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:tasks/math_opt_qf/conditional_independence_testing/development/pr231_quality/immutable_measurements_v7/production_evidence) and [Harbor job records](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:tasks/math_opt_qf/conditional_independence_testing/development/pr231_quality/immutable_measurements_v7/harbor) are preserved in the archive.
- [Isolation evidence](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:tasks/math_opt_qf/conditional_independence_testing/development/pr231_quality/immutable_isolation_v7.json) records eleven passing production checks, including persistent IPC denial and cross-case cleanup. [Registry access evidence](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:tasks/math_opt_qf/conditional_independence_testing/development/pr231_quality/registry_access_v8.json) records rejection of anonymous pulls and use of the configured registry secret.

All other original reports, measurements and release procedures are preserved at
the [immutable task revision](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:tasks/math_opt_qf/conditional_independence_testing).
Historical replay uses that complete revision, including its original indexes
and directory relationships. Recorded image manifests describe the images
observed during those runs. They are not manifests of the current repository.

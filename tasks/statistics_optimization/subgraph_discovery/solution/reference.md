# Published reference mechanisms

The algorithmic rungs are runtime comparison methods. Their labels and measured
ordering are tied to the declared scientific contract and signed release evidence.
All methods use the same legal observed graph, independent training backgrounds,
mask metadata, candidate seeds, confirmation service and localization score.

## L1: residual spectral localization

Miller, Beard, Wolfe and Bliss, *A Spectral Framework for Anomalous Subgraph
Detection* (2015), [DOI 10.1109/TSP.2015.2437841](https://doi.org/10.1109/TSP.2015.2437841),
[arXiv:1401.7702v2](https://arxiv.org/abs/1401.7702v2).

The implemented paper mechanism is thresholding the principal eigenvector of
the residual adjacency matrix. The source explicitly permits an estimated
background expectation. The method fits that expectation from the independent
visible background graphs, subtracts it only on observed dyads, and thresholds
the principal residual eigenvector. A likelihood comparison selects its sign.

## L2: successive-withholding likelihood cleanup

Hajek, Wu and Xu, *Information Limits for Recovering a Hidden Community* (2017),
[DOI 10.1109/TIT.2017.2653804](https://doi.org/10.1109/TIT.2017.2653804),
[arXiv:1509.07859v2](https://arxiv.org/abs/1509.07859v2), Section V.A, Algorithm 1.

For each vertex group, run the spectral initializer on its complement with size
`ceil(K * n_train / n)`. Fit the signal enhancement from observed complement dyads, including nonedges.
Each withheld vertex receives one sum of Bernoulli log-likelihood ratios over
the inferred complement support. The final support contains the global top K
votes. A vertex's incident target edges never enter its own initializer or
signal fit. Public background graphs may cover all vertices independently.

The source assumes known K, homogeneous P/Q, and a weak-recovery initializer.
The task implementation estimates heterogeneous probabilities, treats missing
dyads as unobserved, and uses balanced folds differing by at most one vertex.
Its finite-benchmark performance is measured; the source's recovery guarantee is
not asserted for these adaptations.

The selected configuration uses twenty folds and a cardinality penalty of 0.8.
The execution policy uses
one fold worker for graphs below 451 vertices and four for larger graphs, within
the common four-CPU allocation.

## Shared benchmark adapters

The nuisance model shrinks expected degrees and fits block interaction rates
using eight visible background graphs. It never reads the target for this fit.
Support sizes span the core square-root scales and all declared paper fractions.
An unknown-cardinality wrapper ranks threshold/cleanup supports by fitted
Bernoulli log likelihood minus a declared multiple of `log binomial(n,K)`.
The enhancement model is `p_ij = q_ij + (1-q_ij)*delta`; its one-dimensional
concave likelihood is maximized on observed dyads. Model selection and fitting
are adapters shared by both published cores.

The top distinct supports form one frozen batch of at most four. The trusted
service performs exact conditional randomization and Bonferroni confirmation.
Global-null FWER comes from this independent confirmation contract. The reported
support is evaluated by macro-balanced mean Jaccard.

Source digests, exact method locators and the independent implementation review
are recorded in [the source review](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:docs/issue214_quality_v2_stats_method_sources.md)
and each rung's `meta.yaml`. The implementation imports no external repository
code. The independent ESSC transcription in `community_search.py` is a diagnostic
comparator exercised by the task regression suite. The sources and adaptations
are covered by the repository [license](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:LICENSE).

## L3

The reference fits a background model, estimates support by annealing or
mean-field inference and submits a single batch of up to four sets for
conditional confirmation. It updates the detected sets using the returned
results. The release binds candidate.py, local_scan.py and config.yaml.
The [reference metadata](../tests/ladder/l3/meta.yaml) records source attribution.

## Evaluation and independent audits

The official evaluation retains its fixed panel and its measured starter.
The existing starter and formal observations predate this audit registration.
The formal control ran L2 alongside L1, L2 and L3. Final evaluation reruns
all three references with the submission on separate four-CPU allocations.
Each full panel covers 3,900 regular cases, 63 stability cases and 80 public
diagnostics. L4 is the theoretical upper bound 1 and the horizon exponent γ is 1.

The audit registration covers five new independent panels. It binds the
reviewed sources, image, generator, input serialization and scientific gates
before measurement. All five panels must pass the complete evaluator, keep
adjacent levels more than 0.005 apart and reproduce L2 within 0.0025.
Earlier audit commitments serve only to exclude reuse. The native evaluation
lineage describes the official panel's history.

- Audit 1 uses panel commitment `578207af0bd99a83309ab366f02ef6fce17bc96fee622154b14393180cbab8c7`.
- Audit 2 uses panel commitment `bbc0b703d54cfc4baa5e053a2d1e5208c0f7725a85acb0d3f9624489771dbf33`.
- Audit 3 uses panel commitment `b32c184b31b3e7723e1f089b0893680d0a4e0a936a59127fcd7f92ae518f6c03`.
- Audit 4 uses panel commitment `f527e487ee6b42d6c798fb90d390e2ff0e6a9694ac7120b49c41c6b206331743`.
- Audit 5 uses panel commitment `a639726ebfb521dcdde1bc7b9596a0755cb800362830891da1031bfa8eae813e`.

The private [preregistered plan](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/resolve/11fe14c50902a285bd825d935564f9e8d7d60005/archives/objects/afa47453c7cddf9bdbe7d09ee0a1e5ae2e34c8b37c03690add8325ee426d1767)
identifies the prospective audits. The [release receipt](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/resolve/b99a97b2b22ddc5ec886e50c0b277648e9ba017e/archives/objects/59d87062d7bb0da135250b52a40521d63ae13252557d4b02a848f802f332d372)
binds those observations, the prior official measurements and the executable
protocol. Private panel roots stay separate from the public source.

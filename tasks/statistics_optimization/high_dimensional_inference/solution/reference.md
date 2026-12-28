# Reference methods

The adopted ladder uses the following complete task recipes. Each source is a
self-contained `candidate.py`; its adjacent `meta.yaml` records citations,
numerical settings, source provenance and signed release identity.

| Rung | Method | Fixed interval inflation | Source SHA-256 |
|---|---|---:|---|
| L1 | Coordinate Javanmard–Montanari directions with certified numerical continuation | 3.15 | `27dae46cc7c8d5b0a7b6871da781b54071182657c61ce7b5af9b39cb35a49eaf` |
| L2 | Nodewise debiased Lasso with common Lasso precision | 1.85 | `3405bc5d53bef32bce6809519f548bd7ce4d194715a450b3716af3699c5c8b9c` |
| L3 | Complete nodewise parent with Catoni projected-score aggregation | 1.85 | `422686669846629efcf8d073671bcaabbb44477f563c61d4ca2b98f20ce07530` |

`solve.sh` copies the selected source to `/app/candidate.py`, defaulting to L3.
All references use the handout's exact empty JSON configuration, `{}\n`, and
the declared Python environment. Final verification reads its private source
copies under `tests/_solution/`, evaluates L1–L3 live on disjoint four-CPU lanes,
and reads the fixed baseline from the signed release receipt. The receipt and
all eight original supporting reports remain in `tests/ladder/artifacts/`.
The [release report](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/resolve/89d430c495811c0dc465cf3c8646455c95eb115b/archives/objects/fb319b570b337edb8565fd8c406fdedcfee8833f52e07d779e3647556f73b1a5) records the
accepted image, formal ordering, five independent audits, loop-test/final
acceptance, timing measurements and their limits.

The direct-loading method under `qualification_controls/human_direct/` remains
a required qualification control. It uses the same JM continuation helper and
empty configuration, with fixed inflation 2.35. Its source SHA-256 is
`b996d61c57c5f5d6ad6fb7440f802f636249b5b216db9cd75180b19f374ff6a7`.
The independent validity/width reference under `validity_reference/` and its
grader copy under `tests/_reference/` retain the frozen width-calibration source.
The original qualification fields in method metadata describe the earlier
source-admission stage; the released status, score binding and signed receipt
record the adopted release.

The common Lasso precision continuation retains the original 220/140 initial
sweep budgets, 40-sweep certificate checkpoints and extra cap of four times the
initial budget. `UNCERTIFIED_AT_CAP` remains a recorded state. JM and Direct
retain their original objectives, penalties, feasibility and primal-dual gates;
their continuation uses the final split-L-BFGS-B dual warm-start and fixed
cyclic coordinate descent with 1,000 sweeps and 20-sweep checkpoints. Cap failure
still raises. L3 retains all eight nodewise directions, six projections, joint
empirical-scale influence and 64 Catoni root rounds.

Scientific context comes from van de Geer et al., Javanmard–Montanari,
Loh–Wainwright, Cai–Guo, Catoni, and Tang–Tang; exact paper identities are in the
method metadata and [task overview](../README.md). The code is a
clean-room task adaptation under the repository's [MIT license](../../../../LICENSE).
Clipping, estimated MAR weighting, repaired-Gram directions, empirical scales
and global width calibration do not automatically inherit a published
finite-sample simultaneous-coverage theorem for the complete procedure.

L3 was authored through Codex collaboration; its source-specific provider model
and reasoning effort remain unattested. The recorded native conversion date is
2026-09-19 UTC. Its
[original authoring record](git:f6d04ca5bde4b316c7c9b97374d9305d91342b24:tasks/math_opt_qf/high_dimensional_inference/solution/L3/PROMPT.md),
earlier candidates, negative experiments and retired signatures remain in the
[pre-cleanup Git tree](git:f6d04ca5bde4b316c7c9b97374d9305d91342b24:tasks/math_opt_qf/high_dimensional_inference).

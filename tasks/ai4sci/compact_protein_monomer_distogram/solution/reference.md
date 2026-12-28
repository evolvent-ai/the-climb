# compact_protein_monomer_distogram: reference methods

The fixed corrected corpus anchors baseline, L1, and L2 as medians across three
full training-and-scoring runs (seeds 0/1/2), and L3 from a full training-and-scoring
evaluation under the standard 5400-second training budget, evaluator, and noise grid.

| Reference | Budget / steps | Full runs | Distogram CE |
| --- | ---: | ---: | ---: |
| baseline | 300 steps | 3 | 1.800659891233777 |
| L1 | 17500 steps | 3 | 0.9175589557496875 |
| L2 | 35500 steps | 3 | 0.6798667516341519 |
| L3 | 5000 s (4 members) | 1 | 0.610222 |

L1 uses the already measured 5300-second recipe guard for its fixed 17500
steps; the verifier retraining limit remains 5400 seconds. Historical
four/five/five-seed measurements used the earlier corpus.

L1 is a clean-room DMPfold-family distogram adaptation. Expected-distance recycling
replaces CNS-mediated coordinate feedback; MSA covariation and pretrained weights
are absent. L2 retains compact pair representations, triangle multiplication,
pair-biased attention and noise conditioning from the Protenix-Mini recipe. The
pair operators originate in AlphaFold2/AlphaFold3; the coordinate diffusion
sampler and protein language model are absent. L3 is a four-member ensemble of
independently trained SE(3)-invariant 12-block triangle-multiplicative pair-stack
denoisers (`c_z=128`, 64-bin RBF distance features, 62-bin all-atom-pair auxiliary
loss, row/column-shared dropout) with heterogeneous multi-scale smoothing,
orientation features, and sequence-mask augmentation, trained within the 5400-second
budget and averaged in probability space (`16,742,016` trainable parameters).
L4 is the analytic cross-entropy infimum of zero, attained only by a hidden-label
oracle; it is not an empirical training result.

The canonical ladder files preserve exact values, source identities and signatures:

- [L1 metadata](../tests/ladder/l1/meta.yaml): single_paper_dmpfold_iterative_distogram. [10.1038/s41467-019-11994-0](https://doi.org/10.1038/s41467-019-11994-0) [Upstream source](https://github.com/psipred/DMPfold/tree/3421b8fb6983f16a88274542626d434484842ee3).
- [L2 metadata](../tests/ladder/l2/meta.yaml): protenix_mini_adapted_pair_distogram. [arXiv:2507.11839](https://arxiv.org/abs/2507.11839) [Upstream source](https://github.com/bytedance/Protenix/tree/2475421477ab414b571149ad4a875c390ff8a35d).
- [L3 metadata](../tests/ladder/l3/meta.yaml): se3_invariant_pair_stack_ensemble (`0.610222`).
- [L4 metadata](../tests/ladder/l4/meta.yaml): L4.

Selected reference implementations remain under `solution/`; `solve.sh` installs
the declared reference into the task image. Retained upstream notices and bundled
licenses continue to apply. Build and replay use the fixed task environment.

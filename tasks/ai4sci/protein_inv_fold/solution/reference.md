# protein_inv_fold: reference methods

Each recorded L1–L3 anchor has **one complete dual-pool evaluation**. Five-seed
600-chain subset diagnostics are distinct experiments and do not constitute five
full evaluations. Historical private folding-service checks remain available in
the archive. The published image has accepted installation, metadata-reader and
private folding-isolation checks; these add no training or dual-pool measurement.

L1 implements ProteinMPNN's message-passing graph encoder and random-order
autoregressive decoder, width 128, three encoder/decoder layers, 48 neighbors,
and 0.2 Å training noise. Two-GPU DDP keeps the global batch at 10,000 residues;
sampling uses temperature 0.1 and eight candidates.

L2 is a budget-constrained MapDiff adaptation: width 128, six-layer denoiser and
mask prior, 30 neighbors, a 0.25 pretraining fraction, 500 diffusion timesteps,
ten sampling steps and 25 dropout trajectories. It lacks the paper's all-atom
SASA features and substitutes a local-frame graph transformer for the mask
prior's Invariant Point Attention. Its task score is not a reproduction of the
paper's headline recovery result.

L3 is an eight-member heterogeneous masked non-autoregressive spatial-graph +
global-Transformer inverse folding ensemble (`model.py`, `train.py`, `sample.py`,
`dataset.py`, `geometry.py`, `config.yaml`) with invariant backbone geometry
features, training-time sidechain auxiliary heads, and 28-step Gumbel iterative
unmasking (two-pool mean `0.704385`: CATH `0.677833`, date-split `0.730936`).
L4 is the definitional composite bound of one.

The historical records distinguish the signed two-pool run from its local
regression. These are their original rounded displays; the canonical metadata
below retains the exact active values and signatures.

| Rung | Signed two-pool record | Local regression |
|---|---:|---:|
| L1 | 0.650664 | 0.650461 |
| L2 | 0.661629 | 0.660736 |
| L3 | 0.704385 | — |

The L1/L2 separation is narrow relative to measured seed variation. L1 and L2
source digests concatenate `model.py`, `train.py`, `sample.py`, then
`config.yaml` as raw bytes without separators; L3 concatenates `model.py`,
`train.py`, `sample.py`, `dataset.py`, `geometry.py`, then `config.yaml` in that
order without separators. Each signature digest identifies the corresponding
two-pool scoring artifact.

The private folding service owns ESMFold weights. Public local folding uses
`lib.fold_client`; scored training and sequence design cannot access either the
private weights or its socket. Release builds retrieve exact accepted CATH and
deposition-date files from immutable HF archives and verify compressed and
decompressed bytes and file modes. The original datesplit JSON and schema
contract are explicitly staged from private HF evidence.

The canonical ladder files preserve exact values, source identities and signatures:

- [L1 metadata](../tests/ladder/l1/meta.yaml): proteinmpnn. [10.1126/science.add2187](https://doi.org/10.1126/science.add2187) [Upstream source](https://github.com/dauparas/ProteinMPNN).
- [L2 metadata](../tests/ladder/l2/meta.yaml): mapdiff_scaled. [10.1038/s42256-025-01042-6](https://doi.org/10.1038/s42256-025-01042-6) [Upstream source](https://github.com/peizhenbai/MapDiff).
- [L3 metadata](../tests/ladder/l3/meta.yaml): masked_non_ar_spatial_transformer_ensemble (`0.704385`).
- [L4 metadata](../tests/ladder/l4/meta.yaml): L4.

Selected reference implementations remain under `solution/`; `solve.sh` installs
L3 by default, or the rung selected by `TASK_SOLVE_RUNG=L1`, `L2` or `L3`, by
copying its `.py` files and `config.yaml` into `/app`. The final verifier retrains from that
source. Retained upstream notices and bundled
licenses continue to apply. Build and replay use the fixed task environment.

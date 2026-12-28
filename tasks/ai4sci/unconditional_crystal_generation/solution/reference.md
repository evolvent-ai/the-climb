# unconditional_crystal_generation: reference methods

The headline metric is **`effective_novel_prototypes` (`N_eff`)**, evaluated on a
joint **5 × 1,024 = 5,120** structure panel drawn from **one fixed trained
artifact** across five fresh generation seeds (not five independent
retrainings):

```text
N_eff = |{af_anon01(x) : x in passed, af_anon01(x) is not None}|
        * COV-R_{3.5, 4.0}(passed -> R)
        * (1 - JSD_elem(passed || R))
```

where `passed` keeps structures that are MatterSim-stable (`E_hull <= 0.1 eV/atom`
with MP2020 corrections against the 845,997-entry Alex-MP reference hull),
**jointly unique across all 5,120 slots**, novel relative to the reference hull,
and **prototype-novel** relative to `MP-20 train` (unseen under both
species-blind `H`-first Niggli primitive + divisor-supercell `StructureMatcher`
and anonymous `spglib` AFLOW-style prototype labels at `symprec = 0.1`,
excluding extreme aspect-ratio cells with `c/a > 5.0` on either the Niggli or
`H`-primitive cell). Final
verification (`verify.py`) evaluates coverage and element JSD against the
withheld `MP-20 test` split (`9,046` structures, stored root-private in
`/inputs/coverage_pool/`); interactive `loop-test` evaluates the same formula
against the public `MP-20 val` split (`9,047` structures) and returns only
`crystal_generation`, `correctness`, and finite `rmsd_mean`. No hard RMSD or
anti-collapse gate is applied (`applies_rmsd_gate = false`,
`applies_anti_collapse_gate = false`).

L1 adapts CDVAE; L2 adapts MatterGen under the task's from-scratch, canonical
MP-20 and fixed-budget (7,200 s fit on 4 × H200) constraints. Upstream source
pins, local modifications, notices and method configurations remain with the
selected source. The paper citations below identify method lineage rather than
equality to paper headline scores.

L3 replaces the retired nonparametric template-substitution reference
(`hull-template-state-radius-one-v1-train-vocab`, which collapsed to `N_eff ~ 0.2`
under prototype novelty) with the restored from-scratch neural periodic
diffusion reference (`mattergen_fixedN_periodic2_globalmix_localpair_ema999`,
44.96M parameters, restored from commit `c8fbd228`). It extends the exact
canonical MP-20 MatterGen baseline with periodic coordinate embeddings, global
mixing, a local-pair auxiliary objective, and terminal EMA (`0.999`), trained
from random initialization under the same 7,200 s, 4-GPU contract and sampled
directly across four devices without oversampling or post-hoc reranking. L4 is
the theoretical upper bound `5120.0` (every requested slot yields a distinct
prototype-novel S.U.N. crystal achieving full reference coverage and zero
element JSD).

The fixed L1, L2 and L3 anchors are 19.7528, 30.2498 and 46.2157.
They use training seed 42 on four L20X GPUs and the five generation seeds
described above. The submission budget and H200 runtime remain unchanged.

The other training seeds are retained in the rung records. Across seeds 42,
43 and 44 the mean N_eff was 39.6877 for L2 and 38.6258 for L3. The fixed
anchors describe the selected artifacts. They do not establish that L3
outperforms L2 on average over training seeds.

The canonical
visible MP-20 registry (`/data/mp20`, 11 columns, `train=27,136`, `val=9,047`)
and the frozen Alex-MP reference hull (`/inputs/reference_pool/reference_hull.gz`,
845,997 entries) preserve their original content revisions and builder SHAs;
`/inputs/coverage_pool/` adds the precomputed pure-`pymatgen`/`spglib`
prototype bank and standardized fingerprint cache without modifying the
reference hull layer.

Current metadata, current spec SHA and original measured-spec SHA have separate
roles. `tests/ladder/source_binding.json` binds both spec files. The build stages
the exact original historical spec as `ladder/measured-spec.json`; its digest is
never replaced by a new installation digest.

The canonical ladder files preserve exact values, source identities and signatures:

- [BASELINE metadata](../tests/ladder/baseline/meta.yaml): overlapping_placement_public_starter.
- [L1 metadata](../tests/ladder/l1/meta.yaml): cdvae_from_scratch_mp20. [arXiv:2110.06197](https://arxiv.org/abs/2110.06197) [Upstream source](https://github.com/txie-93/cdvae).
- [L2 metadata](../tests/ladder/l2/meta.yaml): mattergen_from_scratch_mp20. [10.1038/s41586-025-08628-5](https://doi.org/10.1038/s41586-025-08628-5) [Upstream source](https://github.com/microsoft/mattergen).
- [L3 metadata](../tests/ladder/l3/meta.yaml): mattergen_fixedN_periodic2_globalmix_localpair_ema999.
- [L4 metadata](../tests/ladder/l4/meta.yaml): L4 (`5120.0`).

Selected reference implementations remain under `solution/`; `solve.sh` installs
the declared reference into the task image (vendoring pinned CDVAE for L1 and
pinned MatterGen for L2 and L3). Retained upstream notices and bundled licenses
continue to apply. Build and replay use the fixed task environment.

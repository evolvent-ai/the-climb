# compact_protein_monomer_distogram

**Compact Protein Monomer Distogram**

The Climb task asks an agent to train a compact protein-monomer distogram
predictor from scratch. The submitted training source is retrained on the fixed
public shard and scored on held-out experimental monomers; the editable source,
entrypoint, feedback contract, and resource limits are in
[instruction.md](instruction.md).

## Fixed data and scoring

The data are experimental RCSB/wwPDB protein structures encoded as one polymer
instance from biological assembly 1 (`single_assembly_polymer_v2`). The public
training shard has 2,044 crops. The grader-only holdout has 576 crops, with no
RCSB 40% sequence-cluster overlap with training and no agent-visible labels.
The metric is lower-is-better mean distogram cross-entropy over valid non-self
C-beta pairs at noise levels `[0.8, 1.2, 1.6, 2.0]`. The image exposes
`/data/train` as a pristine copy and `/app/data/train` as the agent's working
copy. Exact HF repositories, revisions, destinations, sizes, and SHA-256 pins
are recorded in the [fixed input manifest](environment/hf-data.json). Formal
ladder values, seed records, signatures, and reference methods are recorded in
the [ladder metadata](tests/ladder/spec.json) and [reference notes](solution/reference.md).

## Credits and licenses

The task author is **The Climb**. Coordinate data and the 40% cluster
split are credited to [RCSB PDB](https://www.rcsb.org/) and
[wwPDB](https://www.wwpdb.org/). The reference ladder cites
[DMPfold](https://github.com/psipred/DMPfold/tree/3421b8fb6983f16a88274542626d434484842ee3)
(Greener, Kandathil, and Jones; GPL-3.0) and
[Protenix-Mini](https://github.com/bytedance/Protenix/tree/2475421477ab414b571149ad4a875c390ff8a35d)
(Gong, Chen, Zhang, Song, Zhou, and Xiao; Apache-2.0); their attribution and
license records remain in the ladder metadata.

[Task configuration](task.toml) · [Reference methods](solution/reference.md)

# unconditional_crystal_generation

**Unconditional Crystal Generation**

Develop an unconditional crystal-generation method for MP-20 from scratch and maximize
the **effective number of novel crystal structure prototypes (`N_eff`)** across a five-seed
(`5 × 1,024 = 5,120`) joint panel, combining thermodynamic stability, joint uniqueness,
Alex-MP hull novelty, strict species-blind prototype novelty against `MP-20 train`,
fingerprint coverage recall (`COV-R`), and atom-weighted elemental balance (`1 − JSD_elem`).
Any fitted state must be built from the permitted training data during the clean run.

Task ID: `unconditional_crystal_generation`.

[Instructions](instruction.md) · [Task configuration](task.toml) ·
[Reference methods](solution/reference.md)

The build materializes the pinned MP-20 visible registry at `/data/mp20`, the MP2020
reference hull registry at `/inputs/reference_pool`, and the root-private MP-20
prototype/coverage cache at `/inputs/coverage_pool` (leaving the 873 MB
`reference_hull.gz` untouched). Final verification computes coverage and elemental balance
against withheld `MP-20 test` (9,046 rows); `loop-test` computes them against `MP-20 val`
(9,047 rows) and returns only `crystal_generation`, `correctness`, and (when finite)
`rmsd_mean`.

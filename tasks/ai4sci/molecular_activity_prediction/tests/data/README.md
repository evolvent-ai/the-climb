# Frozen data and provenance

The runtime uses `blind/train.csv` and `blind/final_test.csv`, verified through
the hash chain in `manifest.json` and `blind/manifest.json`. The public handout
is the identical anonymous training CSV under `environment/data`; its columns
are only `sample_id`, `smiles` and `target`.

| Private source | Issued training rows | Test rows | Paper or data release |
|---|---:|---:|---|
| `agile` | 1,017 | 114 | LANTERN AGILE and the reviewed AGILE follow-up intake |
| `bl_2024` | 112 | 20 | Li et al., [Nature Materials (2024)](https://doi.org/10.1038/s41563-024-01867-3) |
| `jc_2023` | 234 | 36 | Chen et al., [PNAS (2023)](https://doi.org/10.1073/pnas.2309472120) |
| `lm_2019` | 816 | 144 | Miao et al., [Nature Biotechnology (2019)](https://doi.org/10.1038/s41587-019-0247-3) |
| `lumi_2026` | 1,632 | 288 | Xu et al., [author data release](https://doi.org/10.5281/zenodo.17771224) |
| `lx_2024` | 140 | 25 | Xue et al., [Nature Communications (2024)](https://doi.org/10.1038/s41467-024-45422-9) |
| `lx_2024_2` | 230 | 40 | Xue et al., [JACS (2025)](https://doi.org/10.1021/jacs.4c10265) |
| Total | 4,181 | 667 | Seven equally weighted scoring sources |

The training rows cover 4,150 distinct molecular connectivity groups. The
original development rows are included in training. No development set,
source identifier, source-native target or source-conditioned feature is
issued to the agent. The test observations, target strings and group
membership remain fixed; training and test connectivity groups are disjoint.

`blind/train_members.json` records the correspondence to source rows for audit.
`blind/manifest.json` holds the seven training-only target transforms. The
grader reverses each prediction's transform and computes source-native R²,
then takes their unclipped arithmetic mean. Different source target scales are
not interpreted as one common raw assay measurement.

## Retained reconstruction inputs

- `source.csv` and `upstream/{Murcko_scaffold,random}.npy` preserve the pinned
  LANTERN AGILE table and official split indices. Their hashes are checked
  before decoding. The `agile` rows use the indices in `Murcko_scaffold.npy`;
  the random split is an upstream-reader regression fixture. The code/data
  anchor is LANTERN commit `11240f29ef92323649ae60d177b21df77e2d428b`, with the
  retained [MIT notice](licenses/LANTERN_LICENSE.txt).
  Despite its filename, `Murcko_scaffold.npy` holds a sequential split of the
  AGILE table (rows 0-879 / 880-989 / 990-1099), not a scaffold split: the
  second `if` in upstream `utils/data_utils.py::split_data` is not an `elif`, so
  the scaffold assignment it computes is overwritten by the sequential `else`
  branch. Independent evidence: the 1,100 AGILE molecules carry only 6 Murcko
  scaffolds, and all 6 appear in each of `official/{train,dev,final_test}.csv`.
  The split is therefore not scaffold-disjoint. It is also not random: the AGILE
  row order is periodic with period 110, so the trailing rows amount to holding
  out one whole periodic block, which is why `agile` is the least
  neighbour-dense of the seven sources.
- `upstream/agile_followup_v2.json` is the reviewed follow-up intake, including
  source hashes, structure exclusions and target construction evidence.
- `upstream/native_papers_v1.json` preserves the six additional source intakes,
  numeric target strings, source URLs and hashes, paper attribution, licensing
  and row-level limitations.
- `official/`, the top-level native train/dev/test CSVs, `papers/` and `joint/`
  preserve intermediate source-native views. They are used by reconstruction
  and holdout-integrity tests and are never staged into the agent handout.

The LiON and LNPDB-derived targets are secondary curated values. Their original
instrument measurements and some transformation details have not been
independently verified. The LUMI source uses the author-published log2 RLU
values from a CC BY 4.0 Zenodo release; replicate-level lineage has not been
independently verified. Exact retained provenance and exclusions are recorded
in each intake and `papers/*/source.json`.

The offline build commands and construction tests are retained in
Git authoring revision `1a32797d566a60e0e74f4d3f8581b898e92e53e7`,
in the original task scripts directory.
That revision reconstructs all current views from these inputs without network
access and checks exact CSV bytes, native targets, memberships and manifest
hashes. The final task retains the frozen fixtures and runtime integrity checks;
the offline build toolchain stays in the authoring history.

## How close the test molecules are to the training set

These figures use RDKit Morgan fingerprints, radius 2, 2,048 bits, binary
(ECFP4). For each test molecule, `nn` is its Tanimoto similarity to the most
similar training molecule.

| Statistic over the 667 test molecules | Value |
|---|---:|
| Murcko scaffold also present in the training table | 664 of 667 |
| `nn` minimum | 0.615 |
| `nn` median | 0.954 |
| `nn` maximum | 1.000 |

Rows do not carry equal scoring weight. Each source carries 1/7, and within a
source each row's influence on that source's R² is proportional to the squared
deviation of its measured value from the source mean. Under that weighting:

| Band | Rows | Share of rows | Share of scoring weight |
|---|---:|---:|---:|
| `nn` = 1.0 | 247 | 37.03% | 42.37% |
| 0.9 <= `nn` < 1.0 | 251 | 37.63% | 29.69% |
| 0.8 <= `nn` < 0.9 | 144 | 21.59% | 25.81% |
| `nn` < 0.8 | 25 | 3.75% | 2.14% |

So 74.66% of the rows, carrying 72.06% of the scoring weight, have a training
neighbour at similarity 0.9 or above, and structurally novel molecules carry
2.14% of the weight. The task therefore measures in-library screening — rank
and quantify the untested members of a library whose close analogues have been
measured — and does not measure extrapolation to structurally novel chemistry.
Absolute R² values here are not comparable with literature numbers obtained
under scaffold splits or buffered leave-one-cluster-out splits.

A dense neighbourhood does not make the labels retrievable. Copying the measured
value of the nearest training neighbour scores R² = -0.4948 over all 667 rows,
and -0.8425 on the `nn` >= 0.9 band alone; prediction error does not fall as
similarity rises, and the `nn` = 1.0 band carries the largest errors of the four.

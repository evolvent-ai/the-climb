# Gaussian surface reconstruction references

Each submission is fitted independently on 15 DTU objects and one rendering
scene through the fixed `fit`, `extract` and `render` interface. Geometry uses
mean bidirectional Chamfer distance in millimetres, without ICP. The evaluator
retains its upstream culling, observation volume, ground-plane filtering and
20 mm distance exclusion. Missing, failed or over-budget objects contribute
20 mm to the aggregate. Counter rendering is a separate diagnostic.

The production allocation is four strict H100 GPUs, 32 CPUs and 128 GiB memory.
Object workers have 2400 seconds; rendering workers have 3600 seconds. Those
caps include staging, preparation, fitting, extraction/rendering and output
staging. Candidate code runs through the shared executor. The trusted evaluator
uses an independent read-only environment and never supplies geometry ground
truth or held-out RGB to the candidate.

| Source | Five-seed median CD (mm) | Selected recipe |
|---|---:|---|
| Starter | 2.689997 | Gaussian starter in `environment/` |
| L1 | 0.481648 | GeoSVR with development-selected global TSDF extraction |
| L2 | 0.451621 | GSS with native four-voxel TSDF truncation |
| L3 | 0.445902 | GSS with complementary TSDF bands and robust projective refinement |
| L4 | 0 | Exact nonnegative metric lower bound; no runnable rung |

The calibration contains five complete fitting-and-scoring seeds, 0 through 4,
for each of starter, L1, L2 and L3: 20 full runs, each with all 16 scenes.
The anchor is each method's median full-DTU result. Human tie tolerance is
`max(0.005 mm, largest five-seed range of either human method)`, frozen before
the final L3 comparison. The measured L2-to-L3 median gap is 0.005719 mm, only
0.000719 mm above the 0.005 mm tolerance. Starter noise is handled by its
separately calibrated five-seed range. These records do not establish model
rollout difficulty.

L1 and L2 retain their released training schedules and losses. Adapters supply
the seed, resolve general-purpose pretrained resources under `/models`, and
render the fixed cameras. Extraction settings are global object settings.
L3 keeps GSS fitting, merges four- and eight-voxel TSDF surfaces, and performs
three bounded projective updates using fitted training-view depths and cameras.
Its method, configuration and provenance are in `L3/`; the human recipes are
in `L1/` and `L2/`.

`solve.sh` installs a frozen reference for oracle replay. `TASK_ORACLE_RUNG`
selects L1, L2 or L3; final verification refits and scores that source. The
precomputed anchors are read from uniform `tests/ladder/l*/meta.yaml` records.
`tests/ladder/install_binding.json` binds actual current evaluator/executor
bytes separately from original signed provenance. Its runtime evidence manifest
stages exact original records and source for the bounded namespace proof;
historical hashes do not stand in for current installed hashes.

Current installation checks and
the archived scientific measurements retain their separate scopes.

Primary implementations: [GeoSVR](https://github.com/Fictionarry/GeoSVR/tree/44bf7e74471e4cbeb2a11a7f86870208a2861bd1)
and [GSS](https://github.com/HKUST-SAIL/Gaussian-Splatting-with-Stochastic-Solids/tree/23b418c2f0f19b30b251acad6fe13445dae968c7).
Each rung retains its provenance and upstream notices. Dataset/source rights
and retained licenses are described in [the task README](../README.md#credits-and-sources); the data
preparation recipe and broader method comparison live beside the maintenance
tools.

# gaussian_surface_recon

**Gaussian Surface Reconstruction**

Develop a geometry-aware surface reconstruction method from the 3D Gaussian Splatting
starter. Evaluation reruns per-scene training and mesh extraction, measures surface
accuracy, and reports held-out rendering quality.

Task ID: `tasks/gaussian_surface_recon`.

[Instructions](instruction.md) · [Task configuration](task.toml) ·
[Reference methods](solution/reference.md)

## Credits and sources

Task author: **The Climb**.

| Component | Upstream source | Retained terms and notices |
|---|---|---|
| Starter, `environment/method/` | [Inria/MPII Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting/tree/54c035f7834b564019656c3e3fcc3646292f727d) | Gaussian-Splatting License, non-commercial research/evaluation; [original text](environment/method/LICENSE.md) |
| Locked DTU evaluator, `tests/pipeline/eval_geo/` | [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting/tree/335ad612f2e783a4e57b9cbc4d1e167bd599fc98) | Inherited Gaussian-Splatting License; text retained with the starter |
| L1, `solution/L1/` | [GeoSVR](https://github.com/Fictionarry/GeoSVR/tree/44bf7e74471e4cbeb2a11a7f86870208a2861bd1) | [NVIDIA Source Code License for SVRaster](solution/L1/method/vendor/LICENSE), including non-commercial research/evaluation limits, and [inherited Inria license](solution/L1/method/vendor/LICENSE_inria.md) |
| L2 and L3 base, `solution/L2/` and `solution/L3/` | [Gaussian Splatting with Stochastic Solids](https://github.com/HKUST-SAIL/Gaussian-Splatting-with-Stochastic-Solids/tree/23b418c2f0f19b30b251acad6fe13445dae968c7) | Gaussian-Splatting License, retained in each `method/vendor/LICENSE.md` |

CUDA components `diff-gaussian-rasterization` and `simple-knn` retain the
Inria/MPII non-commercial research license; GLM retains MIT/Happy Bunny terms
and `fused-ssim` its MIT license. [Component sources and notices](environment/submodules/README.md)
are retained with the code.

## Data

Scene pools are fetched from private Hugging Face revisions pinned in
[environment/hf-data.json](environment/hf-data.json). Visible data is installed
at `/app/data`; grader data is installed at `/opt/task_grader/assets/hidden`.

- **DTU MVS scans and ground truth:** Jensen et al., CVPR 2014; DTU Robot Image
  Data Sets research/non-commercial terms.
- **Mip-NeRF 360:** Barron et al., CVPR 2022, released by Google Research for
  research use. The task uses reduced-resolution scene subsets.

# CUDA extension sources

The image compiles these extensions into `/app/.venv` with
`TORCH_CUDA_ARCH_LIST=9.0`. `simple-knn` and `fused-ssim` are included here;
`environment/Dockerfile` fetches the rasterizer and GLM at the fixed revisions
below. Their source remains under `/app/submodules` for development.

| Directory | Upstream | Commit |
|---|---|---|
| diff-gaussian-rasterization | graphdeco-inria/diff-gaussian-rasterization (`dr_aa`) | 9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0 |
| diff-gaussian-rasterization/third_party/glm | g-truc/glm | 5c46b9c07008ae65cb81ab79cd677ecc1934b903 |
| simple-knn | camenduru/simple-knn (graphdeco pin) | 86710c2d4b46680c02301765dd79e465819c8f19 |
| fused-ssim | rahul-goel/fused-ssim | 1272e21a282342e89537159e4bad508b19b34157 |

`diff-gaussian-rasterization` and `simple-knn` retain their Inria/MPII
non-commercial research `LICENSE.md`; GLM retains `copying.txt` (MIT/Happy Bunny)
and `fused-ssim` retains its MIT `LICENSE`.

`import diff_gaussian_rasterization` loads the compiled package in `/app/.venv`.
Its renderer's depth channel is expected inverse depth; see
`method/gaussian_renderer/__init__.py`. Rebuild a modified extension into the
same environment before using it.

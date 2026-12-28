# Gaussian surface reconstruction

Develop a per-scene method that reconstructs accurate surfaces from posed
multi-view photographs. The starter uses 3D Gaussian Splatting and depth fusion;
you may replace its representation, training and extraction algorithm. Minimize
equal-weight mean DTU Chamfer distance in millimetres. Held-out rendering
PSNR, SSIM and LPIPS are independent diagnostics.

Edit `/app/method/`, `/app/config.yaml` and supporting source. The fixed
`/app/interface.py` supplies the complete entrypoint and data contract. For each
hidden scene it calls `fit(scene_dir, out_dir, profile)`, then
`extract(out_dir) -> mesh_path` for the `object` profile or
`render(out_dir, cameras_json, write_dir)` for `unbounded`. Write all fitted
state and generated files under `out_dir`. Return one triangle-mesh PLY in the
input COLMAP world coordinates, or one RGB PNG for every supplied camera.
Profiles may use different recipes. Unbounded inputs contain training images
only; skip COLMAP entries whose images are absent and read held-out cameras
from `cameras_json`.

For your final submission, supported source and configuration files are collected
from `/app` and the fixed interface is restored. Your code fits each hidden scene
from scratch. Existing
checkpoints, meshes, renders, top-level data/output directories, binaries and
the venv are not copied as source. Each object scene has a 2,400-second limit for
preparation, fitting, extraction and staging. Each unbounded scene has a
3,600-second limit. Four GPUs process scenes in parallel. Each failed object
scene contributes 20 mm and remains in the denominator. If every object scene
fails, reward is zero. Rendering failures affect diagnostics only.

The locked DTU evaluator applies observation-mask and ground-plane culling,
then averages mesh-to-GT and GT-to-mesh distances without ICP alignment.
Distances at least 20 are excluded from each directional mean, rather than
clipped. Its exact formula and output requirements are in the public interface.
Valid geometry is mapped to a zero-to-four reward with the fixed variability
allowance around the starter.

Workers run offline in isolated source copies with your installed
`/app/.venv` packages. Store general-purpose pretrained resources under
`/models` and load them by absolute path; `/models` is read-only during
scoring. Home caches, `/tmp` and weights elsewhere under `/app` are unavailable.
Set required offline/cache settings in your method code and use `out_dir` for
writable per-scene caches. Train each scene from its provided inputs; benchmark
reconstructions, ground-truth targets and scene-specific special cases are
prohibited. General-purpose priors are allowed within each scene's time cap.

Visible development scenes are `/app/data/object/scan65` and
`/app/data/unbounded/garden`, including their local ground truth.
`/app/eval/dev_eval.py` evaluates them; the interface docstring shows the
fit/extract/render commands. `loop-test submit` performs the same full hidden
scene protocol as your final submission and returns geometry, rendering metrics,
scene-completion/timeout counts and `valid`. Evaluator failures return `ok: false`
with no scores and a nonzero command exit. It can take hours and has an
18,000-second ceiling. There are ten charged submits; failure and cancellation
still consume a call. `loop-test status` and `loop-test cancel` are free. Keep
the session alive and poll for completion. For your final submission, each scene
is fitted again from the captured source
within a 14,400-second (4-hour) total wall, including
setup, all scenes, geometry and rendering evaluation, and cleanup. The per-scene
caps also apply. The final total is shorter than the feedback cap;
the complete method and scoring must fit it.

The environment provides four H100 GPUs, 32 CPUs and 128 GiB RAM. Packages and resources needed offline must be ready
when you finish.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.

# Hidden grader pool layout (gaussian_surface_recon)

AUTHORITATIVE contract between the data-prep stage (`scripts/multimodal_ai/gaussian_surface_recon/DATA.md`,
the private grader input manifest) and the grader — `tests/pipeline/step_3_scorer.py` reads the GT and
checks this layout (`check_layout`), `tests/pipeline/step_2_runner.py` reads the scene inputs. The pool is
baked at docker build to `/opt/task_grader/assets/hidden` (root:0700, bwrap-masked from the jailed
agent); `ORIG_DIR` points at it. Grader-side knowledge only — nothing here is ever surfaced
through loop-test or agent-facing text. Missing required inputs or GT cause an infra error;
the data-preparation sanity check verifies the stricter pool invariants below.

```
hidden/
├── object/                        # DTU scenes — SCENE INPUTS ONLY (what the method may see)
│   └── scan<ID>/                  #   one per spec.dtu_hidden_scans; NO zero-padding (scan24)
│       ├── images/                #   posed RGB, *.png, 1554x1162 (COLMAP-undistorted; mask/cameras stay 1600x1200)
│       ├── mask/                  #   object masks, *.png, sorted order == images/ order
│       ├── cameras.npz            #   IDR-convention: world_mat_%d + scale_mat_%d per image
│       └── sparse/0/              #   COLMAP model (cameras/images/points3D .bin or .txt)
├── object_gt/                     # DTU official GT — NEVER enters a scene worker
│   ├── ObsMask<ID>_10.mat         #   e.g. ObsMask24_10.mat  (no zero-padding; official naming)
│   ├── Plane<ID>.mat              #   e.g. Plane24.mat
│   └── stl<ID3>_total.ply         #   ZERO-PADDED to 3 digits, e.g. stl024_total.ply
│                                  #   (official Points.zip naming, matches the locked eval.py
│                                  #    f'stl{scan:03}_total.ply' path)
├── unbounded/                     # Mip-NeRF-360 scenes — TRAIN-VIEW-ONLY inputs
│   └── <scene>/                   #   one per spec.m360_hidden_scenes (counter @ images_4)
│       ├── images/                #   TRAIN views only (held-out test images REMOVED)
│       ├── sparse/0/              #   full COLMAP model; may reference the missing test images
│       │                          #   (the interface contract requires loaders to skip them)
│       └── test_cameras.json      #   held-out cameras, the interface.py cameras_json schema:
│                                  #   [{name, width, height, fovx, fovy, R (3x3 row-major,
│                                  #     transposed-3DGS world->cam), T (len-3)}]
└── unbounded_gt/                  # held-out GT images — NEVER enters a scene worker
    └── <scene>/
        └── <name>.png             #   one per test_cameras.json entry, 8-bit RGB, exactly
                                   #   (width, height) of its camera entry — the SAME size the
                                   #   agent's render() must produce (locked PSNR/SSIM/LPIPS
                                   #   compares byte-decoded PNGs at this resolution)
```

Invariants the data-prep stage must guarantee:

1. **Scene set == spec.** `object/` holds exactly the scans in `spec.dtu_hidden_scans`
   (full 15-scan split incl. dev scan65); `unbounded/` exactly `spec.m360_hidden_scenes`.
2. **Object mask/camera space is 1600x1200; images ship byte-faithful to upstream.** The
   2DGS release provides COLMAP-undistorted `images/` at 1554x1162, while `mask/` PNGs and
   `cameras.npz` (`scale_mat_/world_mat_`) remain in the IDR 1600x1200 space. The locked cull
   step (vendored 2DGS `evaluate_single_scene.cull_scan`) projects mesh vertices with
   hard-coded W,H = 1600,1200 and consumes ONLY `mask/` + `cameras.npz` — never the training
   image pixels — so the size split is correct by construction (kept as the vendored default;
   see `tests/pipeline/eval_geo/`). `mask/` files sort into the same order as `cameras.npz` indices.
3. **GT naming is byte-exact** as above — `ObsMask<ID>_10.mat` / `Plane<ID>.mat` un-padded,
   `stl<ID:03d>_total.ply` zero-padded. Contents = official DTU SampleSet ObsMask/Plane +
   Points stl, unmodified.
4. **Held-out views only in `unbounded_gt/`.** `unbounded/<scene>/images/` must NOT contain any
   test view (the scene dir is handed to the UNTRUSTED per-scene worker); every
   `test_cameras.json` `name` has exactly one `unbounded_gt/<scene>/<name>.png`.
5. **No extra top-level entries.** The data-preparation sanity check enforces this layout.

The visible dev kit (`/app/data`, the private participant input manifest) mirrors this shape for
`data/object/scan65` + `data/unbounded/garden` — garden's `images/` is train-only with the
held-out views in `test_gt/` alongside `test_cameras.json`, so the dev scene has exactly the
graded shape while still letting the agent compute local rendering metrics.

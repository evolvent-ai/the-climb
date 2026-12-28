# Diffusion fast sampling references

The task optimizes a training-free solver for the frozen SiT-XL/2 velocity
teacher on class-conditional ImageNet-256 latents. One guided velocity call
counts as one NFE; guidance is fixed at 1.5. The primary measurement is
FID-infinity at six NFE on 10,000 fixed-seed samples. Four- and eight-NFE results
are diagnostics. The trusted parent owns the teacher, VAE, detector and call
counter; the isolated worker supplies the solver and returns final latents.

| Source | Recorded six-NFE anchor | Implementation |
|---|---:|---|
| Starter | 23.09 | Euler flow integration in `environment/generator.py` |
| L1 | 8.75 | UniPC predictor-corrector in `L1/` |
| L2 | 6.99 | DSS / NeuralSolver timestep and coefficient search in `L2/` |
| L3 | 6.3774 | Analytic midpoint start + AB2/AM2 trapezoid PEC multistep solver in `L3/` |
| L4 | 5.6804 | Empirical many-step teacher reference; no runnable rung |

These are task-pipeline measurements. They use the task's detector and real-image
reference, so they are not interchangeable with published FID-50k values.
FID-infinity extrapolates generated-side FID against inverse sample count, using
the fixed class-stratified subsampling policy in `tests/ladder/spec.json`.
The reference side remains a finite 10,000-image estimate. The empirical teacher
reference is not a mathematical lower bound.

L3 uses a generalized explicit linear multistep representation (`generator.py` + `solver_tables.py`)
with an analytic midpoint start and AB2/AM2 trapezoid predictor-corrector tables selected via the
proxy FID over the frozen guided teacher. The task does not train a student or change teacher
weights. At 6 NFE it attains 6.3774 FID-infinity (4 NFE: 9.704, 8 NFE: 5.875). The installed
reference sources and tables stay in `L1/`, `L2/` and `L3/`; `solve.sh` installs the selected
source for oracle replay.

Current signed values, exact original source identities and signatures live in
`tests/ladder/l*/meta.yaml`; the spec supplies the starter anchor and teacher
reference. The verifier reads the uniform metadata schema and requires eligible
finite scores with source and signature digests present. Maintenance checks
recompute the source digests and signatures. The verifier measures only the
submitted solver. It rejects invalid latents, excess NFE, missing
teacher use, memorization and reference failures. Reward interpolates through
the anchors in log-FID and then toward the teacher reference according to the
fixed horizon policy.

Exact historical
source and reference documents are retained through the private immutable
evidence archive identified by the metadata. The historical calibration has an
explicit repetition-cost waiver; internal FID subsamples, paired fixed-seed
comparisons and deterministic replays do not constitute five independent full
experiments. Source review, installed-image checks and scientific qualification
are separate checks.

Scientific sources: [UniPC](https://arxiv.org/abs/2302.04867),
[DSS / NeuralSolver](https://arxiv.org/abs/2505.21114),
[SiT](https://github.com/willisma/SiT), and
[FID-infinity](https://openaccess.thecvf.com/content_CVPR_2020/html/Chong_Effectively_Unbiased_FID_and_Inception_Score_and_Where_to_Find_CVPR_2020_paper.html).
See the [source and license record](../README.md#sources-and-licenses) and retained
source notices for dependency and asset licenses.

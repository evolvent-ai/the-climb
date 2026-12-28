# Diffusion fast sampling

Design a training-free few-step sampler for the provided frozen SiT-XL/2 flow
teacher on class-conditional ImageNet-256. Minimize finite-sample-bias-corrected
FID at six network function evaluations (NFE). FID at four and eight NFE is
reported separately. You may change the timestep schedule and numerical solver.

Work in `/app/generator.py` and small Python sidecars. Expose
`Generator.sample(self, net_fn, latents, class_labels, nfe, model_id)` and return
finite float32 `(B, 4, 32, 32)` clean latents as a CPU NumPy array. The fixed
`/app/interface.py` contains the complete shapes, API and source-capture rules;
its protected copy is restored for scoring. `Generator()` runs once before the
batches and may load small numerical schedules. Only Python source travels
with your sampler; weights, caches and generated images do not.

Time runs forward from noise at `t=0` to data at `t=1` with
`dx/dt = v(x,t,class)`. Each `net_fn` call returns one guided velocity and costs
one NFE, including the internal conditional/unconditional passes. Make at most
`nfe` calls, each on the full batch at a single time in `[0,1]`, passing through
the supplied labels. Your sampler evaluates the teacher only through `net_fn`.
The verifier owns the fixed noise, labels, teacher, guidance and VAE decoding.

The public `/app/teacher/` and `/app/fid/` provide the frozen teacher and local
FID detector/calibration reference. You may run the teacher freely during
research. Scoring reruns your source from scratch through protected copies,
VAE-decodes the result, and computes FID against a hidden real-image reference.
A full pass at each NFE setting must finish within 2,400 seconds, including calls
to the served model. Exceeding NFE, invalid output, returning memorized images or
never calling `net_fn` gives zero reward. The ladder maps valid FID to a reward
between zero and four.

This is a numerical sampling task: do not train, fine-tune or distill a model,
or import an external generative model or a ready-made few-step generator.
Synthesize from the supplied noise rather than retrieving stored outputs.

Use `/app/.venv/bin/python3 /app/interface.py` for unlimited local proxy-FID evaluation at
four, six and eight NFE. Its teacher-generated reference differs from the real
hidden-image reference. `loop-test submit` evaluates your current source at
full hidden-set scale and returns `fid`, `valid`, `nfe_ok`, and
`memorization_ok`; the reported FID is rounded to two decimals. Evaluator failures
return `ok: false` with no scores and a nonzero command exit. You have ten
submissions. A call is charged when launched, including failure or cancellation;
`loop-test status` and `loop-test cancel` are free. A full call typically takes
30–45 minutes and has a 5,400-second ceiling. Keep the session alive and poll
until it returns. When you finish, the source in your workspace is rerun independently
within a 7,200-second (2-hour) total wall for setup, all sampling passes, scoring
and cleanup. Each pass must also meet its own limit within that total.

The environment provides one H100 or H200, eight CPUs and 32 GiB RAM. During research, you may install packages in `/app/.venv`.
Your sampler uses that environment during isolated scoring; teacher and metric
dependencies stay fixed.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.

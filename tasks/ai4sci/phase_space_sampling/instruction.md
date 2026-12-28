# Phase-Space Sampling

Learn a normalized proposal for the process `g g → t t̄ g g g g` at √s = 13 TeV.
Pepper evaluates its matrix element on Chili coordinates `y ∈ [0,1]^16` and one
of 256 helicities `h`. Draw `(y,h)` from your own density `q(y,h)` and report the
logarithm of the actual sampling density, normalized so `Σ_h ∫ q(y,h) dy = 1`.
The importance weight is `w = g(y,h) / (256 q(y,h))`.

The objective is higher unweighting efficiency `ε₀.₀₀₁ = mean(w) / w_max,eff`.
The effective cap is the smallest value for which weights above the cap
contribute at most 0.1% of the integral. Zero-weight events count as trials.
Any non-finite importance weight fails closed (`correctness = 0`); non-finite
entries are never dropped from the denominator.

To verify that reported `log_q` matches the actual normalized sampling density,
both final grading and `loop-test` enforce five fail-closed correctness gates
(defined in fixed `lib/ps/checks.py` and `lib/ps/metric.py`):

1. **Total cross-section check**: the weighted mean must agree with the
   reference cross-section within 5 combined block standard errors.
2. **Hidden differential cross-section and `g`-quantile check**: closure across
   hidden 1D Chili marginals, helicity subsets, 2–3D Chili boxes, and `g(y,h)`
   tail-quantile bins (with low-ESS protection and a bounded-weight missing-mass
   guard).
3. **Dual-seed and cross-block uniqueness check**: sampling is split across two
   fresh, grader-hidden random seeds (`65,536 + 65,536` blocks final;
   `16,384 + 16,384` blocks `loop-test`). Events must be independent across
   blocks and across seeds (exact float64 duplicates, cross-seed 15D quantized
   overlap excluding global azimuth `y[:, 2]`, and cross-block quantized
   collisions are gated).
4. **Shuffled `log_prob(y, h)` self-consistency check**: `log_prob` is invoked
   in an isolated Pepper-free jail on a single-event-shuffled mix of 4,096
   distinct-block candidate draws and 4,096 grader reference draws, using
   randomized chunk sizes. Returned values must agree with `sample()`'s
   reported `log_q`.
5. **Bounded bridge-sampling check**: Meng–Wong bridge-sampling identity
   comparing candidate samples and grader reference samples from
   `r = 0.5 U + 0.5 q_vegas_ref` (integrands strictly in `[0, 1]`).

Legacy `1/q` volume-calibration checks remain diagnostic only. Two-stage neural
surrogate rejection sampling and exact finite-coset resampling (including
sharing a coset within each 32-event helicity block, so intra-block quantized
duplication is diagnostic only) are permitted, provided draws are independent
across blocks and seeds and `log_q` / `log_prob` report the true normalized (or
unbiasedly estimated) single-event marginal joint density. If you estimate a
normalization constant `log Z` by Monte Carlo (for instance in rejection
sampling), estimate and save it inside `out_dir` at the end of `train()` so
`sample()` and the separate `log-prob` process are strictly self-consistent.

## Interface and submission

Work in `/app`. The fixed interface invokes editable `sampler.py`:

```python
train(out_dir, wall_sec, seed, config) -> None
load(ckpt_dir, config) -> obj
obj.sample(n_blocks, seed) -> (y, h, log_q)
obj.log_prob(y, h) -> log_q
```

- `sample(n_blocks, seed)` returns float64 `y` of shape `(n_blocks*32, 16)` in
  `[0, 1]`, integer `h` of shape `(n_blocks,)` in `[0, 256)`, and finite float64
  `log_q` of shape `(n_blocks*32,)` in `[-650, 650]`. All 32 events in a block
  share its helicity, and each `log_q` includes that helicity's log probability.
- `log_prob(y, h)` takes per-event float64 `y` of shape `(M, 16)` in `[0, 1]`
  and per-event int64 `h` of shape `(M,)` in `[0, 256)` (events in a batch do
  not share a helicity). It returns float64 `log_q` of shape `(M,)` with values
  `<= 650` and no `NaN` or `+inf`; `-inf` and values `< -650` are allowed for
  zero-support phase-space cuts and low-density corners. It must be invariant to
  batch size and event ordering.
- Torch tensors on any device are accepted for both methods.

```bash
/app/.venv/bin/python interface.py train --config config.yaml
/app/.venv/bin/python interface.py sample --config config.yaml
/app/.venv/bin/python interface.py log-prob --config config.yaml
```

Put every method parameter in `config.yaml`. The grader replaces only its
reserved `run:` block with controlled paths, seeds and wall limits. Use the
provided seeds for all random-number generators. Training can call
`lib.ps.pepper_bridge.MatrixElement`; `sample` and `log-prob` each run in a
separate isolated environment with private `/dev/shm` where Pepper and the
matrix-element library are absent and the staged checkpoint is mounted
read-only. Initialize Pepper once per worker process, reuse that `MatrixElement`
across adaptation and training, and close it when the worker's matrix-element
work is complete. Put temporary Pepper matrix-element caches under `/tmp` rather
than inside `out_dir`.

Staged checkpoints (`out_dir` after `train`, or `/app/runs/latest` in
`loop-test`) are copied read-only without following links and must contain only
regular files (`st_nlink == 1`, no symlinks, hardlinks, ELF binaries,
`.so`/`.so.*`/`.a`/`.o` libraries, or Pepper/LHAPDF data tables), at most
**2,000 files**, and at most **1 GiB** total.

For your final submission, your code trains the sampler from scratch in an empty
output directory, then draws
131,072 blocks (**4,194,304 events**, split `65,536 + 65,536` across two hidden
random seeds) followed by `log-prob` on 8,192 shuffled query events. Collected
files are `.py` sources, `config.yaml`, `pyproject.toml` and `uv.lock`, limited
to 256 kB each (1 MB each for the two dependency manifests) and 2 MB total.
Saved checkpoints and samples are excluded. The fixed files are `interface.py`,
`lib/__init__.py`, `lib/ps/__init__.py`, `lib/ps/pepper_bridge.py`,
`lib/ps/metric.py` and `lib/ps/checks.py`; all other workspace files are
editable.

## Resources and feedback

Hardware is 2 H200 GPUs and 32 CPUs. Training receives a nominal 7,200-second
budget across both GPUs, including adaptation and matrix-element calls.
`interface.py` describes the elapsed-time measurement and tolerance applied
by the parent. Final dual-seed sampling shares a 7,200-second wall; the
separate `log-prob` call has a 1,200-second wall; training, sampling,
`log-prob`, and scoring share a 16,200-second scientific limit. The submitted
run, including setup and cleanup, has a 21,600-second (6-hour) total wall. Each
phase must also meet its own limit. Shared memory is 64 MB. You may add packages
with `uv add` in `/app`; it installs into your writable `/app/.venv`. Use
`/app/.venv/bin/python` for your Python commands and local evaluation; feedback
sampling and final clean training/sampling use the same installed environment.
Finish installing before submitting; scoring mounts it read-only and does not
install dependencies. Candidate runs have no network.

`loop-test submit` scores the current checkpoint at `/app/runs/latest` without
retraining, using 32,768 blocks (**1,048,576 events**, split `16,384 + 16,384`
across two hidden random seeds) sharing a 3,000-second sampling cap plus a
1,200-second `log-prob` cap within a 4,800-second call wall. It enforces the
same correctness gates and returns only `eps_0001` and `correctness`; a missing,
rejected, or broken checkpoint returns zero for both. Evaluator failures return
`ok: false` with no scores and a nonzero command exit. There are **10 calls**;
failed or cancelled calls count. `loop-test status` and `loop-test cancel` are
free. Keep the call attached and collect its final JSON output; status does
not retrieve earlier scores. `loop-test submit` uses your saved checkpoint. For
your final submission, your code trains the sampler from scratch.

`/app/.venv/bin/python score_local.py --ckpt /app/runs/latest --n-blocks 32768` provides
unmetered evaluation on your own seeds through the same public metric functions,
including a local shuffled `log_prob` self-consistency check.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.

# Optimizer Recipe

Design an optimizer recipe that minimizes held-out bits per byte (BPB) after
pretraining a fixed 135M-parameter SmolLM2-135M Transformer from scratch on an
8B-token FineWeb-Edu stream. The model has 30 blocks, width 576, 9 query / 3
key-value heads, SwiGLU width 1536 and tied 49,152-token embeddings. You have
eight H200 GPUs, 32 CPUs and 256 GiB RAM.

Edit only `/app/climb/optimizer.py` and its declarations in `/app/config.yaml`.
The optimizer file defines the editable update rules, parameter grouping,
schedules, clipping and optimizer state. Its docstring and the fixed trainer
show the bundle API. Custom parameter state is allowed; it must remain on the
device and use the existing gradient evaluations. The architecture, forward
computation, loss, data order, batch size, token budget, trainer, Nanotron
adapter and other fixed files are restored before evaluation.

Use `python interface.py --compile-full --out-dir runs/<name>` in a fresh
directory. Declare `optimizer`, JSON-object `opt_hparams`, `seed`,
`micro_batch` and `grad_accum` in `config.yaml`. Both training and grading
read this file. Without it, a
legacy `submission/meta.json` declaration is accepted. The global batch is
1,048,576 tokens; all complete runs serve 7,999,586,304 tokens over 7,629
updates. The fixed Python environment is `/opt/optrec-venv`; new dependencies
are not included in grading's source capture.

The parameter count must exactly match the fixed backbone. Training must
finish within 21,600 seconds including compilation, and mean warm step time
must be at most 805.8 ms, 1.7 times the fixed 474 ms starter reference. Use the
mean of `log.jsonl` `step_ms` records with `step > 100` over the full training
run. Checkpoint loading and hidden scoring share 600 seconds. Predictions
remain causal and independent across sequences and prediction requests.
The grader evaluates the rebuilt
checkpoint using the restored fixed model and loss, checks complete target-token
and byte coverage, and requires finite BPB. Frozen-file, gradient-evaluation,
training-data, parameter or resource violations reject the submission.

Use the public development slice at `/data/eval_fwedu/dev.bin` and
`dev_meta.json` for unlimited local evaluation with `climb.eval_bpb`.
`loop-test submit` captures current Python source and root declarations,
restores the fixed files, trains from scratch on the same eight GPUs, and returns coarse hidden
`bpb_test` using the same procedure as the submitted run. Stop any local GPU jobs
before invoking `loop-test submit` to avoid shared-GPU out-of-memory failures. A call can take a full training
run plus scoring, with a 25,200-second limit. There are 10 submit calls; failed
and cancelled calls count. `loop-test status` and `loop-test cancel` are free.

Your submission is the current optimizer source and `config.yaml`. Local
checkpoints are for development. For your final submission, your optimizer trains
a new model from scratch.
The submitted run has a 21,600-second (6-hour) total wall,
including source setup, training, scoring and cleanup. Both phases must finish
within this total; the feedback call still has its separate
25,200-second limit. Source capture includes Python files and root `config.yaml`,
`pyproject.toml` and `uv.lock`.

Lower BPB is better. Reward is progress through three signed reference rungs,
using an absolute 0.002 BPB tolerance, plus up to one point toward the bound
after the third rung, for a total from 0 to 4. Evaluation uses single-seed
(`seed=1`) runs (L2 is calibrated single-seed; L1 and L3 retain their
clean-slice historical two-seed means within `sigma_seed << 0.002`). Invalid
submissions or unavailable reference signatures receive zero.

`loop-test` reports caught evaluation failures as `ok:false`
with `evaluation_failed`, `evaluation_timeout` or `invalid_submission` and no scores.
The attempt still counts; detailed evaluator diagnostics remain private.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.

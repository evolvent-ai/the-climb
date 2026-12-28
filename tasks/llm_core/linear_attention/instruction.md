# Linear Attention

Design a constant-state sequence mixer that minimizes held-out bits per byte (BPB)
after pretraining from scratch on a fixed FineWeb-Edu token stream. The model uses
a 135M-parameter SmolLM2 skeleton: width 576, SwiGLU width 1536, RMSNorm and tied
49,152-token embeddings. You have eight H200 GPUs, 32 CPUs and 256 GiB RAM.

Edit only `/app/climb/mixer.py` and the declarations in `/app/config.yaml`.
`mixer.py` defines `N_LAYER` (12–36) and `build_mixer(cfg, layer_idx)`. Each mixer
returns `(output, xl)` in parallel mode and `(output, xl, state)` when explicit
state is supplied; its docstring defines the input and cross-layer slot. All
other source, the FLAME/TorchTitan adapters, model, data and training recipe are
fixed and restored before scoring. The installed `/app/vendor/` trees include
the upstream notices and task patches.

Use `python interface.py --out-dir runs/<name>` with a fresh output directory.
Declare seed 1, `micro_batch`, `grad_accum`, `fla_tilelang` (`"0"` or `"1"`) and
optional `compile_mixers` (default false) in `config.yaml`. The fixed global batch
is 1,048,576 tokens; the run serves 7,999,586,304 tokens over 7,629 updates. The
recipe is AdamW (0.9, 0.95), epsilon 1e-8, weight decay 0.01, clipping 1.0 and
peak learning rate 3e-3, with 500 warmup steps and linear WSD decay over the final
20%, using BF16. Compilation counts toward the 13,500-second training limit.

A valid model has at most 134,515,008 + 1.5% parameters and mean warm step time
at most 2.0 times the fixed starter timing. Predictions must be causal and
independent across batch rows and prediction requests. Fresh-process segmented
execution must match the scored computation within relative error 0.05, using
only explicit state. Complete serialized state is limited to 512 KiB per layer
per sequence, normalized by batch size, at both batch 16 and batch 1. Hidden
scoring and causal audits share 600 seconds; the trained-state gate has a
separate 900-second limit. The complete supported state types, serialization
limits, intervention tests and numerical acceptance rules are documented in the
fixed `/app/interface.py` docstring. Frozen-file, model, budget or contract
violations reject the submission.

For unlimited development, use `/data/eval_fwedu/dev.bin` and `dev_meta.json`,
`python -m climb.eval_bpb --help`, and the local state diagnostic documented by
`python -m climb.contract --help`. The latter runs in one process; the grader
also checks fresh-process state transfer and the complete serialized payload.

`loop-test submit` captures the current source and declarations, trains from
scratch, and returns coarse hidden BPB using the same procedure as the submitted run.
It can take the full training and scoring budgets, with a 16,200-second call
limit. There are 10 submit calls; failed and cancelled calls count.
`loop-test status` and `loop-test cancel` are free. Submit source and
`config.yaml`; saved development checkpoints are not graded. For your final
submission, the model is trained from scratch in a separate run.
Its 21,600-second (6-hour) total wall includes source setup,
training, scoring, contract checks and cleanup; each phase must also meet its
own limit. Source capture, fixed-file restoration and exact declaration
handling are described in `/app/interface.py`.

Lower BPB is better. Reward is progress through three signed reference rungs
with an absolute 0.002 BPB tolerance, plus up to one point toward the bound after
the third rung, for a total from 0 to 4. Invalid submissions or unavailable
reference signatures receive zero.

Evaluation failures may return `ok:false` from `loop-test`
with `evaluation_failed`, `evaluation_timeout` or `invalid_submission` and no scores.
The attempt still counts; detailed evaluator diagnostics remain private.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.

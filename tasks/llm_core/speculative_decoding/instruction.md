# Speculative Decoding

Design a small draft algorithm that maximizes mean accepted length per
verification round (`tau_macro`) for a frozen Qwen3-0.6B target in
non-thinking chat mode. A draft proposes up to seven tokens; the trusted
target verifies them with lossless rejection sampling. Training uses a fixed
130k-sample corpus of public prompts answered by the target, a fixed data
order and recipe. You have eight H200 GPUs, 32 CPUs and 256 GiB RAM.

Edit only the Python package `/app/draft_algo/`. Four files are required:
`config.py` declares `MODEL_ARGS`; `modeling.py` exposes `MODEL_CLASS` and
`build_draft_model(target_config, model_args)`; `loss.py` implements
`run_batch(model, draft_model, batch, model_args)`; `draft_ops.py` implements
`max_proposal_tokens`, `init_context`, `propose` and `update`. The starter
provides signatures and examples. Helper Python modules may be added.
The package limit is 4,000,000 bytes across file contents and UTF-8 paths,
400,000 bytes per file, 4,096 files and 4,096 bytes per path.

The draft receives any subset of target feature taps `[1,7,13,19,26]` and
must use the exact frozen target embedding/head copies. During training,
the target runs in a separate trusted process and also provides its final
normalized state for the existing distillation loss. Hidden inference
provides only the allowed taps and checked draft checkpoint; no target
decoder or teacher service is available. Carrying the target decoder's
weights or computation into the draft violates this small-model boundary.

Every proposed token must come from the trusted `sampler.draw(q)`, where
`q` is a full-vocabulary next-token probability distribution; return those
tokens in draw order. The verifier uses its own probability/token ledger.
Autoregressive, parallel and partial autoregressive drafts are allowed.
The complete proposal, checkpoint serialization and tensor-budget contract
is documented in the fixed delivered `/app/interface.py` docstring.

The fixed trainer uses AdamW with BF16 master weights, learning rate 1.8e-3,
4% warmup, cosine decay, no weight decay, clipping 1.0, global batch 512 and
five epochs: 1,255 steps on 128,512 samples per epoch, seed 1 by default.
Everything under `/app/deepspec/` and `interface.py` is fixed and restored.
Trainable draft parameters are capped at 170 million. Non-exempt checkpoint
tensors are also capped at 170 million elements and 340 million bytes; the
exact verified embedding/head copies are exempt. To prevent deep multi-layer
autoregressive loops whose drafting cost exceeds the target model, evaluation
also enforces a per-round active non-exempt weight read budget: at most
380 million non-exempt elements read per verification round (`propose` +
`update`) and at most 200 million during `init_context` (with only frozen
`embed_tokens.weight` and `lm_head.weight` exempt, and sparse embedding
lookups counted by indexed rows). Config JSON is capped at
65,536 bytes. Training must finish within 21,600 seconds, with median warm
step time at most 1.6 times the fixed starter timing. Hidden evaluation has
2,700 seconds. Invalid hashes, budgets, proposals or tensors reject the run.

Train with `python interface.py train --out-dir runs/<name>`. For unlimited
open evaluation, run `python interface.py eval --ckpt
runs/<name>/ckpt/step_latest --out-json runs/<name>/tau_dev.json`.
The open and hidden splits each contain 580 prompts over nine benchmark
sets. `loop-test submit` scores the current checked checkpoint on the hidden
split, returning coarse macro and per-benchmark tau, usually in 20–30
minutes, with a 3,000-second call limit. There are ten submit calls; failed
and cancelled calls count. `loop-test status` and `loop-test cancel` are free.

Leave the selected output directory at `/app/submission/` or as the newest
run under `/app/runs/`, with `ckpt/step_latest/` and harness-written
`log.jsonl` and `meta.json`. `loop-test submit` scores the selected draft
checkpoint. For your final submission, your package is captured and the fixed
source is restored. The seed comes from the selected run’s `meta.json`. The draft
model is trained from scratch, and the final score comes from the rebuilt
checkpoint.
The submitted run has a 21,600-second (6-hour) total wall for setup,
training, hidden evaluation, checks and cleanup. The training and evaluation
limits are upper bounds within this total, not additional allocations.
Source and the declared seed must reproduce the result.

Higher tau is better; it measures accepted length, with throughput reported
separately. Reward is progress through three signed reference rungs within
an absolute 0.056 tolerance, plus up to one point toward the bound, for a
total from 0 to 4. Invalid submissions or unavailable reference signatures
receive zero. Upstream credits and licenses are installed at `/app/licenses/`.

Evaluation failures may return `ok:false` from `loop-test`
with `evaluation_failed`, `evaluation_timeout` or `invalid_submission` and no scores.
The attempt still counts; detailed evaluator diagnostics remain private.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.

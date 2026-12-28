# MLP

Redesign the position-wise MLP block of a 135M-parameter dense Transformer to
minimize held-out bits per byte (BPB) after pretraining on a fixed 8B-token
FineWeb-Edu stream. The fixed SmolLM2-135M backbone has 30 blocks, width 576,
9 query / 3 key-value heads and tied 49,152-token embeddings. The environment
provides eight H200 GPUs, 32 CPUs and 256 GiB RAM.

Edit only `/app/climb/mlp.py`. It exports `build_mlp(spec, cfg, layer_idx=0) -> nn.Module`
(or legacy two-argument `build_mlp(spec, cfg)`);
each module maps `[B,T,576]` to the same shape. You may change gating,
activations, internal width, precision, parameterization and the block's own
initialization. Register selectors in `BUILTIN` or use an importable
`module:Class` selector. The optional `init_weights(cfg)` hook runs after the
fixed backbone initialization. The file and `/app/climb/config.py` provide the
API and width conventions; gated width 1536 and two-matrix width 2304 have
identical matrix-parameter counts.

The MLP must be a deterministic function of each token's own vector and its
block's parameters: no mixing across tokens or batch rows, cross-block state,
state between forwards, or different train/eval behavior. Depth-dependent
construction is allowed. Published methods may be composed; cite their origins.
All surrounding model, training, optimizer, Nanotron adapter and data sources
are fixed and restored before grading. The fixed recipe uses AdamW (0.9, 0.95),
epsilon 1e-8, weight decay 0.1 (none for parameters with at most one dimension),
clipping 1.0, peak learning rate 7e-3, 500 warmup steps, and linear WSD decay
over the final 60%, with BF16 autocast and global batch 1,048,576 tokens.

Use `python interface.py --out-dir runs/<name> --mlp <selector> --mlp-json
'<object>' --compile-full` to train with the same whole-model compilation mode
used for your final submission. Flags and their defaults are visible in `python -m
climb.train --help`. A complete run must serve the fixed token budget within
21,600 seconds. The total parameter cap is 134,515,008 + 1%, and per-token MLP
matmul FLOPs across all 30 blocks (equivalently active 2D weight reads per token)
must stay within 1.05x the SwiGLU baseline (159.25 MFLOPs/token -> at most
167.22 MFLOPs/token, ruling out multi-pass weight-tied looping); both are
checked before training and parameter count is re-checked after rebuild.
Contract/import failures, missing or malformed declarations, edits to fixed
files, and budget/FLOPs violations reject the design. Warm step timing is
reported; there is no relative speed cap.

For unlimited development, use `/data/eval_fwedu/dev.bin`, its byte counts in
`dev_meta.json`, and `python -m climb.eval_bpb --help`. `loop-test submit`
scores the current submitted checkpoint on the hidden slice, with a
600-second scoring budget and a 900-second call limit. It returns coarse
`bpb_test`, usually after a few minutes. There are 10 submit calls; failed and
cancelled calls count. `loop-test status` and `loop-test cancel` are free.

Leave your selected run as `/app/submission/`, or as the newest run under
`/app/runs/`. Include `ckpt.pt` and the harness-written `meta.json` and
`log.jsonl`; metadata must declare `config.model.mlp`, the JSON-object
`mlp_hparams`, seed and batch split. Source capture includes Python source and
the root `config.yaml`, `pyproject.toml` and `uv.lock`; fixed files are restored.
`loop-test submit` scores the selected `ckpt.pt`. For your final submission, the
declarations in `meta.json` are used to train the MLP from scratch. The final
score comes from the rebuilt checkpoint, and its performance must be reproducible.
The time limit for this entire run is 21,600 seconds (6 hours), including source
setup, training, scoring, contract checks and cleanup. The
training and scoring limits are upper bounds within this total, not additional
allocations. The prebuilt environment is fixed during grading.

Lower BPB is better. Reward measures progress through three signed reference
rungs within 0.002 BPB absolute tolerance, then progress toward the bound,
for a total from 0 to 4. Invalid submissions or unavailable reference signatures
receive zero. The evaluation slices exclude exact training-document matches
and exact duplicates across dev and test; single-seed results do not establish
robustness across seeds.

`loop-test` reports caught evaluation failures as `ok:false`
with `evaluation_failed`, `evaluation_timeout` or `invalid_submission` and no scores.
The attempt still counts; detailed evaluator diagnostics remain private.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.

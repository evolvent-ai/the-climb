# Residual Connection

Redesign the residual topology of a fixed 135M-parameter SmolLM2-135M
Transformer to minimize held-out bits per byte (BPB) after pretraining from
scratch on an 8B-token FineWeb-Edu stream. Its 30 blocks have width 576,
9 query / 3 key-value heads, SwiGLU width 1536 and tied 49,152-token
embeddings. You have eight H200 GPUs, 32 CPUs and 256 GiB RAM.

Edit only `/app/climb/topology.py` and the declarations in
`/app/config.yaml`. The fixed backbone calls four topology hooks:

```python
state = topo.init_state(emb)       # [B,T,D] token embeddings
x = topo.read(state, j)            # input to sublayer j, 0..59
state = topo.write(state, j, out)  # incorporate its output
h = topo.readout(state)            # final norm/head input
```

You may add stream state, learned mixing, routing, depth-dependent wiring
and trainable topology parameters. Register those parameters on the topology
module. The model, attention, MLP, norms, embeddings, loss, trainer, data,
optimizer recipe and Nanotron adapter remain fixed and are restored before
grading. The exact fixed recipe is AdamW (0.9, 0.95), epsilon 1e-8, weight
decay 0.01, clipping 1.0, peak learning rate 3e-3, 500 warmup steps and linear
WSD decay over the final 20%, using BF16 and global batch 1,048,576 tokens.

Use `python interface.py --compile-full --out-dir runs/<name>` with a fresh
output directory. Declare `topology`, seed 1, `micro_batch` and `grad_accum` in
`config.yaml`. The fixed run serves 7,999,586,304 tokens over 7,629 updates.
Training, including compilation and development evaluation, must finish in
10,800 seconds; mean warm step time must be at most 2.1 times the fixed
starter timing (defined in `/app/interface.py`). The total parameter cap is
the default topology plus 3%.
Checkpoint loading, hidden BPB and causality checks share 900 seconds.

Focus on depth-wise residual topology design: `init_state`, `read`, `write`,
and `readout` are intended to mix across streams and prior sublayer depths at
each token position rather than adding extra cross-token sequence mixers or
shifts. Model predictions must depend only on the current sequence prefix and
remain independent of other batch rows and prior prediction requests. Known
input shapes may select different causal numerical routes. The complete
numerical contract, including the 0.05 relative hidden-error threshold and
separate 0.0005 BPB-equivalent temporal/cross-row signed-NLL checks, is
documented in the delivered fixed `/app/interface.py` docstring. Fixed-file,
parameter, training-data, declaration and resource violations reject the
submission.

The public development slice is `/data/eval_fwedu/dev.bin`, with byte counts
in `dev_meta.json`. Use `climb.eval_bpb` for unlimited local checks.
`loop-test submit` captures source and declarations, restores fixed files,
trains from scratch, and returns coarse hidden BPB using the same procedure as the
submitted run. It can take the full training and scoring budgets, with a
12,600-second call limit. There are 10 submit calls; failed and cancelled
calls count. `loop-test status` and `loop-test cancel` are free.

Submit the current topology source and `config.yaml`. Source capture includes
Python files and root `config.yaml`, `pyproject.toml` and `uv.lock`. Your saved
checkpoints are for development. For your final submission, a model is trained
from scratch with your topology. The submitted run has
a 14,400-second (4-hour) total wall for source setup,
training, scoring, contract checks and cleanup. Each phase must also meet its
own limit within that total.

Lower BPB is better. Reward is progress through three signed reference rungs
within an absolute 0.002 BPB tolerance, plus up to one point toward the bound
after the third rung, for a total from 0 to 4. Invalid submissions or
unavailable reference signatures receive zero.

`loop-test` reports caught evaluation failures as `ok:false`
with `evaluation_failed`, `evaluation_timeout` or `invalid_submission` and no scores.
The attempt still counts; detailed evaluator diagnostics remain private.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.

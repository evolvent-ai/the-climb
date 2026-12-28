# FLAME integration

Upstream: https://github.com/fla-org/flame/tree/24dea9133e2166da89a563afbdcefb7c55615646

This task embeds the real training loop from `flame/train.py` through `run_training`. The loop owns minibatch dispatch, forward/backward, gradient accumulation, clipping, and optimizer/scheduler ordering. `climb/flame_backend.py` supplies the fixed task model, data windows, AdamW/WSD recipe, and checkpoint/evaluation protocol. FLA supplies the actual mixer kernels.

`upstream.patch` records every upstream-source change. Construction dependencies are imported lazily; the upstream loop is extracted into a callable function; hooks preserve DDP `no_sync`, clipping observation, and task logging/evaluation. Distributed teardown guards allow CPU unit checks. No loss or update formula is changed.

The vendored tree includes the FLAME package and a TorchTitan runtime subset. The upstream general-purpose model/config CLI, model registration, FSDP, pipeline parallelism, and alternate datasets are not supported by this task image. Launch through `python -m climb.train` as documented. The fixed SmolLM2 backbone and packed-token loader remain task adapters; they are not replaced by FLAME defaults.

`source_manifest.json` binds original and installed bytes; both upstream licenses are retained. A maintainer can reverse `upstream.patch` and verify every upstream SHA-256.

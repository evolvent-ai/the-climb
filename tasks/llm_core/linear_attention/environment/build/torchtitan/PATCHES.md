# TorchTitan runtime subset

Upstream: https://github.com/pytorch/torchtitan/tree/0b44d4c437c424b6bf719661c0eb4283dc4068bc

This is the revision explicitly recommended by the pinned FLAME README. Only the distributed/profiling/logging helpers and their source dependencies needed by the embedded loop are included. Automatic model/quantization registration is disabled, optional configuration and attention imports are lazy, and profiling annotations are postponed. These changes avoid pulling unrelated models and dependencies into the task.

The task calls the upstream `ParallelDims`, `get_train_context`, and `clip_grad_norm_` implementations. Pure DDP is used with the original task model; native TorchTitan model construction, FSDP, and PP are outside this adapter. `upstream.patch` and `source_manifest.json` record all changes and original hashes.

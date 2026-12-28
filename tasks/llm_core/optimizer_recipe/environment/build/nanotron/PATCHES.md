# Nanotron source provenance

Official repository: https://github.com/huggingface/nanotron
Commit: `a1d47c7ef0f2442a25871e9d5aa4105313d1c37a` (Apache-2.0; LICENSE included).

The full upstream Python package is vendored. Four import-only compatibility
patches defer optional native Llama/Qwen/Starcoder kernels, FlashAttention layer
norm, ring-attention kernels, and grouped-GEMM until the relevant model/kernel is used. Their computation
is unchanged. `DistributedTrainer.train`, `DistributedTrainer.training_step`,
the 1F1B pipeline engine, DDP utilities and parallel context are unmodified.

`climb/nanotron_backend.py` supplies the frozen benchmark model, optimizer bundle,
fixed-order data, evaluation and checkpoint format to the upstream trainer.
CPU initialization, FP32 parameter storage, BF16 autocast, physical parameter
layout and all method-specific schedules remain benchmark-owned. Only data
parallelism is enabled; TP/PP/CP/EP are 1. Native Nanotron model construction,
optimizer defaults and BF16 parameter conversion are intentionally not used.

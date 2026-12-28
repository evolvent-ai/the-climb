"""Correctness-first Muon quintic Newton-Schulz starter.

This is the textbook iteration written the obvious way: BF16 eager PyTorch, no
fusion, and no attempt to notice that a tall operand should be worked on from
its short side.  It clears the quality gate but leaves most of the performance
on the table.

Agents may replace this Python implementation with Triton, CUDA, or CuTe DSL,
but must preserve ``run(M) -> (O,)`` and the BF16 output contract.
"""
from __future__ import annotations

import torch


@torch.no_grad()
def run(M: torch.Tensor):
    if M.ndim != 2 or M.dtype != torch.bfloat16:
        raise ValueError("M must be a two-dimensional BF16 tensor")
    X = M / M.norm().clamp_min(1e-7)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(5):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return (X,)

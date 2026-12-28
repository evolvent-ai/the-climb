"""Grader-only Dao-AILab L1 wrapper; the compiled package is staged per leg."""
from __future__ import annotations

import math
import os
import sys

import torch

_VENDOR = os.environ.get("TASK_FHT_VENDOR", "/opt/task_grader/vendor")
sys.path.insert(0, os.path.join(_VENDOR, "dao"))
from fast_hadamard_transform import hadamard_transform
from fast_hadamard_transform.fast_hadamard_transform_interface import (
    hadamard_transform_28N,
)


@torch.no_grad()
def run(x: torch.Tensor):
    d = x.shape[-1]
    scale = 1.0 / math.sqrt(float(d))
    transform = hadamard_transform if d & (d - 1) == 0 else hadamard_transform_28N
    return (transform(x, scale=scale),)

"""Grader-only HadaCore B200 L2 wrapper for the pinned SM100 port."""
from __future__ import annotations

import os
import sys

import torch

_VENDOR = os.environ.get("TASK_FHT_VENDOR", "/opt/task_grader/vendor")
sys.path.insert(0, os.path.join(_VENDOR, "hadacore"))
import faster_hadamard_transform


@torch.no_grad()
def run(x: torch.Tensor):
    d = x.shape[-1]
    if d & (d - 1) == 0:
        return (faster_hadamard_transform.hadamard_transform(x, inplace=False),)
    return (faster_hadamard_transform.hadamard_transform_28N(x, inplace=False),)

"""EDITABLE - your sampler. This starter is the untouched Chili parametrisation:
uniform random numbers, uniform helicity choice. It is a valid proposal (its
weights integrate to the cross-section) with a dreadful unweighting efficiency,
because every Chili random number is drawn flat while the matrix element is
peaked over many orders of magnitude.

The two entry points the fixed interface.py calls are ``train`` and ``load``;
everything else in this file is yours to replace. Any helper module you add
next to this file is collected with the submission (source only - see
instruction.md for the size limits).

During ``train`` the matrix element is available:

    from lib.ps.pepper_bridge import MatrixElement
    me = MatrixElement(device_id=0)           # one session per GPU
    g = me.evaluate(y, h)                     # reference weights for your proposals
    w = me.weights(y, h, log_q)               # importance weights g / (256 q)

During ``sample`` it is not, by construction.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from lib.ps.pepper_bridge import BLOCK, DIM, N_HEL


def train(out_dir: str, wall_sec: float, seed: int, config: dict) -> None:
    """The starter learns nothing; it records that it ran so `load` has a checkpoint."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "sampler.json"), "w") as f:
        json.dump({"kind": "chili_uniform", "seed": int(seed),
                   "note": "starter: uniform Chili random numbers, uniform helicity"}, f)


class UniformSampler:
    """q(y, h) = 1/256 on [0,1]^16 x {0..255}: the identity remap."""

    def __init__(self, config: dict):
        self.config = config

    def sample(self, n_blocks: int, seed: int):
        rng = np.random.default_rng(int(seed))
        n = n_blocks * BLOCK
        y = rng.random((n, DIM), dtype=np.float64)
        h = rng.integers(0, N_HEL, size=n_blocks, dtype=np.int64)
        log_q = np.full(n, -math.log(N_HEL), dtype=np.float64)
        return y, h, log_q

    def log_prob(self, y, h):
        del h
        return np.full(len(y), -math.log(N_HEL), dtype=np.float64)


def load(ckpt_dir: str, config: dict):
    path = os.path.join(ckpt_dir, "sampler.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no sampler checkpoint under {ckpt_dir}")
    return UniformSampler(config)

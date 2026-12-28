"""L1 reference: adaptive importance-sampling grid (Pepper's built-in optimiser).

train()  runs Pepper's phase-space optimisation - a separable piecewise-linear
         grid on the 16 Chili random numbers plus helicity-selection weights,
         adapted over n_iter iterations against the matrix element - and leaves
         the grid + weights under out_dir.
load()   returns the grid as a proposal: x ~ U, h ~ p_v per block, y = psi(x),
         log q = log p_v(h) - log J(x). No matrix element needed to sample.
"""
from __future__ import annotations

import json
import os
import time

import torch

import vegas


def train(out_dir: str, wall_sec: float, seed: int, config: dict) -> None:
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    cfg = (config or {}).get("vegas", {}) or {}
    n_iter = int(cfg.get("n_iter", 15))
    batch = int(cfg.get("batch_size", 131072))
    device = 0 if torch.cuda.is_available() else 0
    grid, hel = vegas.run_pepper_vegas(out_dir, device_id=device, seed=int(seed), n_iter=n_iter,
                                       batch_size=batch)
    with open(os.path.join(out_dir, "sampler.json"), "w") as f:
        json.dump({"kind": "pepper_vegas", "n_iter": n_iter, "seed": int(seed),
                   "grid": os.path.relpath(grid, out_dir), "helicity": os.path.relpath(hel, out_dir),
                   "train_sec": round(time.perf_counter() - t0, 1)}, f, indent=1)


def load(ckpt_dir: str, config: dict):
    if not os.path.isfile(os.path.join(ckpt_dir, "sampler.json")):
        raise FileNotFoundError(f"no L1 checkpoint under {ckpt_dir}")
    return vegas.VegasSampler(ckpt_dir, device="cuda:0" if torch.cuda.is_available() else "cpu")

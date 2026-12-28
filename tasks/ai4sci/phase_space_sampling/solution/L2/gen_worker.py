"""Per-GPU generation worker for the flow sampler (spawned by cnf.generate_blocks).

Forward-mode AD (the exact divergence) keeps a process-global level stack, so two
threads integrating on two GPUs at once collide ("no level exists"); one process
per GPU is the clean way to use both cards in the sample phase.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cnf  # noqa: E402


def main(rank: int, dev: int, ckpt_path: str, n_blocks: int, ode_steps: int, chunk: int, seed: int,
         out_path: str, check_steps: int = 0, refine_steps: int = 0, refine_frac: float = 0.01,
         refine_abs: float = 0.1) -> None:
    torch.cuda.set_device(dev)
    device = torch.device(f"cuda:{dev}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = cnf.build_model(ck["arch"])
    model.load_state_dict(ck["state"])
    model = model.to(device).eval()
    p = ck["p_model"].double().to(device)
    cdf = torch.cumsum(p, 0)
    g = torch.Generator(device=device)
    g.manual_seed((int(seed) * 7919 + dev * 104729 + 17) & ((1 << 63) - 1))
    if n_blocks == 0:
        np.savez(out_path, y=np.zeros((0, cnf.DIM)), h=np.zeros((0,), dtype=np.int64), log_q=np.zeros((0,)))
        return
    u = torch.rand(n_blocks, dtype=torch.float64, device=device, generator=g)
    hb = torch.searchsorted(cdf, u, right=True).clamp_(0, cnf.N_HEL - 1)
    h = hb.repeat_interleave(cnf.BLOCK)
    y, lq, info = cnf.sample_adaptive(model, n_blocks * cnf.BLOCK, h, ode_steps, device, chunk, generator=g,
                                      check_steps=check_steps, refine_steps=refine_steps,
                                      refine_frac=refine_frac, refine_abs=refine_abs)
    lq = lq + torch.log(p[h])
    tmp = out_path + ".tmp.npz"
    np.savez(tmp, y=y.cpu().numpy(), h=hb.cpu().numpy(), log_q=lq.cpu().numpy())
    os.replace(tmp, out_path)
    print(json.dumps({"device": dev, **info}), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]), int(a[1]), a[2], int(a[3]), int(a[4]), int(a[5]), int(a[6]), a[7],
         int(a[8]) if len(a) > 8 else 0, int(a[9]) if len(a) > 9 else 0,
         float(a[10]) if len(a) > 10 else 0.01, float(a[11]) if len(a) > 11 else 0.1)

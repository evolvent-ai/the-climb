"""Nanotron trainer adapter. Launch: torchrun --standalone --nproc_per_node=N -m climb.train [args].

The recipe (optimizer, schedule, batch, token budget) is fixed across all
topology arms; hyperparameters are tuned on the baseline only. Metrics are
written by this harness to meta/log files — those files, not narration, are
the record of a run.
"""
import argparse
from dataclasses import asdict, replace
import json
import math
import os
import time
import hashlib

import torch
import torch.distributed as dist

from .config import TrainConfig, ModelConfig
from .model import GPT
from .nanotron_backend import TaskTrainer, register_parameters
from .topology import build_topology
from .data import TokenStream, FixedOrderBatches, eval_windows, load_meta


def lr_at(step, total_steps, cfg: TrainConfig):
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    if cfg.schedule == "wsd":
        # SmolLM2: stable at peak, then linear decay to 0 over the final decay_frac
        decay_start = int(total_steps * (1.0 - cfg.decay_frac))
        if step < decay_start:
            return cfg.lr
        return cfg.lr * (total_steps - step) / max(1, total_steps - decay_start)
    frac = (step - cfg.warmup_steps) / max(1, total_steps - cfg.warmup_steps)
    floor = cfg.lr * cfg.min_lr_ratio
    return floor + 0.5 * (cfg.lr - floor) * (1 + math.cos(math.pi * frac))


@torch.no_grad()
def dev_bpb(model, cfg: TrainConfig, device, world, rank):
    # The original module avoids separate cold eval and partial-batch graphs.
    # Dev is observational: it does not modify parameters or the RNG stream.
    model = getattr(model, "_orig_mod", model)
    stream = TokenStream(cfg.dev_bin)
    meta = load_meta(cfg.dev_meta)
    model.eval()
    nll = torch.zeros((), dtype=torch.float64, device=device)
    ntok = torch.zeros((), dtype=torch.float64, device=device)
    for x, y in eval_windows(stream, cfg.model.seq_len, cfg.micro_batch, world, rank):
        x, y = x.to(device), y.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, n = model(x, y)
        nll += s.double()
        ntok += n.double()
    if world > 1:
        dist.all_reduce(nll)
        dist.all_reduce(ntok)
    model.train()
    bpb = nll.item() / (math.log(2) * meta["n_bytes"])
    return bpb, nll.item() / max(ntok.item(), 1.0)


def code_hash(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


class FixedAdamW:
    """The unchanged residual-task AdamW update, exposed to Nanotron."""
    def __init__(self, model, optimizer, cfg, total_steps):
        self.model, self.opt, self.cfg, self.total_steps = model, optimizer, cfg, total_steps

    def zero_grad(self):
        self.opt.zero_grad(set_to_none=True)

    def step(self, step):
        lr = lr_at(step, self.total_steps, self.cfg)
        for group in self.opt.param_groups:
            group["lr"] = lr
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        if torch.isfinite(norm):
            self.opt.step()
        return {"lr": lr, "grad_norm": float(norm)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topology", default="baseline")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--schedule", default="wsd", choices=["wsd", "cosine"])
    ap.add_argument("--total-tokens", type=float, default=8e9)
    ap.add_argument("--data-dir", default="/data/fwedu_train")
    ap.add_argument("--dev-bin", default="/data/eval_fwedu/dev.bin")
    ap.add_argument("--dev-meta", default="/data/eval_fwedu/dev_meta.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--micro-batch", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--dev-every", type=int, default=1000)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--compile-full", action="store_true",
                    help="compile the whole model instead of per-sublayer modules")
    ap.add_argument("--n-layer", type=int, default=30)
    ap.add_argument("--d-model", type=int, default=576)
    ap.add_argument("--n-head", type=int, default=9)
    ap.add_argument("--n-kv-head", type=int, default=3)
    ap.add_argument("--d-ff", type=int, default=1536)
    args = ap.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        dist.init_process_group("nccl")
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    mcfg = ModelConfig(n_layer=args.n_layer, d_model=args.d_model,
                       n_head=args.n_head, n_kv_head=args.n_kv_head, d_ff=args.d_ff)
    cfg = TrainConfig(model=mcfg, topology=args.topology, seed=args.seed,
                      lr=args.lr, schedule=args.schedule, total_tokens=int(args.total_tokens),
                      data_dir=args.data_dir, dev_bin=args.dev_bin,
                      dev_meta=args.dev_meta, out_dir=args.out_dir,
                      micro_batch=args.micro_batch, grad_accum=args.grad_accum,
                      dev_every=args.dev_every, ckpt_every=args.ckpt_every,
                      compile=not args.no_compile)

    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    topology_config = replace(mcfg)
    topo = build_topology(cfg.topology, topology_config)
    if asdict(topology_config) != asdict(mcfg):
        raise ValueError("Topology changed the frozen model configuration")
    model = GPT(mcfg, topo).to(device)
    n_params = model.num_params()
    register_parameters(model)
    n_topo = sum(p.numel() for p in topo.parameters())

    if cfg.compile and args.compile_full:
        model = torch.compile(model)
    elif cfg.compile:
        for i in range(mcfg.n_layer):
            model.attns[i] = torch.compile(model.attns[i])
            model.mlps[i] = torch.compile(model.mlps[i])
        topo.compile_hot_paths()

    topo_param_ids = {id(p) for p in topo.parameters()}
    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (no_decay if (p.ndim <= 1 or id(p) in topo_param_ids) else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), eps=1e-8, fused=True)

    stream = TokenStream(cfg.data_dir)
    batches = FixedOrderBatches(stream, mcfg.seq_len, cfg.micro_batch,
                                cfg.grad_accum, world, rank)
    tokens_per_step = cfg.micro_batch * cfg.grad_accum * world * mcfg.seq_len
    total_steps = int(cfg.total_tokens) // tokens_per_step
    assert total_steps <= batches.max_steps, \
        f"need {total_steps} steps, shards supply {batches.max_steps}"

    bundle = FixedAdamW(model, opt, cfg, total_steps)
    here = os.path.dirname(os.path.abspath(__file__))
    metadata = {"n_topo_params": n_topo,
                "backbone_hash": code_hash([os.path.join(here, "model.py")])}
    trainer = TaskTrainer(model, bundle, cfg, batches, total_steps, dev_bpb, metadata)
    trainer.train({})
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

"""Nanotron trainer adapter. Launch: torchrun --standalone --nproc_per_node=N -m climb.train [args].

The backbone, data order, token budget, global batch and recipe are fixed
across all MLP arms; the MLP module (mlp.py) owns the block design. Metrics
are written by this harness to meta/log files — those files, not narration,
are the record of a run.
"""
import argparse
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
from .optimizer import build_optimizer
from .data import TokenStream, FixedOrderBatches, eval_windows, load_meta


@torch.no_grad()
def dev_bpb(model, cfg: TrainConfig, device, world, rank):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlp", default="gelu",
                    help='builtin name in mlp.py or import spec "module:Class"')
    ap.add_argument("--mlp-json", default="{}",
                    help="JSON dict of hparam overrides for the mlp module")
    ap.add_argument("--optimizer", default="adamw",
                    help="fixed recipe; QC sensitivity probes only")
    ap.add_argument("--opt-json", default="{}",
                    help="JSON dict of hparam overrides for the bundle (QC only)")
    ap.add_argument("--seed", type=int, default=1)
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
                       n_head=args.n_head, n_kv_head=args.n_kv_head, d_ff=args.d_ff,
                       mlp=args.mlp, mlp_hparams=json.loads(args.mlp_json))
    cfg = TrainConfig(model=mcfg, optimizer=args.optimizer,
                      opt_hparams=json.loads(args.opt_json), seed=args.seed,
                      total_tokens=int(args.total_tokens),
                      data_dir=args.data_dir, dev_bin=args.dev_bin,
                      dev_meta=args.dev_meta, out_dir=args.out_dir,
                      micro_batch=args.micro_batch, grad_accum=args.grad_accum,
                      dev_every=args.dev_every, ckpt_every=args.ckpt_every,
                      compile=not args.no_compile)

    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # DDP graph partitioning can overwrite MLP parameters during backward
    # when a compiled block contains a legal graph break.
    torch._dynamo.config.optimize_ddp = False

    model = GPT(mcfg).to(device)
    n_params = model.num_params()
    register_parameters(model)

    if cfg.compile and args.compile_full:
        model = torch.compile(model)
    elif cfg.compile:
        for i in range(mcfg.n_layer):
            model.attns[i] = torch.compile(model.attns[i])
            model.mlps[i] = torch.compile(model.mlps[i])

    stream = TokenStream(cfg.data_dir)
    batches = FixedOrderBatches(stream, mcfg.seq_len, cfg.micro_batch,
                                cfg.grad_accum, world, rank)
    tokens_per_step = cfg.micro_batch * cfg.grad_accum * world * mcfg.seq_len
    total_steps = int(cfg.total_tokens) // tokens_per_step
    assert total_steps <= batches.max_steps, \
        f"need {total_steps} steps, shards supply {batches.max_steps}"

    bundle = build_optimizer(cfg.optimizer, model, cfg, total_steps)

    here = os.path.dirname(os.path.abspath(__file__))
    frozen = ["model.py", "data.py", "train.py", "eval_bpb.py", "config.py", "nanotron_backend.py"]
    metadata = {"backbone_hash": code_hash([os.path.join(here, f) for f in frozen]),
                "mlp_hash": code_hash([os.path.join(here, "mlp.py")]),
                "optimizer_hash": code_hash([os.path.join(here, "optimizer.py")])}
    trainer = TaskTrainer(model, bundle, cfg, batches, total_steps, dev_bpb, metadata)
    trainer.train({})
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

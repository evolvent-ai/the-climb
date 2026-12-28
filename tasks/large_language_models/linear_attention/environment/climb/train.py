"""FLAME trainer adapter (frozen). Launch: torchrun --standalone --nproc_per_node=N -m climb.train [args].

The backbone, recipe, data order, token budget and global batch are fixed
across all mixer designs; the mixer module (climb/mixer.py) owns the token
mixer and the layer count. Metrics are written by this harness to meta/log
files — those files, not narration, are the record of a run.
"""
import argparse
import json
import math
import os
import time
import hashlib

import torch
import torch.distributed as dist

from .config import TrainConfig, ModelConfig, normalize_fla_tilelang

# Select and remember the real backend before importing any mixer/FLA modules.
_FLA_TILELANG = normalize_fla_tilelang(os.environ.get("FLA_TILELANG", "0"))
os.environ["FLA_TILELANG"] = _FLA_TILELANG

from .model import build_model
from .optimizer import build_optimizer
from .data import TokenStream, FixedOrderBatches, eval_windows, load_meta
from .flame_backend import FlameTrainer

N_LAYER_MIN, N_LAYER_MAX = 12, 36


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


def _lib_versions():
    out = {"torch": torch.__version__}
    for lib in ("fla", "triton", "transformers"):
        try:
            mod = __import__(lib)
            out[lib] = getattr(mod, "__version__", "?")
        except Exception:  # noqa: BLE001
            out[lib] = None
    return out


def code_hash(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimizer", default="adamw",
                    help="frozen recipe: adamw is the only admissible value")
    ap.add_argument("--opt-json", default="{}",
                    help="optimizer hparam overrides (rejected at score time; "
                         "the recipe is frozen)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--total-tokens", type=float, default=8e9)
    ap.add_argument("--data-dir", default="/data/fwedu_train")
    ap.add_argument("--dev-bin", default="/data/eval_fwedu/dev.bin")
    ap.add_argument("--dev-meta", default="/data/eval_fwedu/dev_meta.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--dev-every", type=int, default=1000)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--compile-mixers", action="store_true",
                    help="also torch.compile the mixer sublayers (off by "
                         "default: triton-kernel mixers usually compile "
                         "poorly; MLPs always compile)")
    args = ap.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        dist.init_process_group("nccl")
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    # The mixer module owns the layer count (the editable surface's one
    # architecture-level knob outside its own file).
    import climb.mixer as mixer_mod
    n_layer = int(mixer_mod.N_LAYER)
    assert N_LAYER_MIN <= n_layer <= N_LAYER_MAX, \
        f"mixer.N_LAYER={n_layer} outside [{N_LAYER_MIN}, {N_LAYER_MAX}]"

    mcfg = ModelConfig(n_layer=n_layer)
    cfg = TrainConfig(model=mcfg, optimizer=args.optimizer,
                      opt_hparams=json.loads(args.opt_json), seed=args.seed,
                      total_tokens=int(args.total_tokens),
                      data_dir=args.data_dir, dev_bin=args.dev_bin,
                      dev_meta=args.dev_meta, out_dir=args.out_dir,
                      micro_batch=args.micro_batch, grad_accum=args.grad_accum,
                      dev_every=args.dev_every, ckpt_every=args.ckpt_every,
                      compile=not args.no_compile, compile_mixers=args.compile_mixers,
                      fla_tilelang=_FLA_TILELANG)

    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = build_model(mcfg).to(device)
    if model.cfg != mcfg:
        raise ValueError("Training and backbone model configurations differ")
    n_params = model.num_params()

    if cfg.compile:
        if cfg.compile_mixers:
            # Layer-index specializations must fit the admitted 12-36-layer
            # range. This changes execution only, not the frozen update rule.
            torch._dynamo.config.recompile_limit = 64
        for i in range(mcfg.n_layer):
            if cfg.compile_mixers:
                model.mixers[i] = torch.compile(model.mixers[i])
            model.mlps[i] = torch.compile(model.mlps[i])

    ddp = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[local_rank], broadcast_buffers=False) if world > 1 else model
    raw = ddp.module if world > 1 else ddp

    stream = TokenStream(cfg.data_dir)
    batches = FixedOrderBatches(stream, mcfg.seq_len, cfg.micro_batch,
                                cfg.grad_accum, world, rank)
    tokens_per_step = cfg.micro_batch * cfg.grad_accum * world * mcfg.seq_len
    total_steps = int(cfg.total_tokens) // tokens_per_step
    assert total_steps <= batches.max_steps, \
        f"need {total_steps} steps, shards supply {batches.max_steps}"

    bundle = build_optimizer(cfg.optimizer, model, cfg, total_steps)

    here = os.path.dirname(os.path.abspath(__file__))
    frozen = ["model.py", "train.py", "flame_backend.py", "data.py", "eval_bpb.py",
              "config.py", "optimizer.py", "contract.py"]
    metadata = {"n_layer": n_layer,
                "mixer_sha256": file_sha256(os.path.join(here, "mixer.py")),
                "backbone_hash": code_hash([os.path.join(here, f) for f in frozen]),
                "lib_versions": _lib_versions()}
    FlameTrainer(model, ddp, bundle, cfg, batches, total_steps, dev_bpb, metadata).train()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

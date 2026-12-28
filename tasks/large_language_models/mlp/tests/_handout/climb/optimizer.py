"""The optimizer — a frozen, hash-checked file in this task (NOT editable).

train.py (frozen) drives training through this interface:

    bundle = build_optimizer(cfg.optimizer, model, cfg, total_steps)
    for each step:
        bundle.zero_grad()
        ... frozen forward/backward accumulation (bf16 autocast, fixed data
            order, exactly one grad evaluation per micro-batch) ...
        stats = bundle.step(step)     # schedules + clipping + update

Rules of the game (enforced at test time):
  - this file is hash-checked together with model.py / data.py / train.py /
    eval_bpb.py / config.py. The editable surface of this task is the MLP
    block in climb/mlp.py; the recipe below is part of the fixed frame.
  - the token budget (8B), global batch (1,048,576 tokens), data order, init
    seed and bf16 autocast are fixed; quality must come from the MLP design,
    not extra compute or data.
  - mean warm step time is reported for comparison only. There is no relative
    speed limit; the former 1.35x cap was removed by the task owner on
    2026-10-14.
  - the bundle owns: parameter grouping, optimizer state, the update rule,
    lr/momentum/wd schedules over `step in [0, total_steps)`, and gradient
    clipping. step() must return a dict containing at least
    {"lr": float, "grad_norm": float}; it must NOT apply a parameter update
    when grad_norm is non-finite (the trainer aborts on that signal).
  - no extra forward/backward passes; optimizer state lives on-device.

The bundle below is this task's FROZEN recipe: SmolLM2-135M's AdamW
(betas 0.9/0.95, eps 1e-8, grad clip 1.0, warmup 500) with the three
horizon-dependent knobs re-tuned for the 8B-token budget on this exact frame
(full-scale coordinate descent, 2 seeds): peak lr 7e-3, weight decay 0.1, WSD
linear decay over the final 60% of steps. The published 2T-horizon values
(lr 3e-3, wd 0.01, decay 20%) sit ~0.01 BPB above this optimum at 8B tokens;
freezing the tuned recipe keeps that headroom out of the MLP surface
(tests/_baseline/recipe.json).
"""
import math

import torch

from .config import TrainConfig


class OptimizerBundle:
    """Interface. Subclass and register via TrainConfig.optimizer."""

    defaults: dict = {}

    def __init__(self, model, cfg: TrainConfig, total_steps: int):
        self.model = model
        self.cfg = cfg
        self.total_steps = total_steps
        self.hp = {**self.defaults, **(cfg.opt_hparams or {})}
        unknown = set(self.hp) - set(self.defaults)
        if unknown:
            raise ValueError(f"unknown opt_hparams for {type(self).__name__}: {sorted(unknown)}")

    def zero_grad(self):
        self.model.zero_grad(set_to_none=True)

    def step(self, step: int) -> dict:
        raise NotImplementedError

    # shared schedule helper: warmup -> stable -> decay, factor in [0, 1]
    def lr_factor(self, step: int) -> float:
        h = self.hp
        if step < h["warmup_steps"]:
            return (step + 1) / h["warmup_steps"]
        if h["schedule"] == "wsd":
            decay_start = int(self.total_steps * (1.0 - h["decay_frac"]))
            if step < decay_start:
                return 1.0
            return (self.total_steps - step) / max(1, self.total_steps - decay_start)
        frac = (step - h["warmup_steps"]) / max(1, self.total_steps - h["warmup_steps"])
        floor = h["min_lr_ratio"]
        return floor + 0.5 * (1 - floor) * (1 + math.cos(math.pi * frac))


class AdamWBundle(OptimizerBundle):
    """The frozen recipe: SmolLM2-135M AdamW, horizon-tuned (lr 7e-3, wd 0.1,
    WSD decay over the final 60%). Decay on ndim>=2 weights (incl. tied
    embedding), no decay on 1D params; torch fused AdamW."""

    defaults = dict(lr=7e-3, weight_decay=0.1, beta1=0.9, beta2=0.95, eps=1e-8,
                    warmup_steps=500, schedule="wsd", decay_frac=0.6,
                    min_lr_ratio=0.1, grad_clip=1.0)

    def __init__(self, model, cfg, total_steps):
        super().__init__(model, cfg, total_steps)
        h = self.hp
        decay, no_decay = [], []
        for p in model.parameters():
            if not p.requires_grad:
                continue
            (no_decay if p.ndim <= 1 else decay).append(p)
        self.opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": h["weight_decay"]},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=h["lr"], betas=(h["beta1"], h["beta2"]), eps=h["eps"], fused=True)

    def step(self, step: int) -> dict:
        lr = self.hp["lr"] * self.lr_factor(step)
        for g in self.opt.param_groups:
            g["lr"] = lr
        gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.hp["grad_clip"])
        gnorm = float(gnorm)
        if math.isfinite(gnorm):
            self.opt.step()
        return {"lr": lr, "grad_norm": gnorm}


BUILTIN = {"adamw": AdamWBundle}


def build_optimizer(spec: str, model, cfg: TrainConfig, total_steps: int) -> OptimizerBundle:
    """spec: builtin name, or "some.module:ClassName" importable from PYTHONPATH."""
    if spec in BUILTIN:
        return BUILTIN[spec](model, cfg, total_steps)
    mod_name, _, cls_name = spec.partition(":")
    import importlib
    mod = importlib.import_module(mod_name)
    return getattr(mod, cls_name)(model, cfg, total_steps)

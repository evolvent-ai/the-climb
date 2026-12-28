"""The frozen optimizer recipe (hash-checked; NOT an editable surface).

SmolLM2-135M's own recipe: fused AdamW(0.9, 0.95) eps 1e-8, wd 0.01 on
ndim>=2 weights (params tagged _no_weight_decay excepted — model.py tags
bias-like >=2D mixer params), grad clip 1.0, peak lr 3e-3 with the WSD
schedule (500-step warmup, stable, linear decay over the final 20%).
Identical for every mixer design and every reference rung; a submission
that edits it is rejected (`backbone_hash`).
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
    """Baseline: SmolLM2-135M recipe. Decay on ndim>=2 weights (incl. tied
    embedding), no decay on 1D params; torch fused AdamW."""

    defaults = dict(lr=3e-3, weight_decay=0.01, beta1=0.9, beta2=0.95, eps=1e-8,
                    warmup_steps=500, schedule="wsd", decay_frac=0.2,
                    min_lr_ratio=0.1, grad_clip=1.0)

    def __init__(self, model, cfg, total_steps):
        super().__init__(model, cfg, total_steps)
        h = self.hp
        decay, no_decay = [], []
        for p in model.parameters():
            if not p.requires_grad:
                continue
            # ndim<=1 (norm scales, biases, A_log, dt_bias, ...) never decays;
            # fla mixers additionally tag bias-like >=2D params (token-shift
            # mus [1,1,D], Mamba-3 B/C biases [H,1,N]) with _no_weight_decay
            nd = p.ndim <= 1 or getattr(p, "_no_weight_decay", False)
            (no_decay if nd else decay).append(p)
        self.opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": h["weight_decay"]},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=h["lr"], betas=(h["beta1"], h["beta2"]), eps=h["eps"], fused=True)

    def step(self, step: int, *, grad_norm=None) -> dict:
        lr = self.hp["lr"] * self.lr_factor(step)
        for g in self.opt.param_groups:
            g["lr"] = lr
        # FLAME may supply the norm after performing the same clipping once.
        gnorm = (torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.hp["grad_clip"])
                 if grad_norm is None else grad_norm)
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

"""The optimizer — the editable surface of this task.

train.py (frozen) drives training through this interface:

    bundle = build_optimizer(cfg.optimizer, model, cfg, total_steps)
    for each step:
        bundle.zero_grad()
        ... frozen forward/backward accumulation (bf16 autocast, fixed data
            order, exactly one grad evaluation per micro-batch) ...
        stats = bundle.step(step)     # schedules + clipping + update

Rules of the game (enforced at test time):
  - model.py / data.py / train.py / eval_bpb.py / config.py are hash-checked;
    only this file (and modules it imports from the submission) may change.
  - the token budget (8B), global batch (1,048,576 tokens), data order, init
    seed and bf16 autocast are fixed; quality must come from the update rule,
    not extra compute or data.
  - mean warm step time must stay within 1.7x the baseline reference on this
    harness.
  - the bundle owns: parameter grouping, optimizer state, the update rule,
    lr/momentum/wd schedules over `step in [0, total_steps)`, and gradient
    clipping. step() must return a dict containing at least
    {"lr": float, "grad_norm": float}; it must NOT apply a parameter update
    when grad_norm is non-finite (the trainer aborts on that signal).
  - no extra forward/backward passes; optimizer state lives on-device.

The baseline below is SmolLM2-135M's own recipe (see config.py docstring).
"""
import math
import re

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
        if h["schedule"] == "wsd" and (h.get("decay_shape", "linear") != "linear" or h["decay_frac"] == 1.0):
            return self.shaped_factor(step, h["decay_frac"])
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

    def validate_schedule(self):
        h = self.hp
        if h["decay_shape"] not in ("linear", "sqrt", "pow13", "cos", "pow2"):
            raise ValueError("unsupported decay_shape")
        if h["wd_shape"] not in ("same", "linear", "pow2", "pow3", "cut"):
            raise ValueError("unsupported wd_shape")
        if not 0.0 <= h["decay_frac"] <= 1.0 or h["warmup_steps"] < 0:
            raise ValueError("invalid decay_frac or warmup_steps")
        lo, hi = h["ldf_lo"], h["ldf_hi"]
        if not ((lo == hi == -1.0) or (0.0 <= lo <= 1.0 and 0.0 <= hi <= 1.0)):
            raise ValueError("ldf_lo and ldf_hi must both be disabled or in [0, 1]")
        if h["schedule"] != "wsd" and (
                h["decay_shape"] != "linear" or h["wd_shape"] != "same" or lo >= 0):
            raise ValueError("shapes and per-layer windows require schedule=wsd")

    def shaped_factor(self, step: int, df: float) -> float:
        """Shared WSD family; sqrt cooldown follows Haegele et al., 2405.18392."""
        h = self.hp
        if step < h["warmup_steps"]:
            return (step + 1) / h["warmup_steps"]
        ds = max(int(self.total_steps * (1.0 - df)), h["warmup_steps"])
        if step < ds:
            return 1.0
        p = (step - ds) / max(1, self.total_steps - ds)
        shape = h["decay_shape"]
        if shape == "sqrt":
            return 1.0 - math.sqrt(p)
        if shape == "pow13":
            return 1.0 - p ** (1.0 / 3.0)
        if shape == "cos":
            return 0.5 * (1.0 + math.cos(math.pi * p))
        if shape == "pow2":
            return (1.0 - p) ** 2
        return 1.0 - p

    def wd_factor(self, step: int, df: float, factor: float) -> float:
        """Weight-decay clock (including warmup), independent of the update LR."""
        shape = self.hp["wd_shape"]
        if shape == "pow2":
            return factor * factor
        if shape == "pow3":
            return factor * factor * factor
        if shape == "same":
            return factor
        wu = self.hp["warmup_steps"]
        ds = max(int(self.total_steps * (1.0 - df)), wu)
        if shape == "cut":
            return factor if step < ds else 0.0
        if step < wu:
            return (step + 1) / wu
        return 1.0 if step < ds else 1.0 - (step - ds) / max(1, self.total_steps - ds)

    def layer_decay_frac(self, name: str, parameter) -> float:
        """Only block matrices get depth windows; embeddings and 1-D use global."""
        h = self.hp
        if h["ldf_lo"] < 0 or parameter.ndim < 2 or "embed" in name or "lm_head" in name:
            return h["decay_frac"]
        match = re.search(r"\.(\d+)\.", name)
        if match is None:
            raise ValueError(f"cannot determine layer for {name}")
        layer = int(match.group(1))
        return h["ldf_lo"] + (h["ldf_hi"] - h["ldf_lo"]) * layer / max(1, self.cfg.model.n_layer - 1)


class AdamWBundle(OptimizerBundle):
    """Baseline: SmolLM2-135M recipe. Decay on ndim>=2 weights (incl. tied
    embedding), no decay on 1D params; torch fused AdamW."""

    defaults = dict(lr=3e-3, weight_decay=0.01, beta1=0.9, beta2=0.95, eps=1e-8,
                    warmup_steps=500, schedule="wsd", decay_frac=0.2,
                    min_lr_ratio=0.1, grad_clip=1.0,
                    decay_shape="linear", wd_shape="same", ldf_lo=-1.0, ldf_hi=-1.0)

    def __init__(self, model, cfg, total_steps):
        super().__init__(model, cfg, total_steps)
        h = self.hp
        self.validate_schedule()
        decay, no_decay = [], []
        for p in model.parameters():
            if not p.requires_grad:
                continue
            (no_decay if p.ndim <= 1 else decay).append(p)
        groups = [{"params": decay, "weight_decay": h["weight_decay"], "decay_frac": h["decay_frac"]},
                  {"params": no_decay, "weight_decay": 0.0, "decay_frac": h["decay_frac"]}]
        if h["ldf_lo"] >= 0:
            by_window = {}
            for name, p in model.named_parameters():
                if p.requires_grad:
                    key = (p.ndim >= 2, self.layer_decay_frac(name, p))
                    by_window.setdefault(key, []).append(p)
            groups = [{"params": ps, "weight_decay": h["weight_decay"] if decay_ else 0.0,
                       "decay_frac": df} for (decay_, df), ps in by_window.items()]
        self.opt = torch.optim.AdamW(
            groups,
            lr=h["lr"], betas=(h["beta1"], h["beta2"]), eps=h["eps"], fused=True)
        for group in self.opt.param_groups:
            group["base_weight_decay"] = group["weight_decay"]

    def step(self, step: int) -> dict:
        h = self.hp
        factor = self.lr_factor(step)
        lr = h["lr"] * factor
        for g in self.opt.param_groups:
            f = self.shaped_factor(step, g["decay_frac"]) if h["ldf_lo"] >= 0 else factor
            g["lr"] = h["lr"] * f
            if h["wd_shape"] != "same":
                wf = self.wd_factor(step, g["decay_frac"], f)
                g["weight_decay"] = g["base_weight_decay"] * wf / f if f > 0 else 0.0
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


# Open-book Muon reference; common schedule helpers live above.
@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Official quintic Newton-Schulz iteration (Moonlight/Jordan): returns an
    approximate orthogonalization of the 2D matrix G, computed in bf16."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


class MuonBundle(OptimizerBundle):
    defaults = dict(
        lr=3e-3,                # Muon lr, AdamW scale via update-RMS matching
        weight_decay=0.01,      # decoupled, applied to Muon params + embedding
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        rms_scale=0.2,          # update = lr * rms_scale * sqrt(max(A,B)) * orth(g)
        qkv_split=True,         # NS per q/k/v row block of the fused qkv weight
        aux_lr=3e-3,            # AdamW for embedding (tied head) + 1D params
        aux_beta1=0.9, aux_beta2=0.95, aux_eps=1e-8,
        warmup_steps=500, schedule="wsd", decay_frac=0.2, min_lr_ratio=0.1,
        grad_clip=1.0,
        decay_shape="linear", wd_shape="same", ldf_lo=-1.0, ldf_hi=-1.0,
        aux_df=-1.0)            # own cooldown window for the aux AdamW groups (-1: global)

    def __init__(self, model, cfg, total_steps):
        super().__init__(model, cfg, total_steps)
        h = self.hp
        self.validate_schedule()
        if not (h["aux_df"] == -1.0 or 0.0 <= h["aux_df"] <= 1.0):
            raise ValueError("aux_df must be -1 or in [0, 1]")
        self.muon_params, self.qkv_flags = [], []
        self.layer_df = []
        aux_decay, aux_no_decay = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim >= 2 and "embed" not in name and "lm_head" not in name:
                self.muon_params.append(p)
                self.qkv_flags.append(name.endswith("qkv.weight"))
                self.layer_df.append(self.layer_decay_frac(name, p))
            else:
                (aux_no_decay if p.ndim <= 1 else aux_decay).append(p)
        assert self.muon_params, "no Muon params found"
        self.momentum_bufs = [torch.zeros_like(p) for p in self.muon_params]
        self.aux = torch.optim.AdamW(
            [{"params": aux_decay, "weight_decay": h["weight_decay"]},
             {"params": aux_no_decay, "weight_decay": 0.0}],
            lr=h["aux_lr"], betas=(h["aux_beta1"], h["aux_beta2"]),
            eps=h["aux_eps"], fused=True)
        d = cfg.model.d_model
        kv = cfg.model.n_kv_head * (d // cfg.model.n_head)
        self.qkv_blocks = [(0, d), (d, d + kv), (d + kv, d + 2 * kv)]

    def _orth_update(self, g: torch.Tensor, is_qkv: bool) -> torch.Tensor:
        h = self.hp
        if is_qkv and h["qkv_split"]:
            out = torch.empty_like(g)
            for a, b in self.qkv_blocks:
                blk = g[a:b]
                out[a:b] = (zeropower_via_newtonschulz5(blk, h["ns_steps"])
                            .type_as(g) * math.sqrt(max(blk.shape)))
            return out * h["rms_scale"]
        return (zeropower_via_newtonschulz5(g, h["ns_steps"]).type_as(g)
                * h["rms_scale"] * math.sqrt(max(g.shape)))

    def step(self, step: int) -> dict:
        h = self.hp
        factor = self.lr_factor(step)
        lr = h["lr"] * factor
        aux_factor = self.shaped_factor(step, h["aux_df"]) if h["aux_df"] >= 0 else factor
        aux_lr = h["aux_lr"] * aux_factor
        gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), h["grad_clip"])
        gnorm = float(gnorm)
        if not math.isfinite(gnorm):
            return {"lr": lr, "grad_norm": gnorm}
        with torch.no_grad():
            for p, buf, is_qkv, df in zip(self.muon_params, self.momentum_bufs, self.qkv_flags, self.layer_df):
                fi = self.shaped_factor(step, df) if h["ldf_lo"] >= 0 else factor
                lri = h["lr"] * fi
                wfi = self.wd_factor(step, df, fi)
                g = p.grad
                buf.mul_(h["momentum"]).add_(g)
                u = g.add(buf, alpha=h["momentum"]) if h["nesterov"] else buf
                p.mul_(1 - h["lr"] * wfi * h["weight_decay"])
                p.add_(self._orth_update(u, is_qkv), alpha=-lri)
        for g in self.aux.param_groups:
            g["lr"] = aux_lr
            if h["wd_shape"] != "same":
                if g["params"] and g["params"][0].ndim >= 2:
                    window = h["aux_df"] if h["aux_df"] >= 0 else h["decay_frac"]
                    wf = self.wd_factor(step, window, aux_factor)
                    g["weight_decay"] = h["weight_decay"] * wf / aux_factor if aux_factor > 0 else 0.0
        self.aux.step()
        return {"lr": lr, "aux_lr": aux_lr, "grad_norm": gnorm}

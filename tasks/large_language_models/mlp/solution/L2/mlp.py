"""Position-wise, single-pass FFN.

One-sided Mixture of Activations follows arXiv:2605.26647, Eq. 8.
Weight normalization follows arXiv:1602.07868.
"""


import math


import torch


from torch import nn


from torch.nn import functional as F


def parameters_for(cfg, defaults):
    given = dict(getattr(cfg, "mlp_hparams", {}) or {})
    unknown = set(given) - set(defaults)
    if unknown:
        raise ValueError(f"Unsupported FFN hyperparameters: {sorted(unknown)}")
    return {**defaults, **given}


class UnitLinear(nn.Linear):
    """Separate the direction and magnitude of each hidden unit."""
    def __init__(self, in_features, out_features, columns=False):
        super().__init__(in_features, out_features, bias=False)
        self.axis = 0 if columns else 1
        self.gain = nn.Parameter(torch.ones(in_features if columns else out_features))

    @torch.no_grad()
    def initialize_gain(self):
        self.gain.copy_(self.weight.norm(dim=self.axis))

    def forward(self, x):
        gain = self.gain / self.weight.norm(dim=self.axis).clamp_min(1e-8)
        return F.linear(x, self.weight * gain.unsqueeze(self.axis))


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class GELU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = 3 * cfg.d_ff // 2
        self.up = nn.Linear(cfg.d_model, width, bias=False)
        self.down = nn.Linear(width, cfg.d_model, bias=False)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class MoAOne(nn.Module):
    """One-sided Mixture of Activations, arXiv:2605.26647, Eq. 8.

    Optional static kappa is an input-independent reparameterization.
    SiLU(kappa * y) / kappa can be absorbed into gate rows and down columns.
    """
    defaults = dict(weight_norm=True, static_kappa=False, kappa_bound=3.0,
                    router_std=0.02, router_seed=1, include_identity=False,
                    down_columns=True, down_init_scale=1.0)

    def __init__(self, cfg, layer_idx=0):
        super().__init__()
        hp = parameters_for(cfg, self.defaults)
        width = cfg.d_ff
        self.down_init_scale = float(hp["down_init_scale"])
        if hp["weight_norm"]:
            self.gate = UnitLinear(cfg.d_model, width)
            self.up = UnitLinear(cfg.d_model, width)
            self.down = UnitLinear(width, cfg.d_model, columns=bool(hp["down_columns"]))
        else:
            self.gate = nn.Linear(cfg.d_model, width, bias=False)
            self.up = nn.Linear(cfg.d_model, width, bias=False)
            self.down = nn.Linear(width, cfg.d_model, bias=False)
        self.activations = (F.gelu, F.silu, lambda value: F.relu(value).square(),
                            lambda value: F.leaky_relu(value, 0.01), torch.tanh, F.relu)
        if hp["include_identity"]:
            self.activations = (*self.activations, lambda value: value)
        generator = torch.Generator().manual_seed(int(hp["router_seed"]) + layer_idx)
        self.router_weight = nn.Parameter(torch.randn(len(self.activations), cfg.d_model, generator=generator)
                                          * float(hp["router_std"]))
        self.static_kappa = bool(hp["static_kappa"])
        self.log_kappa_bound = math.log(float(hp["kappa_bound"]))
        if self.static_kappa:
            self.kappa_raw = nn.Parameter(torch.zeros(width))

    @torch.no_grad()
    def init_weights(self, cfg):
        self.down.weight.mul_(self.down_init_scale)
        for module in (self.gate, self.up, self.down):
            if isinstance(module, UnitLinear):
                module.initialize_gain()

    def forward(self, x):
        gate_input = self.gate(x).float()
        value_input = self.up(x).float()
        mixture_weights = torch.sigmoid(F.linear(x, self.router_weight).float())
        if self.static_kappa:
            kappa = torch.exp(self.log_kappa_bound * torch.tanh(self.kappa_raw))
            gate = gate_input * torch.sigmoid(kappa * gate_input)
        else:
            gate = F.silu(gate_input)
        value = None
        for index, activation in enumerate(self.activations):
            term = mixture_weights[..., index:index + 1] * activation(value_input)
            value = term if value is None else value + term
        return self.down((gate * value).to(x.dtype))


BUILTIN = {"gelu": GELU, "swiglu": SwiGLU, "moa_one": MoAOne}


def build_mlp(spec, cfg, layer_idx=0):
    if spec not in BUILTIN:
        raise ValueError(f"Unknown MLP selector {spec!r}")
    cls = BUILTIN[spec]
    if cls in (GELU, SwiGLU):
        return cls(cfg)
    return cls(cfg, layer_idx)

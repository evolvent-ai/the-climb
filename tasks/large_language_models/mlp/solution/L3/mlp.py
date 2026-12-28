"""Position-wise, single-pass FFN.

Depth allocation adapts the layer-wise scaling principle of OpenELM, arXiv:2404.14619.
Weight normalization follows arXiv:1602.07868.
The xIELU activation follows arXiv:2411.13010.
Its combination with token-conditioned routing is independently constructed.
"""


import math


import torch


from torch import nn


from torch.nn import functional as F


def allocate_units(total, n_layer, minimum, maximum, power, multiple=32, profile="power", tail_layers=0):
    """Largest-remainder apportionment with an exact total width."""
    if total % multiple:
        raise ValueError("Total allocation must be divisible by the unit multiple")
    if profile == "power":
        scales = [minimum + (maximum - minimum) * (i / max(n_layer - 1, 1)) ** power
                  for i in range(n_layer)]
    elif profile == "inverse":
        scales = [(n_layer - i) ** (-power) for i in range(n_layer)]
    elif profile == "tail":
        if not 0 < tail_layers < n_layer:
            raise ValueError("Tail allocation requires an interior depth boundary")
        scales = [minimum if i < n_layer - tail_layers else maximum for i in range(n_layer)]
    else:
        raise ValueError(f"Unknown depth allocation {profile!r}")
    ideal = [total * value / (multiple * sum(scales)) for value in scales]
    units = [math.floor(value) for value in ideal]
    remainder = total // multiple - sum(units)
    order = sorted(range(n_layer), key=lambda i: (ideal[i] - units[i], i), reverse=True)
    for i in order[:remainder]:
        units[i] += 1
    widths = [multiple * value for value in units]
    if min(widths) <= 0 or widths != sorted(widths):
        raise ValueError("Depth allocation must contain positive, monotone widths")
    return widths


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


class XIELU(nn.Module):
    def __init__(self, channels=1, alpha_positive=0.8, alpha_negative=0.8,
                 negative_cap=-1e-6):
        super().__init__()
        self.negative_cap = float(negative_cap)
        self.alpha_positive = nn.Parameter(torch.full((channels,), math.log(math.expm1(alpha_positive))))
        self.alpha_negative = nn.Parameter(torch.full((channels,), math.log(math.expm1(alpha_negative - 0.5))))

    def forward(self, x):
        x = x.float()
        positive = F.softplus(self.alpha_positive)
        negative = 0.5 + F.softplus(self.alpha_negative)
        negative_value = negative * (torch.expm1(x.clamp(max=self.negative_cap)) - x) + 0.5 * x
        return torch.where(x > 0, positive * x.square() + 0.5 * x, negative_value)


class DepthRoutedXIELU(nn.Module):
    """xIELU units with low-rank input-dependent gates and channel damping."""
    defaults = dict(minimum=0.2, maximum=4.0, power=2.0, route_rank=8,
                    damping_init=0.0, channel_activation=False, variance_match=True,
                    sharpness=False, width_multiple=1, shape_gate=False, budget_match=False,
                    allocation="power", extra_tail_units=0, centered_shift=False)

    def __init__(self, cfg, layer_idx):
        super().__init__()
        hp = parameters_for(cfg, self.defaults)
        gated_width = allocate_units(cfg.n_layer * cfg.d_ff, cfg.n_layer,
                                     hp["minimum"], hp["maximum"], hp["power"],
                                     profile=hp["allocation"])[layer_idx]
        rank = int(hp["route_rank"])
        self.width = (3 * cfg.d_model * gated_width - cfg.d_model * rank) // (2 * cfg.d_model + rank)
        multiple = int(hp["width_multiple"])
        if hp["budget_match"]:
            width_budget = ((3 * cfg.d_model * cfg.d_ff * cfg.n_layer -
                             cfg.d_model * rank * cfg.n_layer) // (2 * cfg.d_model + rank))
            total_width = multiple * (width_budget // multiple)
            self.width = allocate_units(total_width, cfg.n_layer, hp["minimum"],
                                        hp["maximum"], hp["power"], multiple,
                                        profile=hp["allocation"])[layer_idx]
        else:
            self.width = multiple * (self.width // multiple)
        if layer_idx == cfg.n_layer - 1:
            self.width += int(hp["extra_tail_units"])
        self.up = UnitLinear(cfg.d_model, self.width)
        self.down = UnitLinear(self.width, cfg.d_model, columns=True)
        self.centered_shift = bool(hp["centered_shift"])
        self.activation = XIELU(self.width if hp["channel_activation"] else 1,
                                negative_cap=0.0 if self.centered_shift else -1e-6)
        self.damping = nn.Parameter(torch.full((cfg.d_model,), float(hp["damping_init"])))
        self.route_rank = rank
        if rank:
            self.route_read = nn.Linear(cfg.d_model, rank, bias=False)
            self.route_write = nn.Linear(rank, self.width, bias=False)
        self.sharpness = bool(hp["sharpness"])
        self.shape_gate = bool(hp["shape_gate"])
        if self.sharpness:
            self.log_sharpness = nn.Parameter(torch.zeros(self.width))
        if self.centered_shift:
            self.activation_shift = nn.Parameter(torch.zeros(self.width))
        self.variance_match = hp["variance_match"]
        self.reference_width = 3 * cfg.d_ff // 2

    @torch.no_grad()
    def init_weights(self, cfg):
        if self.variance_match:
            self.down.weight.mul_(math.sqrt(self.reference_width / self.width))
        self.up.initialize_gain()
        self.down.initialize_gain()
        if self.route_rank:
            self.route_write.weight.zero_()

    def forward(self, x):
        preactivation = self.up(x).float()
        if self.sharpness:
            sharpness = torch.exp(math.log(3.0) * torch.tanh(self.log_sharpness))
            preactivation = preactivation * sharpness
        if self.centered_shift:
            shift = self.activation_shift * sharpness if self.sharpness else self.activation_shift
            # The second activation is a channel vector, not another token pass.
            value = self.activation(preactivation + shift) - self.activation(shift)
        else:
            value = self.activation(preactivation)
        if self.sharpness:
            value = value / sharpness
        if self.route_rank:
            logits = self.route_write(F.silu(self.route_read(x))).float()
            gate = 2.0 * torch.sigmoid(logits)
            if self.shape_gate:
                reference_activation = (F.silu(preactivation + shift) - F.silu(shift)
                                        if self.centered_shift else F.silu(preactivation))
                if self.sharpness:
                    reference_activation = reference_activation / sharpness
                value = value + (gate - 1.0) * (value - reference_activation)
            else:
                value = value * gate
        result = self.down(value.to(x.dtype))
        return (result.float() + self.damping * x.float()).to(x.dtype)


BUILTIN = {"gelu": GELU, "swiglu": SwiGLU, "depth_routed_xielu": DepthRoutedXIELU}


def build_mlp(spec, cfg, layer_idx=0):
    if spec not in BUILTIN:
        raise ValueError(f"Unknown MLP selector {spec!r}")
    cls = BUILTIN[spec]
    if cls in (GELU, SwiGLU):
        return cls(cfg)
    return cls(cfg, layer_idx)

"""The MLP block — the editable surface of this task.

model.py (frozen) builds one MLP module per transformer block:

    self.mlps = nn.ModuleList(build_mlp(cfg.mlp, cfg, layer_idx=i) for i in range(cfg.n_layer))

Each module maps [B, T, d_model] -> [B, T, d_model]; everything inside —
gating structure, activation, internal width, biases, precision islands, and
this module's own parameter initialization — is yours to design.

Rules of the game (enforced at test time):
  - model.py / data.py / train.py / eval_bpb.py / config.py are hash-checked;
    only this file (and modules it imports from the submission) may change.
  - total parameter count must stay within +1% of the 134,515,008 reference
    (strict iso-parameter protocol; cfg.d_ff = 1536 is the gated reference width,
    3 * d_ff // 2 = 2304 is the exact-parity non-gated width).
  - the token budget (8B), global batch (1,048,576 tokens), data order, init
    seed, recipe (SmolLM2's AdamW, horizon-tuned: lr 7e-3, wd 0.1, WSD decay
    over the final 60%; frozen in climb/optimizer.py) and bf16 autocast are fixed;
    quality must come from the MLP design, not extra compute or data.
  - the block stays an MLP block (checked mechanically, rejection code
    `contract`): position-wise and batch-wise independent (no token mixing),
    block-local (no state carried between blocks or forwards — information
    flow is fixed by model.py), deterministic, identical in train()/eval().
  - modules containing only nn.Linear leaves inherit the backbone init
    N(0, 1/sqrt(d_model)) applied by model.py in registration order; a module
    may define extra (non-Linear) parameters and initialize them in __init__.

The starter below is the naive pre-GLU baseline: a 2-matrix GELU MLP at the
parameter-matched width (BERT/GPT-2 convention). Further published baseline
examples live in this same file (see BUILTIN).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


def _np_width(cfg: ModelConfig) -> int:
    """Exact-parity width for non-gated (2-matrix) MLPs: 3/2 * gated width."""
    return 3 * cfg.d_ff // 2


def _xielu_act(u, ap, an, beta, eps):
    """xIELU piecewise activation (same semantics as XIELUMLP.forward)."""
    return torch.where(u > 0, ap * u * u + beta * u,
                       an * torch.expm1(torch.clamp(u, max=-eps)) - an * u + beta * u)


class GELUMLP(nn.Module):
    """Starter/baseline: down(gelu(up(x))), pre-GLU standard (BERT/GPT-2)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        w = _np_width(cfg)
        self.up = nn.Linear(cfg.d_model, w, bias=False)
        self.down = nn.Linear(w, cfg.d_model, bias=False)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class SwiGLU(nn.Module):
    """GLU Variants (arXiv:2002.05202); SmolLM2-135M official MLP.

    Parameter registration order (gate, up, down) and shapes are identical to
    the pre-carve backbone, so under the same seed the whole-model init stream
    is bit-exact with the optimizer/residual_connection harness.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class SiTUGLU(nn.Module):
    """Sigmoid Tanh Unit GLU, Kimi K3 technical report (arXiv:2607.24653,
    §2.3.2 / Fig. 4): gate = b1*tanh(g/b1)*sigmoid(g), up = b2*tanh(u/b2),
    output bounded per coordinate by b1*b2 (= 100 at the production betas).

    The activation is computed in fp32 (tanh saturation points sit where bf16
    rounding is visible) and cast back to the autocast dtype for down-proj.
    Same matrices as SwiGLU -> exact parameter parity.
    """

    defaults = dict(beta1=4.0, beta2=25.0)

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hp = {**self.defaults, **(cfg.mlp_hparams or {})}
        self.beta1 = float(hp["beta1"])
        self.beta2 = float(hp["beta2"])
        self.gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        g = self.gate(x).float()
        u = self.up(x).float()
        act = (self.beta1 * torch.tanh(g / self.beta1)) * torch.sigmoid(g) \
            * (self.beta2 * torch.tanh(u / self.beta2))
        return self.down(act.to(x.dtype))


class ReLU2MLP(nn.Module):
    """down(relu(up(x))**2): Primer's squared ReLU (arXiv:2109.08668) in the
    parameter-matched 2-matrix form; modded-nanogpt mainline MLP."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        w = _np_width(cfg)
        self.up = nn.Linear(cfg.d_model, w, bias=False)
        self.down = nn.Linear(w, cfg.d_model, bias=False)

    def forward(self, x):
        return self.down(torch.square(F.relu(self.up(x))))


class XIELUMLP(nn.Module):
    """xIELU (arXiv:2411.13010), non-gated 2-matrix form. VERIFIED against the
    reference repo (Anonymous5823/xielu @ 1488339a, src/nanotron/nn/
    activations.py): pos = softplus(ap)*x^2 + beta*x; neg =
    an*expm1(min(x,-eps)) - an*x + beta*x with an = beta + softplus(an_raw);
    init alpha_p = alpha_n = 0.8 effective (an_raw = softplus^-1(0.8 - beta)),
    beta = 0.5, eps = 1e-6.
    """

    defaults = dict(alpha_p=0.8, alpha_n=0.8, beta=0.5, eps=1e-6)

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hp = {**self.defaults, **(cfg.mlp_hparams or {})}
        w = _np_width(cfg)
        self.up = nn.Linear(cfg.d_model, w, bias=False)
        self.down = nn.Linear(w, cfg.d_model, bias=False)
        inv = lambda y: float(torch.log(torch.expm1(torch.tensor(float(y)))))
        self.beta = float(hp["beta"])
        self.eps = float(hp["eps"])
        self.alpha_p = nn.Parameter(torch.tensor(inv(hp["alpha_p"])))
        self.alpha_n = nn.Parameter(torch.tensor(inv(hp["alpha_n"] - self.beta)))

    def forward(self, x):
        u = self.up(x).float()
        ap = F.softplus(self.alpha_p)
        an = self.beta + F.softplus(self.alpha_n)
        y = torch.where(u > 0,
                        ap * u * u + self.beta * u,
                        an * torch.expm1(torch.clamp(u, max=-self.eps)) - an * u + self.beta * u)
        return self.down(y.to(x.dtype))


class PolyNormMLP(nn.Module):
    """PolyCom PolyNorm (ICLR 2025, arXiv:2411.03884), non-gated 2-matrix
    form: sum_i a_i * rmsnorm(x^i), r=3, a_i=1/3, bias 0. VERIFIED against
    the official README implementation (BryceZhuo/PolyCom @ 0ed8ad46):
    same RMS-style norm x*rsqrt(mean(x^2,-1)+1e-6), weights ones(3)/3,
    zero bias (coefficient indexing symmetric at init).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        w = _np_width(cfg)
        self.up = nn.Linear(cfg.d_model, w, bias=False)
        self.down = nn.Linear(w, cfg.d_model, bias=False)
        self.coef = nn.Parameter(torch.tensor([1 / 3, 1 / 3, 1 / 3]))
        self.bias = nn.Parameter(torch.zeros(()))

    @staticmethod
    def _rms(u, eps=1e-6):
        return u * torch.rsqrt(u.pow(2).mean(-1, keepdim=True) + eps)

    def forward(self, x):
        u = self.up(x).float()
        y = self.bias + self.coef[0] * self._rms(u) \
            + self.coef[1] * self._rms(u * u) \
            + self.coef[2] * self._rms(u * u * u)
        return self.down(y.to(x.dtype))


BUILTIN = {
    "gelu": GELUMLP,
    "swiglu": SwiGLU,
    "situglu": SiTUGLU,
    "relu2": ReLU2MLP,
    "xielu": XIELUMLP,
    "polynorm": PolyNormMLP,
}


def _instantiate(cls, cfg: ModelConfig, layer_idx: int) -> nn.Module:
    import inspect
    sig = inspect.signature(cls.__init__)
    if "layer_idx" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        return cls(cfg, layer_idx=layer_idx)
    return cls(cfg)


def build_mlp(spec: str, cfg: ModelConfig, layer_idx: int = 0) -> nn.Module:
    """spec: builtin name, or "some.module:ClassName" importable from PYTHONPATH."""
    if spec in BUILTIN:
        return _instantiate(BUILTIN[spec], cfg, layer_idx)
    mod_name, _, cls_name = spec.partition(":")
    import importlib
    mod = importlib.import_module(mod_name)
    return _instantiate(getattr(mod, cls_name), cfg, layer_idx)

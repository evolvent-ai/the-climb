"""Selected L1 MLP implementation; original definitions and initialization order retained."""

import torch.nn as nn

import torch.nn.functional as F

from .config import ModelConfig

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

def build_mlp(spec: str, cfg: ModelConfig) -> nn.Module:
    """spec: builtin name, or "some.module:ClassName" importable from PYTHONPATH."""
    if spec in BUILTIN:
        return BUILTIN[spec](cfg)
    mod_name, _, cls_name = spec.partition(':')
    import importlib
    mod = importlib.import_module(mod_name)
    return getattr(mod, cls_name)(cfg)

BUILTIN = {
    'swiglu': SwiGLU,
}

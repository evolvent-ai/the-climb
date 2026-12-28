"""The token mixer — the editable surface of this task.

This module owns TWO things the frozen backbone (model.py) reads:

  N_LAYER                      # the layer count (int, 12 <= N_LAYER <= 36)
  build_mixer(cfg, layer_idx)  # -> nn.Module, one mixer per block

Different mixer families have different per-block costs; N_LAYER is the knob
that absorbs them at a fixed parameter budget (the +1.5% cap is on TOTAL model
parameters, embeddings included).

Mixer module contract (enforced at test time, see climb/contract.py):

    o, xl = mixer(x, xl)                       # training / parallel path
    o, xl, state = mixer(x, xl, state=state)   # stateful / segment path

  - x  : [B, T, D] normed block input; o: [B, T, D] mixer output.
  - xl : optional cross-layer slot. Each mixer receives the previous mixer's
    xl and returns the xl for the next one (None if unused). It must be a
    per-token tensor derived from the CURRENT tokens (e.g. a value-residual
    anchor from layer 0) — it is not recurrent state and is not carried
    across segments.
  - state : when the kwarg is passed, run the stateful path — state=None
    means "start fresh", otherwise resume from the carried state — and
    return the state to carry. The constant-state contract requires
    (1) the segmented forward to match the parallel forward, and (2) the
    complete serialized state of each layer to fit B * 512 KiB for batch
    size B, a per-sequence normalized budget measured over all wire bytes.
    Each graded segment starts in a fresh process; all history must travel
    in the explicit state. Supported state types and limits are documented
    in instruction.md. fla layers implement this path natively via their cache
    (past_key_values=Cache(), use_cache=True), as below.

Rules of the game (enforced at test time):
  - model.py / train.py / data.py / eval_bpb.py / config.py / optimizer.py /
    contract.py are hash-checked; only this file may change.
  - total parameters <= baseline + 1.5%; 12 <= N_LAYER <= 36.
  - mean warm step time <= 2.0x the baseline mixer's reference on this
    harness (micro-batch/grad-accum splits that keep the 1,048,576-token
    global batch are yours to choose).
  - the constant-state decode contract above, checked on your trained model.
  - the token budget and the training recipe (optimizer, WSD schedule, seed,
    global batch, fixed data order) are frozen; quality must come from the
    mixer design.

The baseline below is GLA — Gated Linear Attention (chunked data-dependent
decay linear attention), the weakest published member of this design family
on this harness, implemented via the pinned library `fla`, which also ships
production kernels for the other linear-attention mixer families.
"""
import torch
import torch.nn as nn

from .config import ModelConfig
from .contract import UNSET

N_LAYER = 26


class GLAMixer(nn.Module):
    """Gated Linear Attention (Yang et al., ICML'24) — decay-gated linear
    attention. fla reference layer, paper-style dims: expand_k 0.5,
    expand_v 1.0, 4 heads. State per layer: 4 heads x (72 x 144) fp32."""

    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        from fla.layers.gla import GatedLinearAttention
        self.inner = GatedLinearAttention(
            hidden_size=cfg.d_model,
            expand_k=0.5,
            expand_v=1.0,
            num_heads=4,
            mode="chunk",
            norm_eps=cfg.norm_eps,
            layer_idx=0,          # private per-mixer cache in the stateful path
        )

    def forward(self, x, xl=None, state=UNSET):
        if state is UNSET:
            o, _, _ = self.inner(x)
            return o, xl
        from fla.models.utils import Cache
        cache = state if state is not None else Cache()
        o, _, cache = self.inner(x, past_key_values=cache, use_cache=True)
        return o, xl, cache


def build_mixer(cfg: ModelConfig, layer_idx: int) -> nn.Module:
    return GLAMixer(cfg, layer_idx)

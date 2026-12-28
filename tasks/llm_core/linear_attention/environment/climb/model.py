"""Frozen backbone: embeddings, SwiGLU MLP, norms, LM head, the block loop.

This file is hash-checked at test time. The token mixer — the sequence-mixing
sublayer of every block — lives in mixer.py, which is the editable surface.

The block loop contract (pre-norm, one mixer + one SwiGLU per block):

    xl = None                                # optional cross-layer slot
    for l in range(n_layer):
        o, xl = mixers[l](mixer_norms[l](x), xl)
        x = x + o
        x = x + mlps[l](mlp_norms[l](x))

Every mixer returns (o, xl): `o` is the [B, T, D] mixer output, `xl` is an
optional cross-layer value the NEXT mixer receives (None if unused). xl must
be a per-token tensor derived from the current tokens (e.g. a value-residual
anchor) — it is NOT recurrent state and does not cross sequence segments.

The stateful path (hidden_states_stateful) exists for the local numerical
diagnostic (climb/contract.py): mixers are called segment by
segment with an explicit carried state, and the result must match the
parallel forward. The grader independently runs each segment's block loop
in a fresh process with bounded explicit state. See mixer.py for the contract.

Init policy (identical for every mixer family, measured protocol of the
reference rungs): after module construction, every nn.Linear / nn.Embedding
weight is re-initialized N(0, 1/sqrt(d_model)) — the SmolLM2/nanotron
convention — EXCEPT modules tagged `_keep_init` (mixer-internal modules whose
reference init is part of the design, e.g. zero-init gates). Non-Linear
parameters (A_log, dt_bias, conv kernels, norm scales) keep their
constructor init.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig
from .mixer import build_mixer


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        # Keep the backbone's canonical config private. Each editable callback
        # receives a separate read-only value, never the trainer/backbone object.
        cfg = ModelConfig(**vars(cfg))
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.mixer_norms = nn.ModuleList(nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps) for _ in range(cfg.n_layer))
        self.mlp_norms = nn.ModuleList(nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps) for _ in range(cfg.n_layer))
        self.mixers = nn.ModuleList()
        for layer in range(cfg.n_layer):
            mixer_cfg = ModelConfig(**vars(cfg))
            mixer = build_mixer(mixer_cfg, layer)
            if vars(mixer_cfg) != vars(cfg):
                raise ValueError("Mixer constructor changed the model configuration")
            self.mixers.append(mixer)
        self.mlps = nn.ModuleList(SwiGLU(cfg) for _ in range(cfg.n_layer))
        self.final_norm = nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        self.apply(self._init_weights)
        self._tag_no_decay()

    def _init_weights(self, m):
        # Modules tagged _keep_init carry their reference init from their own
        # constructor (zero-init gates, orthogonal LoRAs, ...); never re-init.
        if getattr(m, "_keep_init", False):
            return
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=self.cfg.init_std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=self.cfg.init_std)

    def _tag_no_decay(self):
        # bias-like mixer params that the ndim>=2 rule would wrongly decay
        for name, p in self.named_parameters():
            if p.ndim >= 2 and p.squeeze().ndim <= 1:
                p._no_weight_decay = True

    def hidden_states(self, idx: torch.Tensor) -> torch.Tensor:
        """Run the block stack (parallel/training path); pre-final-norm hidden."""
        x = self.embed(idx)
        xl = None
        for l in range(self.cfg.n_layer):
            o, xl = self.mixers[l](self.mixer_norms[l](x), xl)
            x = x + o
            x = x + self.mlps[l](self.mlp_norms[l](x))
        return self.final_norm(x)

    def hidden_states_stateful(self, idx: torch.Tensor, n_seg: int) -> tuple[torch.Tensor, list]:
        """Segmented forward for the constant-state contract check: the time
        axis is split into n_seg chunks and each mixer carries an explicit
        state between them (mixer contract: forward(x, xl, state=state) ->
        (o, xl, state)). Returns (hidden, per_layer_states_at_the_last_
        boundary). Must numerically match hidden_states() for any mixer that
        honours the contract."""
        B, T = idx.shape
        emb = self.embed(idx)
        states: list = [None] * self.cfg.n_layer
        outs = []
        bounds = [round(i * T / n_seg) for i in range(n_seg + 1)]
        for i in range(n_seg):
            x = emb[:, bounds[i]:bounds[i + 1]]
            xl = None
            for l in range(self.cfg.n_layer):
                o, xl, states[l] = self.mixers[l](
                    self.mixer_norms[l](x), xl, state=states[l])
                x = x + o
                x = x + self.mlps[l](self.mlp_norms[l](x))
            outs.append(x)
        return self.final_norm(torch.cat(outs, dim=1)), states

    def forward(self, idx: torch.Tensor, targets: torch.Tensor, loss_chunks: int = 8):
        """Returns (sum_nll_fp32, n_tokens). Positions with target < 0 are ignored."""
        h = self.hidden_states(idx)
        B, T, D = h.shape
        h = h.view(B * T, D)
        t = targets.reshape(B * T)
        total = h.new_zeros((), dtype=torch.float32)
        n_tok = (t >= 0).sum()
        for hc, tc in zip(h.chunk(loss_chunks), t.chunk(loss_chunks)):
            total = total + checkpoint(self._chunk_nll, hc, tc, use_reentrant=False)
        return total, n_tok

    def _chunk_nll(self, h_chunk, t_chunk):
        logits = F.linear(h_chunk, self.lm_head.weight).float()
        return F.cross_entropy(logits, t_chunk, reduction="sum", ignore_index=-1)

    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.embed.weight.numel()
        return n


def build_model(cfg: ModelConfig) -> GPT:
    return GPT(cfg)

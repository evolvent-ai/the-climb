"""Frozen backbone: embeddings, attention, SwiGLU MLP, norms, LM head.

This file is hash-checked at test time. The residual topology (how information
flows between sublayers) lives in topology.py, which is the editable surface.
The contract: this loop calls topology.read() before every sublayer and
topology.write() after it; sublayer internals and the pre-norms stay fixed.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig


def _rope_cache(seq_len: int, head_dim: int, theta: float, device, dtype=torch.float32):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv)
    emb = torch.cat((freqs, freqs), dim=-1)          # [T, hd]
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, hd]; non-interleaved (Llama/Megatron rotate-half) convention
    return x * cos[None, None] + _rotate_half(x) * sin[None, None]


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.kv_dim = cfg.n_kv_head * self.head_dim
        self.qkv = nn.Linear(cfg.d_model, cfg.d_model + 2 * self.kv_dim, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split([D, self.kv_dim, self.kv_dim], dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(y)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig, topology: nn.Module):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.attn_norms = nn.ModuleList(nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps) for _ in range(cfg.n_layer))
        self.mlp_norms = nn.ModuleList(nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps) for _ in range(cfg.n_layer))
        self.attns = nn.ModuleList(Attention(cfg) for _ in range(cfg.n_layer))
        self.mlps = nn.ModuleList(SwiGLU(cfg) for _ in range(cfg.n_layer))
        self.final_norm = nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        self.topology = topology
        self.register_buffer("rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("rope_sin", torch.empty(0), persistent=False)
        # nanotron/SmolLM2 init: N(0, 1/sqrt(d)) on every weight, no residual scaling
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=self.cfg.init_std)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=self.cfg.init_std)

    def _rope(self, T, device, dtype):
        if self.rope_cos.numel() == 0 or self.rope_cos.shape[0] < T or self.rope_cos.device != device:
            cos, sin = _rope_cache(self.cfg.seq_len, self.cfg.d_model // self.cfg.n_head,
                                   self.cfg.rope_theta, device)
            self.rope_cos, self.rope_sin = cos, sin
        return self.rope_cos[:T].to(dtype), self.rope_sin[:T].to(dtype)

    def hidden_states(self, idx: torch.Tensor) -> torch.Tensor:
        """Run the sublayer stack under the topology; return pre-final-norm hidden."""
        B, T = idx.shape
        emb = self.embed(idx)
        cos, sin = self._rope(T, idx.device, emb.dtype)
        topo = self.topology
        state = topo.init_state(emb)
        for l in range(self.cfg.n_layer):
            x = topo.read(state, 2 * l)
            a = self.attns[l](self.attn_norms[l](x), cos, sin)
            state = topo.write(state, 2 * l, a)
            x = topo.read(state, 2 * l + 1)
            m = self.mlps[l](self.mlp_norms[l](x))
            state = topo.write(state, 2 * l + 1, m)
        return self.final_norm(topo.readout(state))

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

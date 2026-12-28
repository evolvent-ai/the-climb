"""Correctness-first starter; replace this implementation to go faster."""
import math

import torch


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale):
    num_tokens, num_heads, head_dim = q_nope.shape
    ckv = ckv_cache.reshape(-1, head_dim).float()
    kpe = kpe_cache.reshape(-1, q_pe.shape[-1]).float()
    output = torch.zeros_like(q_nope)
    lse = torch.full(
        (num_tokens, num_heads),
        -float("inf"),
        dtype=torch.float32,
        device=q_nope.device,
    )
    for token in range(num_tokens):
        indices = sparse_indices[token]
        indices = indices[indices >= 0].long()
        if indices.numel() == 0:
            continue
        keys = ckv[indices]
        pos = kpe[indices]
        logits = (
            q_nope[token].float() @ keys.T
            + q_pe[token].float() @ pos.T
        ) * sm_scale
        lse[token] = torch.logsumexp(logits, dim=-1) / math.log(2.0)
        output[token] = (torch.softmax(logits, dim=-1) @ keys).bfloat16()
    return output, lse

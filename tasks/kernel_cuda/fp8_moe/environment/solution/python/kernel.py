"""Correctness-first complete DeepSeek MoE; replace with fused GPU kernels."""
from __future__ import annotations

import torch


BLOCK = 128
HIDDEN = 7168
INTERMEDIATE = 2048
LOCAL_EXPERTS = 32


@torch.no_grad()
def run(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale,
    gemm2_weights,
    gemm2_weights_scale,
    local_expert_offset,
    routed_scaling_factor,
):
    tokens = hidden_states.shape[0]
    if hidden_states.shape != (tokens, HIDDEN):
        raise ValueError("hidden_states has the wrong fixed geometry")

    # DeepSeek no-aux routing: top-2 score per group, top-4 groups, top-8
    # experts. Bias affects selection but not combination weights.
    scores = torch.sigmoid(routing_logits.float())
    biased = scores + routing_bias.float()[None, :]
    grouped = biased.view(tokens, 8, 32)
    group_score = torch.topk(grouped, 2, dim=2, sorted=False).values.sum(dim=2)
    chosen_groups = torch.topk(group_score, 4, dim=1, sorted=False).indices
    group_mask = torch.zeros_like(group_score, dtype=torch.bool)
    group_mask.scatter_(1, chosen_groups, True)
    candidate_mask = group_mask[:, :, None].expand(-1, -1, 32).reshape(tokens, 256)
    selected = torch.topk(
        biased.masked_fill(~candidate_mask, -torch.inf), 8, dim=1, sorted=False
    ).indices
    selected_mask = torch.zeros_like(scores)
    selected_mask.scatter_(1, selected, 1.0)
    weights = scores * selected_mask
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min_(1e-20)
    weights.mul_(float(routed_scaling_factor))

    activation = hidden_states.float() * hidden_states_scale.float().T.repeat_interleave(
        BLOCK, dim=1
    )
    output = torch.zeros((tokens, HIDDEN), dtype=torch.float32, device=hidden_states.device)
    offset = int(local_expert_offset)
    for local in range(LOCAL_EXPERTS):
        expert = offset + local
        token_indices = torch.nonzero((selected == expert).any(dim=1), as_tuple=False).flatten()
        if token_indices.numel() == 0:
            continue
        w13 = gemm1_weights[local].float() * gemm1_weights_scale[local].float().repeat_interleave(
            BLOCK, dim=0
        ).repeat_interleave(BLOCK, dim=1)
        first = activation.index_select(0, token_indices) @ w13.T
        gate, up = first[:, :INTERMEDIATE], first[:, INTERMEDIATE:]
        hidden = torch.nn.functional.silu(up) * gate
        w2 = gemm2_weights[local].float() * gemm2_weights_scale[local].float().repeat_interleave(
            BLOCK, dim=0
        ).repeat_interleave(BLOCK, dim=1)
        local_output = hidden @ w2.T
        local_weight = weights.index_select(0, token_indices)[:, expert, None]
        output.index_add_(0, token_indices, local_output * local_weight)
    return output.to(torch.bfloat16)

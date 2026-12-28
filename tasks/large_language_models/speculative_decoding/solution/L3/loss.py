"""Exact Soft-CE + L1 + Direct Expected-Tau Surrogate Loss.

Zero extra inference cost and zero extra teacher compute: uses the exact frozen
target distribution p = softmax(aligned_target_logits) already supplied by the
trainer to eliminate hard-label CE sampling variance and directly differentiate
through the expected accepted draft length sum_j prod_{i<=j} (1 - 0.5 * L1_i).
"""
from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F

from deepspec.utils.metrics import add_metric


def _world_size() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return 1


def _all_reduce_sum(t: torch.Tensor) -> torch.Tensor:
    out = t.detach().clone()
    if _world_size() > 1:
        dist.all_reduce(out, op=dist.ReduceOp.SUM)
    return out


def compute_tau_distill_loss(
    *,
    outputs,
    loss_decay_gamma: float,
    soft_ce_alpha: float,
    l1_loss_alpha: float,
    tau_loss_alpha: float,
) -> torch.Tensor:
    draft_logits = outputs.draft_logits
    aligned_target_logits = outputs.aligned_target_logits
    assert aligned_target_logits is not None, "aligned_target_logits is required"
    eval_mask = outputs.eval_mask
    block_keep_mask = outputs.block_keep_mask
    _, _, block_size, _ = draft_logits.shape
    device = draft_logits.device

    eval_f = eval_mask.to(torch.float32)
    positions = torch.arange(block_size, device=device, dtype=torch.float32).view(1, 1, -1)
    decay_weights = torch.exp(-positions / float(loss_decay_gamma))
    loss_weight_mask = eval_f * decay_weights

    with torch.no_grad():
        target_probs = torch.softmax(aligned_target_logits.float(), dim=-1)

    draft_log_probs = F.log_softmax(draft_logits.float(), dim=-1)
    draft_probs = draft_log_probs.exp()

    # Exact variance-free soft cross-entropy (gradient w.r.t. draft_logits is q - p)
    soft_ce = -(target_probs * draft_log_probs).sum(dim=-1)
    # Per-token L1 distance = 2 * TV(q, p)
    l1_dist = (draft_probs - target_probs).abs().sum(dim=-1)
    accept_rate_3d = (1.0 - 0.5 * l1_dist).clamp(0.0, 1.0)

    # Exact differentiable expected accepted draft length via explicit K-step prefix product
    # (avoids cumprod 0/0 backward singularity on masked or zero-accept slots).
    prefix = torch.ones_like(accept_rate_3d[..., 0])
    expected_draft_accepted = torch.zeros_like(prefix)
    for k in range(block_size):
        a_k = accept_rate_3d[..., k] * eval_f[..., k]
        prefix = prefix * a_k
        expected_draft_accepted = expected_draft_accepted + prefix

    valid_blocks = block_keep_mask & eval_mask.any(dim=-1)
    valid_block_weights = valid_blocks.to(torch.float32)
    max_draft_per_block = eval_f.sum(dim=-1)
    tau_gap_per_block = max_draft_per_block - expected_draft_accepted

    soft_ce_num = (soft_ce * loss_weight_mask).sum()
    l1_num = (l1_dist * loss_weight_mask).sum()
    tau_gap_num = (tau_gap_per_block * valid_block_weights).sum()
    local_den = loss_weight_mask.sum()
    global_den = _all_reduce_sum(local_den)

    world_size = _world_size()
    soft_ce_alpha = float(soft_ce_alpha)
    l1_loss_alpha = float(l1_loss_alpha)
    tau_loss_alpha = float(tau_loss_alpha)

    backward_loss = (
        soft_ce_alpha * (soft_ce_num / (global_den + 1e-6))
        + l1_loss_alpha * (l1_num / (global_den + 1e-6))
        + tau_loss_alpha * (tau_gap_num / (global_den + 1e-6))
    ) * world_size

    with torch.no_grad():
        pos_total_counts = eval_f.sum(dim=(0, 1))
        pos_accept_sums = (accept_rate_3d * eval_f).sum(dim=(0, 1))
        accept_block_count = valid_block_weights.sum()
        tau_prob_sum = ((expected_draft_accepted + 1.0) * valid_block_weights).sum()
        local_loss = (
            soft_ce_alpha * (soft_ce_num / (local_den + 1e-6))
            + l1_loss_alpha * (l1_num / (local_den + 1e-6))
            + tau_loss_alpha * (tau_gap_num / (local_den + 1e-6))
        )
        for pos_idx in range(block_size):
            add_metric(
                f"accept_rate@{pos_idx}",
                pos_accept_sums[pos_idx],
                den=pos_total_counts[pos_idx],
                tag="train",
            )
        add_metric("tau_probabilistic", tau_prob_sum, den=accept_block_count, tag="train")
        add_metric("ce_loss", soft_ce_num, den=local_den, tag="train")
        add_metric("l1_loss", l1_num, den=local_den, tag="train")
        add_metric("tau_gap_loss", tau_gap_num, den=local_den, tag="train")
        add_metric("loss", local_loss, reduction="mean", tag="train")

    return backward_loss


def run_batch(model, draft_model, batch, model_args):
    outputs = model(
        input_ids=batch["input_ids"],
        target_hidden_states=batch["target_hidden_states"],
        loss_mask=batch["loss_mask"],
        target_last_hidden_states=batch["target_last_hidden_states"],
    )
    return compute_tau_distill_loss(
        outputs=outputs,
        loss_decay_gamma=float(model_args.loss_decay_gamma),
        soft_ce_alpha=float(model_args.soft_ce_alpha),
        l1_loss_alpha=float(model_args.l1_loss_alpha),
        tau_loss_alpha=float(model_args.tau_loss_alpha),
    )

"""4-layer Pure Causal AR Context-Cross-Attention draft model.

Replaces blind MASK-slot parallel drafting with a 4-layer causal transformer decoder
(H=1024, I=2048, 16Q/8KV) conditioned on dual projections (early/late) of the frozen
target's 5 hidden-state taps [1, 7, 13, 19, 26] plus the exact causal prefix of
previously sampled tokens [t_anchor, t_0, ..., t_{k-1}].

During training, all 512 anchor blocks x 7 slots execute in ONE parallel causal
flex_attention pass (mathematically identical to step-by-step KV-cached AR decoding
at eval, with zero exposure bias on accepted prefixes).
"""
from __future__ import annotations

import copy
from typing import Callable, Optional

import torch
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask

from transformers.cache_utils import Cache
from transformers.models.qwen3.modeling_qwen3 import (
    ALL_ATTENTION_FUNCTIONS,
    FlashAttentionKwargs,
    GradientCheckpointingLayer,
    Qwen3MLP,
    Qwen3PreTrainedModel,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    eager_attention_forward,
    rotate_half,
)
from typing_extensions import Tuple, Unpack

from deepspec.eval.harness_sampler import probs_from_logits as _probs_from_logits
from deepspec.lib.dspark_common import (
    DSparkForwardOutput,
    build_eval_mask,
    create_position_ids,
    log_sampler_stats,
    sample_anchor_positions,
    validate_target_layer_ids,
)
from deepspec.utils.sampling import sample_tokens


def _draw_next(step_logits, *, temperature, sampler):
    if sampler is None:
        return sample_tokens(step_logits.unsqueeze(1), temperature=temperature).squeeze(1)
    return sampler.draw(_probs_from_logits(step_logits, temperature))


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_len = q.size(-2)
    q_embed = (q * cos[..., -q_len:, :]) + (rotate_half(q) * sin[..., -q_len:, :])
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def create_causal_ar_attention_mask(
    *,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    seq_len: int,
    block_size: int,
    device: torch.device,
):
    def ar_mask_mod(b, h, q_idx, kv_idx):
        del h
        q_block_id = q_idx // block_size
        q_slot = q_idx % block_size
        anchor_pos = anchor_positions[b, q_block_id]
        is_context = kv_idx < seq_len
        mask_context = is_context & (kv_idx < anchor_pos)
        is_draft = kv_idx >= seq_len
        kv_block_id = (kv_idx - seq_len) // block_size
        kv_slot = (kv_idx - seq_len) % block_size
        mask_draft = is_draft & (q_block_id == kv_block_id) & (kv_slot <= q_slot)
        is_valid_block = block_keep_mask[b, q_block_id]
        return (mask_context | mask_draft) & is_valid_block

    bsz, num_blocks = anchor_positions.shape
    return create_block_mask(
        ar_mask_mod,
        B=bsz,
        H=None,
        Q_LEN=num_blocks * block_size,
        KV_LEN=seq_len + num_blocks * block_size,
        device=device,
    )


def _create_eager_causal_mask(
    *,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    seq_len: int,
    block_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    bsz, num_blocks = anchor_positions.shape
    q_len = num_blocks * block_size
    kv_len = seq_len + q_len
    q_idx = torch.arange(q_len, device=device)
    kv_idx = torch.arange(kv_len, device=device)
    q_block = q_idx // block_size
    q_slot = q_idx % block_size
    anchor_for_q = anchor_positions[:, q_block]
    valid_q = block_keep_mask[:, q_block]

    is_ctx = kv_idx < seq_len
    mask_ctx = is_ctx.view(1, 1, kv_len) & (kv_idx.view(1, 1, kv_len) < anchor_for_q.unsqueeze(-1))

    is_draft = kv_idx >= seq_len
    kv_block = (kv_idx - seq_len).clamp(min=0) // block_size
    kv_slot = (kv_idx - seq_len).clamp(min=0) % block_size
    same_block = q_block.view(1, q_len, 1) == kv_block.view(1, 1, kv_len)
    slot_ok = kv_slot.view(1, 1, kv_len) <= q_slot.view(1, q_len, 1)
    mask_draft = is_draft.view(1, 1, kv_len) & same_block & slot_ok

    allow = (mask_ctx | mask_draft) & valid_q.unsqueeze(-1)
    neg_inf = torch.finfo(dtype).min
    out = torch.where(
        allow,
        torch.zeros((), dtype=dtype, device=device),
        torch.full((), neg_inf, dtype=dtype, device=device),
    )
    return out.unsqueeze(1)


class Qwen3CausalARAttention(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = int(layer_idx)
        self.head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = (
            self.num_attention_heads // self.num_key_value_heads
        )
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = False
        self.q_proj = nn.Linear(
            config.hidden_size,
            self.num_attention_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            self.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.separate_target_kv = bool(getattr(config, "separate_target_kv", False))
        if self.separate_target_kv:
            self.target_k_proj = nn.Linear(
                config.hidden_size,
                self.num_key_value_heads * self.head_dim,
                bias=config.attention_bias,
            )
            self.target_v_proj = nn.Linear(
                config.hidden_size,
                self.num_key_value_heads * self.head_dim,
                bias=config.attention_bias,
            )
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.sliding_window = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden_states: Optional[torch.Tensor],
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, q_len = hidden_states.shape[:-1]
        q = self.q_proj(hidden_states).view(
            bsz, q_len, self.num_attention_heads, self.head_dim
        )
        q = self.q_norm(q).transpose(1, 2)

        if target_hidden_states is not None:
            if self.separate_target_kv:
                k_ctx = self.target_k_proj(target_hidden_states)
                v_ctx = self.target_v_proj(target_hidden_states)
                k_dft = self.k_proj(hidden_states)
                v_dft = self.v_proj(hidden_states)
                kv_len = k_ctx.shape[1] + q_len
                k = torch.cat([k_ctx, k_dft], dim=1).view(
                    bsz, kv_len, self.num_key_value_heads, self.head_dim
                )
                v = torch.cat([v_ctx, v_dft], dim=1).view(
                    bsz, kv_len, self.num_key_value_heads, self.head_dim
                )
            else:
                kv_in = torch.cat([target_hidden_states, hidden_states], dim=1)
                kv_len = kv_in.shape[1]
                k = self.k_proj(kv_in).view(
                    bsz, kv_len, self.num_key_value_heads, self.head_dim
                )
                v = self.v_proj(kv_in).view(
                    bsz, kv_len, self.num_key_value_heads, self.head_dim
                )
        else:
            k = self.k_proj(hidden_states).view(
                bsz, q_len, self.num_key_value_heads, self.head_dim
            )
            v = self.v_proj(hidden_states).view(
                bsz, q_len, self.num_key_value_heads, self.head_dim
            )
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            k, v = past_key_values.update(k, v, self.layer_idx, cache_kwargs)

        if (
            self.config._attn_implementation == "flex_attention"
            and self.num_key_value_groups > 1
        ):
            kv_seq_len = k.shape[-2]
            k = k.repeat_interleave(self.num_key_value_groups, dim=1)
            v = v.repeat_interleave(self.num_key_value_groups, dim=1)
            k = k.reshape(bsz, self.num_attention_heads, kv_seq_len, self.head_dim)
            v = v.reshape(bsz, self.num_attention_heads, kv_seq_len, self.head_dim)

        attn_fn: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attn_fn = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
        attn_is_causal = bool(kwargs.get("is_causal", False))
        self.is_causal = attn_is_causal
        kwargs["is_causal"] = attn_is_causal
        attn_output, attn_weights = attn_fn(
            self,
            q,
            k,
            v,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        attn_output = attn_output.reshape(
            bsz, q_len, self.num_attention_heads * self.head_dim
        )
        return self.o_proj(attn_output), attn_weights


class Qwen3CausalARDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen3CausalARAttention(config=config, layer_idx=layer_idx)
        mlp_cfg = copy.copy(config)
        mlp_cfg.intermediate_size = int(
            getattr(config, "ar_intermediate_size", config.intermediate_size)
        )
        self.mlp = Qwen3MLP(mlp_cfg)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        target_hidden_states: Optional[torch.Tensor] = None,
        hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            target_hidden_states=target_hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )[0]
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class Qwen3CausalARModel(Qwen3PreTrainedModel):
    _no_split_modules = ["Qwen3CausalARDecoderLayer"]

    def __init__(self, config) -> None:
        super().__init__(config)
        self.config = config
        self.target_layer_ids = list(config.target_layer_ids)
        self.block_size = int(config.block_size)
        self.mask_token_id = int(config.mask_token_id)
        self.num_anchors = int(config.num_anchors)
        self.num_ar_layers = int(config.num_hidden_layers)
        self.split_layer = self.num_ar_layers // 2

        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
            padding_idx=getattr(config, "pad_token_id", None),
        )
        # Dual target-tap projections: early layers and late layers can specialize across taps [1,7,13,19,26]
        tap_dim = len(self.target_layer_ids) * config.hidden_size
        self.fc_early = nn.Linear(tap_dim, config.hidden_size, bias=False)
        self.hidden_norm_early = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.fc_late = nn.Linear(tap_dim, config.hidden_size, bias=False)
        self.hidden_norm_late = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.anchor_fuse = bool(getattr(config, "anchor_fuse", False))
        if self.anchor_fuse:
            self.anchor_e_norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.anchor_c_norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.anchor_in_proj = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)

        self.slot_embed = nn.Parameter(torch.zeros(self.block_size, config.hidden_size))
        self.layers = nn.ModuleList(
            [
                Qwen3CausalARDecoderLayer(config, layer_idx)
                for layer_idx in range(self.num_ar_layers)
            ]
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.block_temp_calibration = bool(
            getattr(config, "block_temp_calibration", True)
        )
        self.block_log_temps = None
        if self.block_temp_calibration:
            self.block_log_temps = nn.Parameter(torch.zeros(self.block_size))

        self.post_init()

        with torch.no_grad():
            self.slot_embed.zero_()
            if self.block_log_temps is not None:
                self.block_log_temps.zero_()

    def initialize_embeddings_and_head(
        self,
        *,
        embed_tokens: nn.Module,
        lm_head: nn.Module,
        freeze: bool = True,
    ):
        assert self.embed_tokens.weight.shape == embed_tokens.weight.shape
        assert self.lm_head.weight.shape == lm_head.weight.shape
        with torch.no_grad():
            self.embed_tokens.weight.copy_(embed_tokens.weight.detach())
            self.lm_head.weight.copy_(lm_head.weight.detach())
        if freeze:
            self.set_embedding_head_trainable(False)

    def set_embedding_head_trainable(self, trainable: bool):
        self.embed_tokens.requires_grad_(trainable)
        self.lm_head.requires_grad_(trainable)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    def sample_draft_tokens_ar(
        self,
        *,
        target_hidden_states: torch.Tensor,
        first_prev_token_ids: torch.Tensor,
        position_ids: torch.LongTensor,
        start: int,
        past_key_values: Cache,
        temperature: float = 1.0,
        sampler=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx_early = self.hidden_norm_early(self.fc_early(target_hidden_states))
        ctx_late = self.hidden_norm_late(self.fc_late(target_hidden_states))
        cache_len = past_key_values.get_seq_length()
        prev = first_prev_token_ids
        tokens, logits_out = [], []

        for k in range(self.block_size):
            emb_k = self.embed_tokens(prev).unsqueeze(1)
            if k == 0 and self.anchor_fuse:
                anchor_ctx = ctx_early[:, -1:, :]
                delta_0 = self.anchor_in_proj(
                    torch.cat(
                        [self.anchor_e_norm(emb_k), self.anchor_c_norm(anchor_ctx.to(emb_k.dtype))],
                        dim=-1,
                    )
                )
                emb_k = emb_k + delta_0
            x_k = emb_k + self.slot_embed[k].view(1, 1, -1)
            if k == 0:
                step_pos_ids = position_ids[:, cache_len : start + 1]
                step_ctx_early = ctx_early
                step_ctx_late = ctx_late
            else:
                step_pos_ids = position_ids[:, start + k : start + k + 1]
                step_ctx_early = None
                step_ctx_late = None

            pos_emb_k = self.rotary_emb(x_k, step_pos_ids)
            for idx, layer in enumerate(self.layers):
                step_ctx = step_ctx_early if idx < self.split_layer else step_ctx_late
                x_k = layer(
                    hidden_states=x_k,
                    target_hidden_states=step_ctx,
                    attention_mask=None,
                    position_ids=step_pos_ids,
                    past_key_value=past_key_values,
                    use_cache=True,
                    position_embeddings=pos_emb_k,
                    is_causal=False,
                )

            h_out = self.norm(x_k[:, 0, :])
            step_logits = self.compute_logits(h_out)
            if self.block_log_temps is not None:
                step_logits = step_logits / self.block_log_temps[k].exp()
            prev = _draw_next(step_logits, temperature=temperature, sampler=sampler)
            tokens.append(prev)
            logits_out.append(step_logits)

        past_key_values.crop(start)
        return torch.stack(tokens, dim=1), torch.stack(logits_out, dim=1)

    def forward(
        self,
        input_ids: torch.Tensor,
        target_hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        target_last_hidden_states: Optional[torch.Tensor] = None,
    ) -> DSparkForwardOutput:
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        anchor_positions, block_keep_mask = sample_anchor_positions(
            seq_len=seq_len,
            loss_mask=loss_mask,
            num_anchors=self.num_anchors,
            device=device,
        )
        num_blocks = anchor_positions.size(1)

        label_offsets = torch.arange(1, self.block_size + 1, device=device).view(1, 1, -1)
        label_indices = anchor_positions.unsqueeze(-1) + label_offsets
        safe_label_indices = label_indices.clamp(max=seq_len - 1)
        safe_label_indices = torch.where(
            block_keep_mask.unsqueeze(-1),
            safe_label_indices,
            torch.zeros_like(safe_label_indices),
        )
        target_ids = torch.gather(
            input_ids.unsqueeze(1).expand(-1, num_blocks, -1),
            2,
            safe_label_indices,
        )
        aligned_target_logits = None
        if target_last_hidden_states is not None:
            target_pred_indices = (safe_label_indices - 1).clamp(min=0)
            aligned_target_hidden = torch.gather(
                target_last_hidden_states.unsqueeze(1).expand(-1, num_blocks, -1, -1),
                2,
                target_pred_indices.unsqueeze(-1).expand(
                    -1, -1, -1, target_last_hidden_states.size(-1)
                ),
            )
            aligned_target_logits = self.compute_logits(aligned_target_hidden)

        eval_mask = build_eval_mask(
            seq_len=seq_len,
            loss_mask=loss_mask,
            label_indices=label_indices,
            safe_label_indices=safe_label_indices,
            block_keep_mask=block_keep_mask,
        )
        anchor_token_ids = torch.gather(input_ids, 1, anchor_positions)
        prev_token_ids = torch.cat(
            [anchor_token_ids.unsqueeze(-1), target_ids[:, :, :-1]], dim=-1
        )
        # Mask invalid dummy blocks to mask_token_id for clean embeddings
        prev_token_ids = torch.where(
            block_keep_mask.unsqueeze(-1),
            prev_token_ids,
            torch.full_like(prev_token_ids, self.mask_token_id),
        )

        ctx_early = self.hidden_norm_early(self.fc_early(target_hidden_states))
        ctx_late = self.hidden_norm_late(self.fc_late(target_hidden_states))

        emb_4d = self.embed_tokens(prev_token_ids)
        if self.anchor_fuse:
            anchor_ctx_idx = (anchor_positions - 1).clamp(min=0)
            anchor_ctx = torch.gather(
                ctx_early,
                1,
                anchor_ctx_idx.unsqueeze(-1).expand(-1, -1, ctx_early.size(-1)),
            )
            emb_0 = emb_4d[:, :, 0, :]
            delta_0 = self.anchor_in_proj(
                torch.cat(
                    [self.anchor_e_norm(emb_0), self.anchor_c_norm(anchor_ctx.to(emb_0.dtype))],
                    dim=-1,
                )
            )
            emb_4d = torch.cat(
                [(emb_0 + delta_0).unsqueeze(2), emb_4d[:, :, 1:, :]],
                dim=2,
            )

        hidden_states = (
            emb_4d + self.slot_embed.view(1, 1, self.block_size, -1)
        ).reshape(bsz, num_blocks * self.block_size, -1)

        context_position_ids = (
            torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        )
        draft_position_ids = create_position_ids(anchor_positions, self.block_size)
        full_position_ids = torch.cat([context_position_ids, draft_position_ids], dim=1)

        if self.config._attn_implementation == "eager":
            ar_attn_mask = _create_eager_causal_mask(
                anchor_positions=anchor_positions,
                block_keep_mask=block_keep_mask,
                seq_len=seq_len,
                block_size=self.block_size,
                device=device,
                dtype=hidden_states.dtype,
            )
        else:
            ar_attn_mask = create_causal_ar_attention_mask(
                anchor_positions=anchor_positions,
                block_keep_mask=block_keep_mask,
                seq_len=seq_len,
                block_size=self.block_size,
                device=device,
            )

        position_embeddings = self.rotary_emb(hidden_states, full_position_ids)

        for idx, layer in enumerate(self.layers):
            layer_ctx = ctx_early if idx < self.split_layer else ctx_late
            hidden_states = layer(
                hidden_states=hidden_states,
                target_hidden_states=layer_ctx,
                attention_mask=ar_attn_mask,
                position_ids=full_position_ids,
                position_embeddings=position_embeddings,
            )

        output_hidden = self.norm(hidden_states)
        draft_logits = self.compute_logits(output_hidden).reshape(
            bsz, num_blocks, self.block_size, -1
        )
        if self.block_log_temps is not None:
            log_temps = self.block_log_temps.view(1, 1, -1)
            draft_logits = draft_logits / log_temps.exp().unsqueeze(-1)

        log_sampler_stats(
            seq_len=seq_len,
            loss_mask=loss_mask,
            eval_mask=eval_mask,
            block_keep_mask=block_keep_mask,
            block_size=self.block_size,
            num_anchors=self.num_anchors,
        )

        return DSparkForwardOutput(
            draft_logits=draft_logits,
            target_ids=target_ids,
            eval_mask=eval_mask,
            block_keep_mask=block_keep_mask,
            confidence_pred=None,
            aligned_target_logits=aligned_target_logits,
        )


TRAIN_ATTN_IMPLEMENTATION = "flex_attention"
MODEL_CLASS = Qwen3CausalARModel


def build_draft_config(*, target_config, model_args):
    num_target_layers = int(target_config.num_hidden_layers)
    num_ar_layers = int(model_args.num_ar_layers)
    target_layer_ids = validate_target_layer_ids(
        model_args.target_layer_ids, num_target_layers
    )

    draft_config = copy.deepcopy(target_config)
    draft_config.architectures = ["Qwen3CausalARModel"]
    draft_config.num_target_layers = num_target_layers
    draft_config.num_hidden_layers = num_ar_layers
    draft_config.ar_intermediate_size = int(
        model_args.get("ar_intermediate_size", target_config.intermediate_size)
    )
    draft_config.separate_target_kv = bool(
        model_args.get("separate_target_kv", False)
    )
    draft_config.anchor_fuse = bool(
        model_args.get("anchor_fuse", False)
    )
    draft_config.block_size = int(model_args.block_size)
    draft_config.tie_word_embeddings = False
    draft_config.layer_types = ["full_attention"] * num_ar_layers
    draft_config._attn_implementation = TRAIN_ATTN_IMPLEMENTATION
    draft_config.mask_token_id = int(model_args.mask_token_id)
    draft_config.target_layer_ids = target_layer_ids
    draft_config.num_anchors = int(model_args.num_anchors)
    draft_config.block_temp_calibration = bool(
        model_args.get("block_temp_calibration", True)
    )
    draft_config.loss_decay_gamma = float(model_args.get("loss_decay_gamma", 4.0))
    return draft_config


def build_draft_model(*, target_config, model_args):
    return Qwen3CausalARModel(
        build_draft_config(target_config=target_config, model_args=model_args)
    )


__all__ = [
    "MODEL_CLASS",
    "Qwen3CausalARModel",
    "TRAIN_ATTN_IMPLEMENTATION",
    "build_draft_config",
    "build_draft_model",
]

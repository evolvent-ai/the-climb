"""Eval-time proposal hooks for the 4-layer Pure Causal AR Context-Cross-Attention drafter."""
from __future__ import annotations

from types import SimpleNamespace

import torch
from transformers import DynamicCache

from deepspec.eval.base_evaluator import DraftProposal
from deepspec.lib.dspark_common import extract_context_feature


def max_proposal_tokens(model) -> int:
    return int(model.block_size)


def init_context(model, *, initial_output, output_ids, position_ids, num_input_tokens):
    return SimpleNamespace(
        past_key_values_ar=DynamicCache(),
        target_hidden_states=extract_context_feature(
            initial_output.hidden_states, model.target_layer_ids
        ),
    )


def propose(
    model,
    *,
    context,
    output_ids,
    position_ids,
    start,
    stop_token_ids,
    sampler,
    temperature,
):
    block_size = max_proposal_tokens(model)
    first_prev = output_ids[:, start]
    sampled_tokens, _ = model.sample_draft_tokens_ar(
        target_hidden_states=context.target_hidden_states,
        first_prev_token_ids=first_prev,
        position_ids=position_ids,
        start=start,
        past_key_values=context.past_key_values_ar,
        temperature=temperature,
        sampler=sampler,
    )
    verify_input_ids = torch.cat([first_prev.unsqueeze(1), sampled_tokens], dim=1)
    return DraftProposal(
        draft_token_count=int(block_size), verify_input_ids=verify_input_ids
    )


def update(model, context, verification):
    verified_target_hidden = extract_context_feature(
        verification.target_output.hidden_states, model.target_layer_ids
    )
    context.target_hidden_states = verified_target_hidden[
        :, : verification.accepted_draft_tokens + 1, :
    ]

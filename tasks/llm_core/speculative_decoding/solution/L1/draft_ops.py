"""Eval-time proposal hooks for the DSpark family (block-parallel draft: the
gamma MASK slots are filled in ONE draft forward; the markov head, when present,
then applies its previous-token correction position by position). Adapted from
DeepSpec @005e03b8 eval/dspark/{evaluator,draft_ops}.py.

Harness contract (deepspec/evaluate.py calls exactly these):
    max_proposal_tokens(model) -> int                      (<= 7)
    init_context(model, *, initial_output, output_ids, position_ids, num_input_tokens) -> ctx
    propose(model, *, context, output_ids, position_ids, start, stop_token_ids, sampler, temperature)
        -> DraftProposal(draft_token_count, verify_input_ids)
    update(model, context, verification)
Every draft token MUST come from sampler.draw(q); the harness verifies the
proposal against its own ledger of (q, token) pairs.
"""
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
        past_key_values_draft=DynamicCache(),
        target_hidden_states=extract_context_feature(initial_output.hidden_states, model.target_layer_ids),
    )


def _forward_draft_block(model, *, draft_input_ids, position_ids, past_key_values_draft,
                         target_hidden_states, start, block_size):
    cache_len = past_key_values_draft.get_seq_length()
    block_hidden = model._forward_backbone(
        target_hidden_states=target_hidden_states,
        noise_embedding=model.embed_tokens(draft_input_ids),
        position_ids=position_ids[:, cache_len : start + block_size],
        attention_mask=None,
        past_key_values=past_key_values_draft,
        use_cache=True,
        is_causal=False,
    )
    past_key_values_draft.crop(start)
    return block_hidden


def propose(model, *, context, output_ids, position_ids, start, stop_token_ids, sampler, temperature):
    block_size = max_proposal_tokens(model)
    draft_input_ids = torch.full((output_ids.size(0), block_size), int(model.mask_token_id),
                                 dtype=torch.long, device=output_ids.device)
    draft_input_ids[:, 0] = output_ids[:, start]
    block_hidden = _forward_draft_block(
        model, draft_input_ids=draft_input_ids, position_ids=position_ids,
        past_key_values_draft=context.past_key_values_draft,
        target_hidden_states=context.target_hidden_states, start=start, block_size=block_size)
    proposal_hidden_states = block_hidden[:, :block_size, :]
    base_draft_logits = model.compute_logits(proposal_hidden_states)
    sampled_tokens, _corrected_logits = model.sample_draft_tokens(
        base_draft_logits, first_prev_token_ids=draft_input_ids[:, 0],
        temperature=temperature, hidden_states=proposal_hidden_states, sampler=sampler)
    verify_input_ids = torch.cat([draft_input_ids[:, :1], sampled_tokens], dim=1)
    return DraftProposal(draft_token_count=int(block_size), verify_input_ids=verify_input_ids)


def update(model, context, verification):
    verified_target_hidden = extract_context_feature(
        verification.target_output.hidden_states, model.target_layer_ids)
    context.target_hidden_states = verified_target_hidden[:, : verification.accepted_draft_tokens + 1, :]

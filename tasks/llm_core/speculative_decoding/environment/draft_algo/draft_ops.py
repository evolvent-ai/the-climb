"""Eval-time proposal hooks for the Eagle3 package (autoregressive draft loop,
adapted from DeepSpec @005e03b8 eval/eagle3/evaluator.py).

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

from deepspec.eval.base_evaluator import DraftProposal, has_stop_token
from deepspec.eval.harness_sampler import probs_from_logits
from deepspec.lib.eagle3_common import extract_eagle3_context_feature


def max_proposal_tokens(model) -> int:
    return int(model.ttt_length)


def init_context(model, *, initial_output, output_ids, position_ids, num_input_tokens):
    # Training pairs target hidden state i with token i + 1 while the draft RoPE
    # position stays at i; keep that convention when pre-filling the draft cache.
    assert int(model.config.draft_num_hidden_layers) == 1, (
        "this cache-extension scheme is only valid for a single draft layer"
    )
    target_hidden = extract_eagle3_context_feature(initial_output.hidden_states, model.target_layer_ids)
    shifted_prompt_ids = torch.cat(
        [output_ids[:, 1:num_input_tokens], output_ids[:, num_input_tokens : num_input_tokens + 1]], dim=1
    )
    draft_cache = DynamicCache()
    draft_hidden = model.extend_draft_cache(
        hidden_states=target_hidden, input_ids=shifted_prompt_ids,
        position_ids=position_ids[:, :num_input_tokens], past_key_values=draft_cache,
    )
    return SimpleNamespace(draft_cache=draft_cache, draft_hidden=draft_hidden, position_ids=position_ids,
                           current_pos=num_input_tokens, cache_len_before=0)


def propose(model, *, context, output_ids, position_ids, start, stop_token_ids, sampler, temperature):
    context.cache_len_before = context.draft_cache.get_seq_length()
    candidate_ids = [output_ids[:, start : start + 1]]
    proposal_hidden = context.draft_hidden
    next_position = start
    drawn = 0
    for _ in range(max_proposal_tokens(model)):
        draft_logits = model.compute_logits(proposal_hidden)          # [1, 1, V]
        q = probs_from_logits(draft_logits[:, -1, :], temperature)     # [1, V]
        next_token = sampler.draw(q).view(1, 1)                        # harness-owned draw
        drawn += 1
        candidate_ids.append(next_token)
        if has_stop_token(next_token, stop_token_ids):
            break
        proposal_hidden = model(
            hidden_states=proposal_hidden, input_ids=next_token,
            position_ids=context.position_ids[:, next_position : next_position + 1],
            past_key_values=context.draft_cache, use_cache=True,
        )
        next_position += 1
    return DraftProposal(draft_token_count=drawn, verify_input_ids=torch.cat(candidate_ids, dim=1))


def update(model, context, verification):
    assert verification.committed_tokens is not None
    committed_length = int(verification.committed_tokens.shape[1])
    context.draft_cache.crop(int(context.cache_len_before))
    committed_hidden = extract_eagle3_context_feature(
        verification.target_output.hidden_states, model.target_layer_ids
    )[:, :committed_length, :]
    context.draft_hidden = model.extend_draft_cache(
        hidden_states=committed_hidden, input_ids=verification.committed_tokens,
        position_ids=context.position_ids[:, context.current_pos : context.current_pos + committed_length],
        past_key_values=context.draft_cache,
    )
    context.current_pos += committed_length

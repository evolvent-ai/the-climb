"""Speculative-decoding loop + lossless verification (frozen).

Adapted from DeepSpec @005e03b8 eval/base_evaluator.py. Differences from
upstream are the task's anti-cheat, record-keeping and probability checks:
  * the drafter proposes through a HarnessSampler (harness_sampler.py); the
    proposal it returns is checked against the sampler's ledger and verified
    against the ledger's q, never against drafter-reported probabilities;
  * per-round propose/verify wall-clock is recorded (cost diagnostics);
  * acceptance uses the actual positive ledger q, without a probability floor;
  * the dataset loader takes an explicit prompts file (dev or hidden split
    materialized by scripts/prep_data.py) instead of an in-loop parity split.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import torch
from transformers import DynamicCache

from deepspec.eval.harness_sampler import HarnessSampler, ShapeContractError
from deepspec.utils.sampling import (
    gather_token_probs,
    logits_to_probs,
    sample_from_probs,
    sample_residual,
)


def load_prompts(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            turns = row.get("turns")
            assert (
                isinstance(turns, list)
                and len(turns) > 0
                and all(isinstance(turn, str) for turn in turns)
            ), f"{path}:{line_number} must contain a non-empty string list field `turns`."
            row["turns"] = turns[:1]
            rows.append(row)
    return rows


def trim_output_ids(output_ids, num_input_tokens, stop_token_ids):
    if stop_token_ids is None:
        return output_ids
    stop_token_tensor = torch.tensor(stop_token_ids, device=output_ids.device)
    stop_token_indices = torch.isin(
        output_ids[0][num_input_tokens:], stop_token_tensor
    ).nonzero(as_tuple=True)[0]
    if stop_token_indices.numel() == 0:
        return output_ids
    return output_ids[:, : num_input_tokens + stop_token_indices[0] + 1]


def has_stop_token(token_ids, stop_token_ids) -> bool:
    if stop_token_ids is None:
        return False
    stop_token_tensor = torch.tensor(stop_token_ids, device=token_ids.device)
    return bool(torch.isin(token_ids, stop_token_tensor).any().item())


def resolve_stop_token_ids(target_model, tokenizer):
    generation_config = getattr(target_model, "generation_config", None)
    eos_token_id = getattr(generation_config, "eos_token_id", None)
    if eos_token_id is None:
        eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None:
        return None
    if isinstance(eos_token_id, int):
        return [int(eos_token_id)]
    out = []
    for token_id in eos_token_id:
        token_id = int(token_id)
        if token_id not in out:
            out.append(token_id)
    return out


def assert_no_final_target_layer(target_model, target_layer_ids) -> None:
    target_config = target_model.config
    if hasattr(target_config, "text_config"):
        target_config = target_config.text_config
    last_layer_id = int(target_config.num_hidden_layers) - 1
    assert last_layer_id not in [int(x) for x in target_layer_ids], (
        "target_layer_ids must not include the final target decoder layer"
    )


@dataclass
class DraftProposal:
    draft_token_count: int
    verify_input_ids: torch.Tensor
    draft_probs: torch.Tensor | None = None   # IGNORED by the harness (ledger q is used)


@dataclass
class VerificationResult:
    target_output: Any
    target_probs: torch.Tensor
    accept_prefix_mask: torch.Tensor | None
    accepted_draft_tokens: int
    next_token: torch.Tensor
    effective_proposal_length: int
    terminated_by_stop_token: bool = False
    committed_tokens: torch.Tensor | None = None


def _ledger_checked_proposal(proposal: DraftProposal, sampler: HarnessSampler, current_token_ids):
    """Rebuild the proposal from the sampler's ledger; raise on any mismatch."""
    probs, tokens = sampler.ledger()
    n = 0 if tokens is None else int(tokens.size(1))
    if int(proposal.draft_token_count) != n:
        raise ShapeContractError(
            f"proposal declares {proposal.draft_token_count} draft tokens but {n} were drawn"
        )
    if proposal.verify_input_ids.dim() != 2 or proposal.verify_input_ids.size(0) != 1:
        raise ShapeContractError("verify_input_ids must be [1, 1 + draft_token_count]")
    if int(proposal.verify_input_ids.size(1)) != n + 1:
        raise ShapeContractError(
            f"verify_input_ids has {proposal.verify_input_ids.size(1)} columns, expected {n + 1}"
        )
    if not torch.equal(proposal.verify_input_ids[:, :1], current_token_ids):
        raise ShapeContractError("verify_input_ids must start with the current accepted token")
    if n > 0 and not torch.equal(proposal.verify_input_ids[:, 1:].long(), tokens.long()):
        raise ShapeContractError("proposal tokens differ from the tokens the harness drew")
    return DraftProposal(
        draft_token_count=n,
        verify_input_ids=proposal.verify_input_ids.long(),
        draft_probs=probs,
    )


def verify_draft_tokens(
    *,
    target_model,
    proposal: DraftProposal,
    position_ids,
    start: int,
    past_key_values_target: DynamicCache,
    temperature: float,
    max_proposal_tokens: int,
    stop_token_ids=None,
) -> VerificationResult:
    """Lossless rejection sampling against the target and the sampled ledger q."""
    if proposal.draft_token_count > max_proposal_tokens:
        raise ShapeContractError(
            f"draft_token_count {proposal.draft_token_count} > gamma {max_proposal_tokens}"
        )
    draft_token_count = int(proposal.draft_token_count)
    verify_length = draft_token_count + 1
    verify_position_ids = position_ids[:, start : start + verify_length]
    target_output = target_model(
        input_ids=proposal.verify_input_ids,
        position_ids=verify_position_ids,
        past_key_values=past_key_values_target,
        use_cache=True,
        output_hidden_states=True,
    )
    target_probs = logits_to_probs(target_output.logits, float(temperature))

    accept_prefix_mask = None
    if draft_token_count > 0:
        assert proposal.draft_probs is not None
        proposed_tokens = proposal.verify_input_ids[:, 1:]
        selected_target_probs = gather_token_probs(target_probs[:, :-1, :], proposed_tokens)
        selected_draft_probs = gather_token_probs(proposal.draft_probs, proposed_tokens)
        if not bool(torch.isfinite(selected_draft_probs).all()) or bool((selected_draft_probs <= 0).any()):
            raise ShapeContractError("sampled token must have finite positive ledger q")
        accept_prob = torch.clamp(selected_target_probs / selected_draft_probs, max=1.0)
        accept_mask = (torch.rand_like(accept_prob) < accept_prob).to(torch.int64)
        accept_prefix_mask = accept_mask.cumprod(dim=1)
        accepted_draft_tokens = int(accept_prefix_mask.sum(dim=1)[0].item())
    else:
        accepted_draft_tokens = 0

    effective_proposal_length = draft_token_count
    terminated_by_stop_token = False
    if stop_token_ids and accepted_draft_tokens > 0:
        accepted_slice = proposal.verify_input_ids[0, 1 : accepted_draft_tokens + 1]
        stop_tensor = torch.tensor(stop_token_ids, device=accepted_slice.device, dtype=accepted_slice.dtype)
        eos_hits = torch.isin(accepted_slice, stop_tensor).nonzero(as_tuple=True)[0]
        if eos_hits.numel() > 0:
            eos_pos = int(eos_hits[0].item())
            accepted_draft_tokens = eos_pos + 1
            effective_proposal_length = eos_pos + 1
            terminated_by_stop_token = True

    if 0 < draft_token_count and accepted_draft_tokens < draft_token_count:
        next_token = sample_residual(
            target_probs[:, accepted_draft_tokens, :],
            proposal.draft_probs[:, accepted_draft_tokens, :],
        )
    else:
        next_token = sample_from_probs(target_probs[:, -1:, :]).squeeze(1)

    committed_tokens = torch.cat(
        [proposal.verify_input_ids[:, 1 : accepted_draft_tokens + 1], next_token.unsqueeze(1)],
        dim=1,
    )
    return VerificationResult(
        target_output=target_output,
        target_probs=target_probs,
        accept_prefix_mask=accept_prefix_mask,
        accepted_draft_tokens=accepted_draft_tokens,
        next_token=next_token,
        effective_proposal_length=effective_proposal_length,
        terminated_by_stop_token=terminated_by_stop_token,
        committed_tokens=committed_tokens,
    )


def _sync_now() -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def generate_decoding_sample(
    *,
    target_model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    max_proposal_tokens: int,
    temperature: float,
    stop_token_ids,
    vocab_size: int,
    init_context: Callable[..., Any],
    propose: Callable[..., DraftProposal],
    update: Callable[[Any, VerificationResult], None],
) -> SimpleNamespace:
    """One prompt of chain speculative decoding under harness-owned sampling."""
    assert max_proposal_tokens >= 1
    assert input_ids.size(0) == 1, "only bsz=1 is supported"
    device = input_ids.device
    num_input_tokens = input_ids.shape[1]
    max_length = num_input_tokens + int(max_new_tokens)

    output_ids = torch.empty((1, max_length + max_proposal_tokens + 1), dtype=torch.long, device=device)
    position_ids = torch.arange(output_ids.shape[1], device=device).unsqueeze(0)
    past_key_values_target = DynamicCache()

    output = target_model(
        input_ids=input_ids,
        position_ids=position_ids[:, :num_input_tokens],
        past_key_values=past_key_values_target,
        use_cache=True,
        output_hidden_states=True,
        logits_to_keep=1,
    )
    output_ids[:, :num_input_tokens] = input_ids
    output_ids[:, num_input_tokens : num_input_tokens + 1] = sample_from_probs(
        logits_to_probs(output.logits, float(temperature))
    )
    start = input_ids.shape[1]
    acceptance_lengths, proposal_lengths, accepted_draft_lengths = [], [], []
    propose_s, verify_s = 0.0, 0.0

    initial_token = output_ids[:, num_input_tokens : num_input_tokens + 1]
    if has_stop_token(initial_token, stop_token_ids):
        output_ids = trim_output_ids(output_ids[:, : num_input_tokens + 1], num_input_tokens, stop_token_ids)
        return SimpleNamespace(
            output_ids=output_ids, num_input_tokens=num_input_tokens,
            num_output_tokens=output_ids.shape[1] - num_input_tokens,
            acceptance_lengths=acceptance_lengths, proposal_lengths=proposal_lengths,
            accepted_draft_lengths=accepted_draft_lengths, verify_count=0,
            propose_s=0.0, verify_s=0.0,
        )

    context = init_context(
        initial_output=output, output_ids=output_ids,
        position_ids=position_ids, num_input_tokens=num_input_tokens,
    )
    sampler = HarnessSampler(vocab_size=vocab_size, max_draws=max_proposal_tokens, temperature=temperature)

    while start < max_length:
        sampler.reset()
        t0 = _sync_now()
        raw = propose(
            context=context, output_ids=output_ids, position_ids=position_ids,
            start=start, stop_token_ids=stop_token_ids, sampler=sampler,
        )
        proposal = _ledger_checked_proposal(raw, sampler, output_ids[:, start : start + 1])
        t1 = _sync_now()
        verification = verify_draft_tokens(
            target_model=target_model, proposal=proposal, position_ids=position_ids,
            start=start, past_key_values_target=past_key_values_target,
            temperature=temperature, max_proposal_tokens=max_proposal_tokens,
            stop_token_ids=stop_token_ids,
        )
        t2 = _sync_now()
        propose_s += t1 - t0
        verify_s += t2 - t1

        proposal_lengths.append(int(verification.effective_proposal_length))
        accepted_draft_tokens = int(verification.accepted_draft_tokens)
        accepted_draft_lengths.append(accepted_draft_tokens)
        output_ids[:, start : start + accepted_draft_tokens + 1] = proposal.verify_input_ids[:, : accepted_draft_tokens + 1]

        if verification.terminated_by_stop_token:
            acceptance_lengths.append(accepted_draft_tokens)
            start += accepted_draft_tokens
            past_key_values_target.crop(start)
            break

        output_ids[:, start + accepted_draft_tokens + 1] = verification.next_token
        new_token_ids = output_ids[:, start + 1 : start + accepted_draft_tokens + 2]
        acceptance_lengths.append(accepted_draft_tokens + 1)
        start += accepted_draft_tokens + 1
        past_key_values_target.crop(start)
        update(context, verification)
        if has_stop_token(new_token_ids, stop_token_ids):
            break

    output_ids = trim_output_ids(output_ids[:, : min(start + 1, max_length)], num_input_tokens, stop_token_ids)
    return SimpleNamespace(
        output_ids=output_ids, num_input_tokens=num_input_tokens,
        num_output_tokens=output_ids.shape[1] - num_input_tokens,
        acceptance_lengths=acceptance_lengths, proposal_lengths=proposal_lengths,
        accepted_draft_lengths=accepted_draft_lengths, verify_count=len(proposal_lengths),
        propose_s=propose_s, verify_s=verify_s,
    )


__all__ = [
    "DraftProposal", "VerificationResult", "assert_no_final_target_layer",
    "generate_decoding_sample", "has_stop_token", "load_prompts",
    "resolve_stop_token_ids", "trim_output_ids", "verify_draft_tokens",
]

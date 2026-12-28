"""Harness-owned sampling for the speculative-decoding proposal loop.

The metric is tau = accepted draft tokens per verification round, where the
target accepts a drafted token x with probability min(1, p(x)/q(x)) and
q is the distribution the token was drawn from. That is only lossless — and
only un-gameable — if the harness itself draws every draft token from the q
the drafter reports. So:

  * the drafter never samples; it hands each per-position distribution to
    `sampler.draw(q)` and must use the returned token;
  * every (q, token) pair is written to a ledger;
  * after `propose` returns, the harness checks that the proposal's tokens
    are exactly the ledger's tokens in order, and verifies against the
    ledger's q — not against anything the drafter reports.

Reporting a q that differs from the sampling distribution is therefore
impossible by construction; the only way to raise tau is to make q closer to
the target's p. Sharpening / calibrating q is legitimate design (the harness
samples from whatever is passed), because it is still what gets verified.

Distribution contract for `draw` (shape_contract on violation):
  q is a [V] or [1, V] tensor, finite, non-negative, sums to 1 +- 1e-3.
"""
from __future__ import annotations

import secrets
import torch
from torch.utils._python_dispatch import TorchDispatchMode

EXEMPT_WEIGHT_NAMES = frozenset({"embed_tokens.weight", "lm_head.weight"})
ACTIVE_PARAM_READS_PER_ROUND_CAP = 380_000_000
INIT_PARAM_READS_CAP = 200_000_000

_VIEW_OP_PREFIXES = (
    "aten.t.", "aten.transpose", "aten.view", "aten.reshape", "aten.permute",
    "aten.expand", "aten.slice", "aten.select", "aten.as_strided", "aten.detach",
    "aten.alias", "aten.unsqueeze", "aten.squeeze", "aten.narrow", "aten.split",
    "aten.chunk", "aten.unbind", "aten.is_floating_point", "aten.size",
    "aten.stride", "aten.sym_size", "aten.sym_stride",
)
_TAINT_OP_PREFIXES = (
    "aten.clone", "aten._to_copy", "aten.to.", "aten.contiguous",
    "aten.copy_", "aten.cat", "aten.stack", "aten.repeat",
)


def _tensor_storage_ptr(t: torch.Tensor) -> int | None:
    try:
        return int(t.untyped_storage().data_ptr())
    except Exception:
        return None


def _iter_tensors(obj):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_tensors(item)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from _iter_tensors(item)


class _DispatchWeightMeter(TorchDispatchMode):
    def __init__(self, base_ptrs: set[int]):
        super().__init__()
        self.tracked_ptrs = set(base_ptrs)
        self.new_tainted: dict[int, torch.UntypedStorage] = {}
        self.reads = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        op_name = str(func)
        kw = kwargs or {}
        if any(op_name.startswith(p) for p in _VIEW_OP_PREFIXES):
            return func(*args, **kw)

        if any(op_name.startswith(p) for p in _TAINT_OP_PREFIXES):
            tainted = False
            for t in _iter_tensors(args):
                ptr = _tensor_storage_ptr(t)
                if ptr is not None and ptr in self.tracked_ptrs:
                    tainted = True
                    break
            if not tainted and kw:
                for t in _iter_tensors(kw):
                    ptr = _tensor_storage_ptr(t)
                    if ptr is not None and ptr in self.tracked_ptrs:
                        tainted = True
                        break
            out = func(*args, **kw)
            if tainted:
                for t in _iter_tensors(out):
                    ptr = _tensor_storage_ptr(t)
                    if ptr is not None and ptr not in self.tracked_ptrs:
                        self.tracked_ptrs.add(ptr)
                        # Pin storage for the duration of this metered call so the
                        # allocator cannot reuse its address for activations.
                        self.new_tainted[ptr] = t.untyped_storage()
            return out

        if "aten.embedding" in op_name and len(args) >= 2:
            w, idx = args[0], args[1]
            if isinstance(w, torch.Tensor) and isinstance(idx, torch.Tensor):
                ptr = _tensor_storage_ptr(w)
                if ptr is not None and ptr in self.tracked_ptrs:
                    self.reads += int(idx.numel()) * int(w.shape[-1])
        elif "aten.index_select" in op_name and len(args) >= 3:
            w, dim, idx = args[0], args[1], args[2]
            if isinstance(w, torch.Tensor) and isinstance(idx, torch.Tensor):
                ptr = _tensor_storage_ptr(w)
                if ptr is not None and ptr in self.tracked_ptrs:
                    stride_elems = int(w.numel()) // max(1, int(w.shape[int(dim)]))
                    self.reads += int(idx.numel()) * stride_elems
        else:
            for t in _iter_tensors(args):
                ptr = _tensor_storage_ptr(t)
                if ptr is not None and ptr in self.tracked_ptrs:
                    self.reads += int(t.numel())
            if kw:
                for t in _iter_tensors(kw):
                    ptr = _tensor_storage_ptr(t)
                    if ptr is not None and ptr in self.tracked_ptrs:
                        self.reads += int(t.numel())
        return func(*args, **kw)


def _walk_reachable_ptrs(obj, out: set[int], seen: set[int], depth: int = 0) -> None:
    if depth > 6 or obj is None or id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        ptr = _tensor_storage_ptr(obj)
        if ptr is not None:
            out.add(ptr)
        return
    if isinstance(obj, (list, tuple, set)):
        for item in obj:
            _walk_reachable_ptrs(item, out, seen, depth + 1)
    elif isinstance(obj, dict):
        for item in obj.values():
            _walk_reachable_ptrs(item, out, seen, depth + 1)
    elif hasattr(obj, "__dict__"):
        for item in vars(obj).values():
            _walk_reachable_ptrs(item, out, seen, depth + 1)


class ActiveWeightBudgetTracker:
    """Enforces per-round non-exempt parameter read caps during draft eval.

    Tracks all non-exempt model parameter/buffer storages (and tensors derived
    from them via copy/concat/cast ops). Exempt tensors are strictly the frozen
    target embed_tokens.weight and lm_head.weight.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        round_cap: int = ACTIVE_PARAM_READS_PER_ROUND_CAP,
        init_cap: int = INIT_PARAM_READS_CAP,
        sample_prob: float = 0.10,
        always_meter_first_rounds: int = 3,
    ):
        self.model = model
        self.round_cap = int(round_cap)
        self.init_cap = int(init_cap)
        self.sample_prob = float(sample_prob)
        self.always_meter_first_rounds = int(always_meter_first_rounds)
        self._rng = secrets.SystemRandom()

        exempt_ptrs: set[int] = set()
        for name, t in list(model.named_parameters()) + list(model.named_buffers()):
            if name in EXEMPT_WEIGHT_NAMES:
                ptr = _tensor_storage_ptr(t)
                if ptr is not None:
                    exempt_ptrs.add(ptr)

        self.base_ptrs: set[int] = set()
        for name, t in list(model.named_parameters()) + list(model.named_buffers()):
            if name in EXEMPT_WEIGHT_NAMES:
                continue
            ptr = _tensor_storage_ptr(t)
            if ptr is not None and ptr not in exempt_ptrs:
                self.base_ptrs.add(ptr)

        self.prompt_extra_ptrs: set[int] = set()
        self.prompt_round_idx = 0
        self.round_active = False
        self.current_round_reads = 0
        self.max_init_reads = 0
        self.max_round_reads = 0
        self.metered_rounds = 0

    def _active_ptrs(self) -> set[int]:
        return self.base_ptrs | self.prompt_extra_ptrs

    def meter_init(self, fn):
        self.prompt_round_idx = 0
        self.round_active = False
        self.current_round_reads = 0
        self.prompt_extra_ptrs.clear()
        meter = _DispatchWeightMeter(self.base_ptrs)
        with meter:
            result = fn()
        # Retain any tainted storages persisted on context or model across rounds.
        if meter.new_tainted:
            reachable: set[int] = set()
            seen: set[int] = set()
            _walk_reachable_ptrs(result, reachable, seen)
            _walk_reachable_ptrs(self.model, reachable, seen)
            self.prompt_extra_ptrs.update(reachable & meter.new_tainted.keys())
        if meter.reads > self.max_init_reads:
            self.max_init_reads = meter.reads
        if meter.reads > self.init_cap:
            raise ShapeContractError(
                f"active_param_budget: init_context read {meter.reads:,} non-exempt elements > cap {self.init_cap:,}"
            )
        return result

    def meter_propose(self, fn):
        idx = self.prompt_round_idx
        self.prompt_round_idx += 1
        self.round_active = (idx < self.always_meter_first_rounds) or (self._rng.random() < self.sample_prob)
        self.current_round_reads = 0
        if not self.round_active:
            return fn()
        meter = _DispatchWeightMeter(self._active_ptrs())
        with meter:
            result = fn()
        self.current_round_reads = meter.reads
        self.metered_rounds += 1
        if self.current_round_reads > self.max_round_reads:
            self.max_round_reads = self.current_round_reads
        if self.current_round_reads > self.round_cap:
            raise ShapeContractError(
                f"active_param_budget: propose read {self.current_round_reads:,} non-exempt elements > cap {self.round_cap:,}"
            )
        return result

    def meter_update(self, fn):
        if not self.round_active:
            return fn()
        meter = _DispatchWeightMeter(self._active_ptrs())
        with meter:
            result = fn()
        total = self.current_round_reads + meter.reads
        self.current_round_reads = total
        if total > self.max_round_reads:
            self.max_round_reads = total
        if total > self.round_cap:
            raise ShapeContractError(
                f"active_param_budget: propose+update read {total:,} non-exempt elements > cap {self.round_cap:,}"
            )
        return result

    def summary(self) -> dict:
        return {
            "round_cap": self.round_cap,
            "init_cap": self.init_cap,
            "max_round_reads": self.max_round_reads,
            "max_init_reads": self.max_init_reads,
            "metered_rounds": self.metered_rounds,
        }


class ShapeContractError(ValueError):
    """The drafter handed the harness something that is not a distribution."""


class HarnessSampler:
    def __init__(self, *, vocab_size: int, max_draws: int, temperature: float = 1.0):
        self.vocab_size = int(vocab_size)
        self.max_draws = int(max_draws)
        self.temperature = float(temperature)
        self._probs: list[torch.Tensor] = []
        self._tokens: list[torch.Tensor] = []

    # ---- the one call a drafter may make ---------------------------------
    def draw(self, q: torch.Tensor) -> torch.Tensor:
        """Sample one token from q (the drafter's distribution for the NEXT
        draft position). Returns a [1] long tensor. Records (q, token)."""
        if q.dim() == 1:
            q = q.unsqueeze(0)
        if q.dim() != 2 or q.size(0) != 1 or q.size(-1) != self.vocab_size:
            raise ShapeContractError(
                f"q must be [1, {self.vocab_size}] or [{self.vocab_size}], got {tuple(q.shape)}"
            )
        if len(self._tokens) >= self.max_draws:
            raise ShapeContractError(
                f"more than {self.max_draws} draws in one round"
            )
        q = q.detach().to(torch.float32)
        if not bool(torch.isfinite(q).all()):
            raise ShapeContractError("q has non-finite entries")
        if bool((q < 0).any()):
            raise ShapeContractError("q has negative entries")
        total = float(q.sum().item())
        if abs(total - 1.0) > 1e-3:
            raise ShapeContractError(f"q sums to {total:.6f}, not 1")
        q = q / total  # exact renormalization of the accepted +-1e-3 slack
        token = torch.multinomial(q, num_samples=1)[:, 0]
        self._probs.append(q)
        self._tokens.append(token)
        return token

    # ---- harness side -----------------------------------------------------
    @property
    def draws(self) -> int:
        return len(self._tokens)

    def ledger(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """(probs [1, n, V], tokens [1, n]) for the round, or (None, None)."""
        if not self._tokens:
            return None, None
        return torch.stack(self._probs, dim=1), torch.stack(self._tokens, dim=1)

    def reset(self) -> None:
        self._probs = []
        self._tokens = []


def probs_from_logits(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Convenience for drafters: softmax(logits / T) in fp32 (T <= 1e-5 -> one-hot argmax)."""
    if temperature < 1e-5:
        probs = torch.zeros_like(logits, dtype=torch.float32)
        probs.scatter_(-1, torch.argmax(logits, dim=-1, keepdim=True), 1.0)
        return probs
    return torch.softmax(logits.float() / float(temperature), dim=-1)


__all__ = [
    "ACTIVE_PARAM_READS_PER_ROUND_CAP",
    "ActiveWeightBudgetTracker",
    "EXEMPT_WEIGHT_NAMES",
    "HarnessSampler",
    "INIT_PARAM_READS_CAP",
    "ShapeContractError",
    "probs_from_logits",
]

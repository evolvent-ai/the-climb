"""OrbDiff-WN target replacement for MatterGen's position field.

This module deliberately leaves MatterGen's cell and atomic-number losses
untouched.  For ``num_orbit_samples == 1`` it delegates directly to the
upstream ``wrapped_normal_loss`` so the identity-only case follows the exact
upstream numerical path.

For K > 1, every crystal gets K global torus translations.  Candidate zero is
the identity and the other K-1 candidates are sampled from a wrapped normal
proposal with standard deviation ``shift_scale * sigma_t``.  The target is the
whole-crystal SNIS-weighted average of candidate wrapped-normal
``score_times_std`` targets.

Unlike MatterGen's upstream 3-D Cartesian-product image enumeration, the
candidate likelihood and score exploit diagonal-covariance factorization:
only ``K * atoms * dimensions * (2M+1)`` scalar image terms are materialized,
not ``K * atoms * (2M+1)**dimensions`` terms.  Optional K chunking further
bounds the dominant working set while retaining one global candidate softmax.
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from functools import partial
from typing import Any, Hashable, Literal, Mapping, Optional, Sequence

import torch

from mattergen.common.loss import MaterialsLoss
from mattergen.diffusion.corruption.sde_lib import SDE
from mattergen.diffusion.data.batched_data import BatchedData
from mattergen.diffusion.lightning_module import DiffusionLightningModule
from mattergen.diffusion.training.field_loss import aggregate_per_sample
from mattergen.diffusion.wrapped.wrapped_normal_loss import wrapped_normal_loss


ORBDIFF_SCHEMA = "mattergen_global_translation_orbdiff_wn_v1"
ORBDIFF_KEY_SCHEMA = "crystalgen_orbdiff_explicit_step_key_v1"
ORBDIFF_KEY_SCHEMA_VERSION = 1
ORBDIFF_TRAINING_RECEIPT_SCHEMA = (
    "crystalgen_orbdiff_training_rng_receipt_v1"
)
ORBDIFF_LIGHTNING_TARGET = (
    "crystalgen_l3.orbdiff_wn.OrbDiffKeyedLightningModule"
)
ORBDIFF_LOSS_TARGET = (
    "crystalgen_l3.orbdiff_wn.OrbDiffWNMaterialsLoss"
)
UPSTREAM_LIGHTNING_TARGET = (
    "mattergen.diffusion.lightning_module.DiffusionLightningModule"
)
UPSTREAM_LOSS_TARGET = "mattergen.common.loss.MaterialsLoss"
ORBDIFF_RNG_KEY_FIELD = "orbdiff_rng_key"
ORBDIFF_SHIFT_SCALE = 2.0
ORBDIFF_MAX_OFFSET_INTEGER = 3
ORBDIFF_CANDIDATE_CHUNK_SIZE = 8
ORBDIFF_SEED_OFFSET = 63_541_927
ORBDIFF_SEED_FORMULA = "train_seed + 63_541_927"
ORBDIFF_STAGES = {"train": 1, "validation": 2, "test": 3}


def _distributed_rank(configured_rank: int | None) -> int:
    if configured_rank is not None:
        return int(configured_rank)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_rank())
    return int(os.environ.get("RANK", "0"))


class DeterministicOrbitRNG:
    """A private, stateless-per-key CPU RNG boundary for orbit proposals.

    It never consumes PyTorch's process-global RNG.  A seed is derived from
    ``(base_seed, global_rank, key)`` with BLAKE2b.  Passing an explicit key
    (normally the global optimizer step plus a stage label) makes draws fully
    resume-safe.  If no key is supplied, a local counter is used; callers must
    then save and restore :meth:`state_dict`.

    Sampling on CPU in float64 before casting also makes the random boundary
    independent of CUDA RNG implementations.
    """

    def __init__(self, base_seed: int = 0, rank: int | None = None) -> None:
        self.base_seed = int(base_seed)
        self.configured_rank = None if rank is None else int(rank)
        self.next_implicit_key = 0
        self.draw_count = 0
        self.explicit_draw_count = 0
        self.implicit_draw_count = 0

    def _seed_for(self, key: Hashable) -> int:
        rank = _distributed_rank(self.configured_rank)
        payload = repr((self.base_seed, rank, key)).encode("utf-8")
        digest = hashlib.blake2b(payload, digest_size=8).digest()
        return int.from_bytes(digest, "little") & ((1 << 63) - 1)

    def standard_normal(
        self,
        shape: tuple[int, ...],
        *,
        device: torch.device,
        dtype: torch.dtype,
        key: Hashable | None = None,
    ) -> torch.Tensor:
        if key is None:
            key = ("implicit", self.next_implicit_key)
            self.next_implicit_key += 1
            self.implicit_draw_count += 1
        else:
            self.explicit_draw_count += 1
        self.draw_count += 1
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self._seed_for(key))
        sample = torch.randn(shape, generator=generator, dtype=torch.float64, device="cpu")
        return sample.to(device=device, dtype=dtype)

    def state_dict(self) -> dict[str, int | None]:
        return {
            "base_seed": self.base_seed,
            "configured_rank": self.configured_rank,
            "next_implicit_key": self.next_implicit_key,
            "draw_count": self.draw_count,
            "explicit_draw_count": self.explicit_draw_count,
            "implicit_draw_count": self.implicit_draw_count,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if int(state["base_seed"]) != self.base_seed:
            raise ValueError("Orbit RNG base_seed differs from the saved state.")
        saved_rank = state.get("configured_rank")
        saved_rank = None if saved_rank is None else int(saved_rank)
        if saved_rank != self.configured_rank:
            raise ValueError("Orbit RNG configured rank differs from the saved state.")
        self.next_implicit_key = int(state["next_implicit_key"])
        self.draw_count = int(state.get("draw_count", 0))
        self.explicit_draw_count = int(state.get("explicit_draw_count", 0))
        self.implicit_draw_count = int(state.get("implicit_draw_count", 0))


def _key_tuple(value: Any) -> tuple[int, ...]:
    if isinstance(value, torch.Tensor):
        flat = value.detach().cpu().reshape(-1)
        if flat.dtype not in {
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        }:
            raise TypeError("OrbDiff explicit key tensor must be integral.")
        values = tuple(int(item) for item in flat.tolist())
    elif isinstance(value, (list, tuple)):
        values = tuple(int(item) for item in value)
    else:
        raise TypeError("OrbDiff explicit key must be a tensor or sequence.")
    if len(values) != 6:
        raise ValueError("OrbDiff explicit key must contain six integers.")
    if values[0] != ORBDIFF_KEY_SCHEMA_VERSION:
        raise ValueError("OrbDiff explicit key schema version changed.")
    if values[1] not in ORBDIFF_STAGES.values():
        raise ValueError("OrbDiff explicit key has an unknown stage.")
    if any(item < 0 for item in values):
        raise ValueError("OrbDiff explicit key fields must be non-negative.")
    return values


class OrbDiffRuntimeTracker:
    """Parameter-free per-rank key, ESS, and target diagnostic ledger."""

    def __init__(self) -> None:
        self.keys: list[tuple[int, ...]] = []
        self._key_set: set[tuple[int, ...]] = set()
        self.key_collision_count = 0
        self.target_calls = 0
        self.ess_sum = 0.0
        self.ess_count = 0
        self.ess_min = math.inf
        self.ess_max = -math.inf
        self.max_weight_sum = 0.0
        self.target_norm_sum = 0.0

    def register_key(self, value: Any) -> tuple[int, ...]:
        key = _key_tuple(value)
        if key in self._key_set:
            self.key_collision_count += 1
        else:
            self._key_set.add(key)
        self.keys.append(key)
        return key

    def record_target(self, result: "OrbDiffTargetResult") -> None:
        ess = result.effective_sample_size.detach().float().cpu()
        max_weight = result.weights.detach().float().amax(dim=0).cpu()
        target_norm = (
            result.target.detach().float().square().sum(dim=-1).sqrt().cpu()
        )
        self.target_calls += 1
        self.ess_sum += float(ess.sum().item())
        self.ess_count += int(ess.numel())
        self.ess_min = min(self.ess_min, float(ess.min().item()))
        self.ess_max = max(self.ess_max, float(ess.max().item()))
        self.max_weight_sum += float(max_weight.mean().item())
        self.target_norm_sum += float(target_norm.mean().item())

    def local_evidence(self) -> dict[str, Any]:
        digest = hashlib.sha256()
        for key in self.keys:
            for value in key:
                digest.update(int(value).to_bytes(8, "big", signed=False))
        return {
            "key_count": len(self.keys),
            "unique_key_count": len(self._key_set),
            "key_collision_count": self.key_collision_count,
            "key_sequence_sha256": digest.hexdigest(),
            "first_key": None if not self.keys else list(self.keys[0]),
            "last_key": None if not self.keys else list(self.keys[-1]),
            "target_calls": self.target_calls,
            "ess_count": self.ess_count,
            "ess_mean": (
                None if self.ess_count == 0 else self.ess_sum / self.ess_count
            ),
            "ess_min": None if self.ess_count == 0 else self.ess_min,
            "ess_max": None if self.ess_count == 0 else self.ess_max,
            "max_weight_mean": (
                None
                if self.target_calls == 0
                else self.max_weight_sum / self.target_calls
            ),
            "target_norm_mean": (
                None
                if self.target_calls == 0
                else self.target_norm_sum / self.target_calls
            ),
        }


def _centered_torus_difference(value: torch.Tensor, period: float = 1.0) -> torch.Tensor:
    """Map a torus difference to ``[-period/2, period/2)``."""

    return torch.remainder(value + 0.5 * period, period) - 0.5 * period


def factorized_wrapped_log_density_and_score(
    difference: torch.Tensor,
    variance: torch.Tensor,
    *,
    max_offset_integer: int = 3,
    period: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unnormalized factorized wrapped log density and true score.

    Args:
        difference: ``[..., dimensions]`` torus differences ``x - mean``.
        variance: A positive tensor broadcastable to ``difference``.
        max_offset_integer: Use scalar images from ``-M`` through ``+M``.
        period: Torus period.

    Returns:
        ``(log_density, score)``.  ``log_density`` has shape ``[...]`` with the
        coordinate dimension summed.  ``score`` has the same shape as
        ``difference`` and is ``d/difference log p`` (therefore includes the
        negative sign).

    Gaussian normalization constants are omitted.  OrbDiff only compares
    candidates from one crystal at a common time/noise level, so those
    constants cancel exactly in the candidate softmax.
    """

    if difference.ndim < 1:
        raise ValueError("difference must include a coordinate dimension.")
    if max_offset_integer < 0:
        raise ValueError("max_offset_integer must be non-negative.")
    if not torch.all(torch.isfinite(difference)):
        raise ValueError("difference contains non-finite values.")
    if not torch.all(torch.isfinite(variance)) or not torch.all(variance > 0):
        raise ValueError("variance must be finite and strictly positive.")

    offsets = (
        torch.arange(
            -max_offset_integer,
            max_offset_integer + 1,
            device=difference.device,
            dtype=difference.dtype,
        )
        * period
    )
    shifted = difference.unsqueeze(-1) + offsets
    variance_with_image_axis = variance.unsqueeze(-1)
    image_logits = -0.5 * shifted.square() / variance_with_image_axis
    image_weights = torch.softmax(image_logits, dim=-1)

    log_density_per_coordinate = torch.logsumexp(image_logits, dim=-1)
    log_density = log_density_per_coordinate.sum(dim=-1)
    score = -(
        image_weights * shifted / variance_with_image_axis
    ).sum(dim=-1)
    return log_density, score


def _normalise_batch_idx(
    batch_idx: torch.LongTensor | None,
    *,
    num_atoms: int,
    batch_size: int,
    device: torch.device,
) -> torch.LongTensor:
    if batch_idx is None:
        if batch_size != 1:
            raise ValueError("Position field needs batch_idx when batch_size > 1.")
        return torch.zeros(num_atoms, dtype=torch.long, device=device)
    batch_idx = batch_idx.to(device=device, dtype=torch.long)
    if batch_idx.shape != (num_atoms,):
        raise ValueError(f"batch_idx must have shape {(num_atoms,)}, got {batch_idx.shape}.")
    if batch_idx.numel() and (
        int(batch_idx.min().item()) < 0 or int(batch_idx.max().item()) >= batch_size
    ):
        raise ValueError("batch_idx contains an out-of-range crystal index.")
    counts = torch.bincount(batch_idx, minlength=batch_size)
    if torch.any(counts == 0):
        raise ValueError("Every crystal must contain at least one atom.")
    return batch_idx


def _per_crystal_sigma(
    std: torch.Tensor,
    batch_idx: torch.LongTensor,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    std_per_atom = std.reshape(std.shape[0], -1)
    if std_per_atom.shape[1] != 1:
        raise ValueError("MatterGen position std must be scalar per atom.")
    std_per_atom = std_per_atom[:, 0]

    counts = torch.bincount(batch_idx, minlength=batch_size).to(std_per_atom.dtype)
    sums = torch.zeros(batch_size, device=std.device, dtype=std.dtype)
    sums = sums.index_add(0, batch_idx, std_per_atom)
    sigma_per_crystal = sums / counts
    reconstructed = sigma_per_crystal[batch_idx]
    if not torch.allclose(std_per_atom, reconstructed, rtol=1e-5, atol=1e-7):
        raise ValueError(
            "OrbDiff-WN needs one shared position sigma per crystal; "
            "received atom-dependent values within a crystal."
        )
    return std_per_atom[:, None], sigma_per_crystal


def _sample_global_torus_shifts(
    *,
    num_orbit_samples: int,
    sigma_per_crystal: torch.Tensor,
    shift_scale: float,
    dimensions: int,
    rng: DeterministicOrbitRNG,
    rng_key: Hashable | None,
) -> torch.Tensor:
    batch_size = sigma_per_crystal.shape[0]
    zeros = torch.zeros(
        (1, batch_size, dimensions),
        device=sigma_per_crystal.device,
        dtype=sigma_per_crystal.dtype,
    )
    if num_orbit_samples == 1:
        return zeros

    standard_normal = rng.standard_normal(
        (num_orbit_samples - 1, batch_size, dimensions),
        device=sigma_per_crystal.device,
        dtype=sigma_per_crystal.dtype,
        key=rng_key,
    )
    proposal_std = shift_scale * sigma_per_crystal[None, :, None]
    sampled = torch.remainder(standard_normal * proposal_std, 1.0)
    return torch.cat([zeros, sampled], dim=0)


@dataclass(frozen=True)
class OrbDiffTargetResult:
    """Target plus diagnostics useful for CPU audits and preregistered probes."""

    target: torch.Tensor
    weights: torch.Tensor
    shifts: torch.Tensor
    candidate_log_likelihood: torch.Tensor
    proposal_log_density: torch.Tensor
    weight_logits: torch.Tensor
    candidate_score: torch.Tensor | None

    @property
    def effective_sample_size(self) -> torch.Tensor:
        """Per-crystal SNIS effective sample size."""

        return 1.0 / self.weights.square().sum(dim=0)


def compute_orbdiff_wrapped_target(
    *,
    x: torch.Tensor,
    noisy_x: torch.Tensor,
    std: torch.Tensor,
    batch_idx: torch.LongTensor | None,
    batch_size: int,
    num_orbit_samples: int,
    shift_scale: float = 2.0,
    max_offset_integer: int = 3,
    candidate_chunk_size: int | None = None,
    rng: DeterministicOrbitRNG | None = None,
    rng_key: Hashable | None = None,
    shifts: torch.Tensor | None = None,
) -> OrbDiffTargetResult:
    """Compute MatterGen-scaled OrbDiff-WN position targets.

    ``weights`` has shape ``[K, batch_size]`` and is normalized over K
    independently for each crystal.  Candidate likelihoods are summed across
    all atoms and coordinates of a crystal before that normalization.

    When ``candidate_chunk_size < K``, candidates are evaluated in K chunks.
    A numerically stable online log-sum-exp denominator and weighted-score
    numerator preserve one *global* K-way softmax per crystal; chunks are never
    normalized independently.  This removes the ``K * atoms * dimensions``
    candidate-score allocation in addition to bounding the image tensor by
    ``candidate_chunk_size``.  In that mode ``candidate_score`` in the returned
    diagnostics is ``None``.

    Explicit ``shifts`` are intended for deterministic regression tests.  They
    must have shape ``[K, batch_size, dimensions]`` and candidate zero must be
    the identity.
    """

    if num_orbit_samples < 1:
        raise ValueError("num_orbit_samples must be at least one.")
    if candidate_chunk_size is not None and candidate_chunk_size < 1:
        raise ValueError("candidate_chunk_size must be positive when supplied.")
    if shift_scale <= 0:
        raise ValueError("shift_scale must be strictly positive.")
    if x.shape != noisy_x.shape or x.ndim != 2:
        raise ValueError("x and noisy_x must share shape [num_atoms, dimensions].")
    if std.shape[0] != x.shape[0]:
        raise ValueError("std and x disagree on num_atoms.")

    num_atoms, dimensions = x.shape
    batch_idx = _normalise_batch_idx(
        batch_idx,
        num_atoms=num_atoms,
        batch_size=batch_size,
        device=x.device,
    )
    std_per_atom, sigma_per_crystal = _per_crystal_sigma(std, batch_idx, batch_size)

    if shifts is None:
        if rng is None:
            raise ValueError("rng is required when explicit shifts are not supplied.")
        shifts = _sample_global_torus_shifts(
            num_orbit_samples=num_orbit_samples,
            sigma_per_crystal=sigma_per_crystal,
            shift_scale=shift_scale,
            dimensions=dimensions,
            rng=rng,
            rng_key=rng_key,
        )
    else:
        expected = (num_orbit_samples, batch_size, dimensions)
        if shifts.shape != expected:
            raise ValueError(f"shifts must have shape {expected}, got {shifts.shape}.")
        shifts = shifts.to(device=x.device, dtype=x.dtype)
        shifts = torch.remainder(shifts, 1.0)

    if not torch.allclose(shifts[0], torch.zeros_like(shifts[0]), atol=0.0, rtol=0.0):
        raise ValueError("Candidate zero must be the identity torus shift.")

    variance_per_atom = std_per_atom.square().unsqueeze(0)
    proposal_variance_per_crystal = (
        shift_scale * sigma_per_crystal[None, :, None]
    ).square()
    chunk_size = min(
        num_orbit_samples,
        num_orbit_samples if candidate_chunk_size is None else candidate_chunk_size,
    )
    is_actually_chunked = chunk_size < num_orbit_samples

    candidate_log_likelihood_chunks: list[torch.Tensor] = []
    proposal_log_density_chunks: list[torch.Tensor] = []
    weight_logit_chunks: list[torch.Tensor] = []
    candidate_score_chunks: list[torch.Tensor] | None = (
        None if is_actually_chunked else []
    )

    # These three tensors are the online representation of
    #   sum_k exp(a_k)                    and
    #   sum_k exp(a_k) * score_k.
    # Keeping a running per-crystal maximum prevents under/overflow while
    # preserving one global K-way normalization across all chunks.
    running_max = torch.full(
        (batch_size,), -torch.inf, device=x.device, dtype=x.dtype
    )
    running_denominator = torch.zeros(
        (batch_size,), device=x.device, dtype=x.dtype
    )
    running_weighted_score = torch.zeros_like(x)

    for start in range(0, num_orbit_samples, chunk_size):
        stop = min(start + chunk_size, num_orbit_samples)
        shift_chunk = shifts[start:stop]

        # [chunk, N, D].  Centering is mathematically equivalent on the torus
        # and makes finite image truncation translation-stable away from
        # floating-point boundary ties.
        difference = _centered_torus_difference(
            noisy_x.unsqueeze(0) - x.unsqueeze(0) - shift_chunk[:, batch_idx, :]
        )
        candidate_log_likelihood_per_atom, candidate_score_chunk = (
            factorized_wrapped_log_density_and_score(
                difference,
                variance_per_atom,
                max_offset_integer=max_offset_integer,
            )
        )
        candidate_log_likelihood_chunk = torch.zeros(
            (stop - start, batch_size), device=x.device, dtype=x.dtype
        ).index_add(1, batch_idx, candidate_log_likelihood_per_atom)

        proposal_difference = _centered_torus_difference(shift_chunk)
        proposal_log_density_chunk, _ = factorized_wrapped_log_density_and_score(
            proposal_difference,
            proposal_variance_per_crystal,
            max_offset_integer=max_offset_integer,
        )

        # The source OrbDiff implementation deterministically inserts identity
        # but still divides its weight by the continuous WN density at zero.
        # We keep that source-faithful heuristic explicit here.
        weight_logits_chunk = (
            candidate_log_likelihood_chunk - proposal_log_density_chunk
        )

        chunk_max = weight_logits_chunk.max(dim=0).values
        new_max = torch.maximum(running_max, chunk_max)
        old_scale = torch.exp(running_max - new_max)
        chunk_unnormalized_weights = torch.exp(
            weight_logits_chunk - new_max.unsqueeze(0)
        )
        running_weighted_score = (
            running_weighted_score * old_scale[batch_idx, None]
            + (
                chunk_unnormalized_weights[:, batch_idx, None]
                * candidate_score_chunk
            ).sum(dim=0)
        )
        running_denominator = (
            running_denominator * old_scale
            + chunk_unnormalized_weights.sum(dim=0)
        )
        running_max = new_max

        candidate_log_likelihood_chunks.append(candidate_log_likelihood_chunk)
        proposal_log_density_chunks.append(proposal_log_density_chunk)
        weight_logit_chunks.append(weight_logits_chunk)
        if candidate_score_chunks is not None:
            candidate_score_chunks.append(candidate_score_chunk)

    candidate_log_likelihood = torch.cat(
        candidate_log_likelihood_chunks, dim=0
    )
    proposal_log_density = torch.cat(proposal_log_density_chunks, dim=0)
    weight_logits = torch.cat(weight_logit_chunks, dim=0)
    weights = torch.softmax(weight_logits, dim=0)
    target_score = (
        running_weighted_score / running_denominator[batch_idx, None]
    )
    target = target_score * std_per_atom
    candidate_score = (
        None
        if candidate_score_chunks is None
        else torch.cat(candidate_score_chunks, dim=0)
    )

    return OrbDiffTargetResult(
        target=target,
        weights=weights,
        shifts=shifts,
        candidate_log_likelihood=candidate_log_likelihood,
        proposal_log_density=proposal_log_density,
        weight_logits=weight_logits,
        candidate_score=candidate_score,
    )


def _batch_rng_key(batch: BatchedData, field_name: str) -> Hashable | None:
    """Read an optional explicit resume-safe key from a MatterGen batch."""

    value: Any = None
    try:
        value = batch[field_name]  # type: ignore[index]
    except (KeyError, TypeError, AttributeError):
        value = getattr(batch, field_name, None)
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        flat = value.detach().cpu().reshape(-1)
        if flat.numel() == 1:
            return int(flat.item())
        return tuple(flat.tolist())
    if isinstance(value, (list, tuple)):
        return tuple(value)
    if isinstance(value, Hashable):
        return value
    raise TypeError(f"{field_name} must be hashable or tensor-like.")


def orbdiff_wrapped_normal_loss(
    *,
    corruption: SDE,
    score_model_output: torch.Tensor,
    t: torch.Tensor,
    batch_idx: Optional[torch.LongTensor],
    batch_size: int,
    x: torch.Tensor,
    noisy_x: torch.Tensor,
    reduce: Literal["sum", "mean"],
    batch: BatchedData,
    num_orbit_samples: int,
    shift_scale: float,
    max_offset_integer: int,
    rng: DeterministicOrbitRNG,
    candidate_chunk_size: int | None = None,
    rng_key_field: str = "orbdiff_rng_key",
    require_explicit_rng_key: bool = True,
    runtime_tracker: OrbDiffRuntimeTracker | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Drop-in FieldLoss replacing only MatterGen's wrapped position target."""

    if num_orbit_samples == 1:
        # This direct delegation is intentional: exact upstream fallback,
        # including its 3-D 343-image numerical path and aggregation behavior.
        return wrapped_normal_loss(
            corruption=corruption,
            score_model_output=score_model_output,
            t=t,
            batch_idx=batch_idx,
            batch_size=batch_size,
            x=x,
            noisy_x=noisy_x,
            reduce=reduce,
            batch=batch,
            **kwargs,
        )

    if len(t) != batch_size:
        raise ValueError("t must contain one timestep per crystal.")
    if score_model_output.ndim != 2:
        raise NotImplementedError("Position prediction must have shape [num_atoms, dimensions].")
    if not hasattr(corruption, "wrapping_boundary"):
        raise TypeError("OrbDiff-WN requires MatterGen's wrapped position SDE.")
    if float(corruption.wrapping_boundary) != 1.0:  # type: ignore[attr-defined]
        raise NotImplementedError("Prototype currently supports the unit torus only.")

    raw_rng_key = _batch_rng_key(batch, rng_key_field)
    if require_explicit_rng_key and raw_rng_key is None:
        raise RuntimeError("OrbDiff K>1 requires an explicit step RNG key.")
    rng_key = None if raw_rng_key is None else _key_tuple(raw_rng_key)
    _, std = corruption.marginal_prob(
        x=torch.zeros((x.shape[0], 1), device=t.device, dtype=x.dtype),
        t=t,
        batch_idx=batch_idx,
        batch=batch,
    )
    # Target construction and the final subtraction are kept in FP32 even
    # when Lightning runs the denoiser under BF16 mixed precision.  This is a
    # target-only numerical boundary and does not add a model forward.
    with torch.autocast(device_type=x.device.type, enabled=False):
        result = compute_orbdiff_wrapped_target(
            x=x.float(),
            noisy_x=noisy_x.float(),
            std=std.float(),
            batch_idx=None if batch_idx is None else batch_idx.long(),
            batch_size=batch_size,
            num_orbit_samples=num_orbit_samples,
            shift_scale=shift_scale,
            max_offset_integer=max_offset_integer,
            candidate_chunk_size=candidate_chunk_size,
            rng=rng,
            rng_key=rng_key,
        )
        losses = (result.target - score_model_output.float()).square()
    if runtime_tracker is not None:
        runtime_tracker.record_target(result)
    return aggregate_per_sample(
        losses,
        batch_idx,
        reduce=reduce,
        batch_size=batch_size,
    )


class OrbDiffWNMaterialsLoss(MaterialsLoss):
    """MaterialsLoss-compatible adapter replacing only the position FieldLoss.

    Constructor arguments inherited from :class:`MaterialsLoss` retain their
    upstream meaning.  ``num_orbit_samples`` (K) includes the identity
    candidate.  The default proposal bandwidth is exactly ``C=2``.
    """

    def __init__(
        self,
        reduce: Literal["sum", "mean"] = "mean",
        d3pm_hybrid_lambda: float = 0.0,
        include_pos: bool = True,
        include_cell: bool = True,
        include_atomic_numbers: bool = True,
        weights: Optional[dict[str, float]] = None,
        *,
        num_orbit_samples: int = 2,
        shift_scale: float = 2.0,
        max_offset_integer: int = 3,
        candidate_chunk_size: int | None = None,
        orbit_seed: int = 0,
        orbit_rank: int | None = None,
        rng_key_field: str = "orbdiff_rng_key",
        require_explicit_rng_key: bool = True,
    ) -> None:
        if num_orbit_samples < 1:
            raise ValueError("num_orbit_samples must be at least one.")
        if shift_scale <= 0:
            raise ValueError("shift_scale must be strictly positive.")
        if max_offset_integer < 0:
            raise ValueError("max_offset_integer must be non-negative.")
        if candidate_chunk_size is not None and candidate_chunk_size < 1:
            raise ValueError("candidate_chunk_size must be positive when supplied.")

        super().__init__(
            reduce=reduce,
            d3pm_hybrid_lambda=d3pm_hybrid_lambda,
            include_pos=include_pos,
            include_cell=include_cell,
            include_atomic_numbers=include_atomic_numbers,
            weights=weights,
        )
        self.num_orbit_samples = int(num_orbit_samples)
        self.shift_scale = float(shift_scale)
        self.max_offset_integer = int(max_offset_integer)
        self.candidate_chunk_size = (
            None if candidate_chunk_size is None else int(candidate_chunk_size)
        )
        self.rng_key_field = str(rng_key_field)
        self.require_explicit_rng_key = bool(require_explicit_rng_key)
        self.orbit_rng = DeterministicOrbitRNG(base_seed=orbit_seed, rank=orbit_rank)
        self.runtime_tracker = OrbDiffRuntimeTracker()

        if include_pos:
            # Cell and atomic-number entries created by MaterialsLoss are not
            # touched.  Only this one FieldLoss is replaced.
            self.loss_fns["pos"] = partial(
                orbdiff_wrapped_normal_loss,
                reduce=reduce,
                model_target=self.model_targets["pos"],
                num_orbit_samples=self.num_orbit_samples,
                shift_scale=self.shift_scale,
                max_offset_integer=self.max_offset_integer,
                candidate_chunk_size=self.candidate_chunk_size,
                rng=self.orbit_rng,
                rng_key_field=self.rng_key_field,
                require_explicit_rng_key=self.require_explicit_rng_key,
                runtime_tracker=self.runtime_tracker,
            )

    def orbit_rng_state_dict(self) -> dict[str, int | None]:
        """State to add to a trainer checkpoint when implicit keys are used."""

        return self.orbit_rng.state_dict()

    def load_orbit_rng_state_dict(self, state: Mapping[str, Any]) -> None:
        self.orbit_rng.load_state_dict(state)


def _find_orbdiff_loss(module: Any) -> OrbDiffWNMaterialsLoss:
    loss = getattr(
        getattr(module, "diffusion_module", None), "loss_fn", None
    )
    if not isinstance(loss, OrbDiffWNMaterialsLoss):
        raise RuntimeError(
            "OrbDiff keyed Lightning module did not receive OrbDiffWNMaterialsLoss"
        )
    return loss


class OrbDiffKeyedLightningModule(DiffusionLightningModule):
    """Inject a rank-separated, resume-stable key before each loss call.

    The key is data, not model state.  It is derived only from Lightning's
    stage/epoch/batch/global-step/rank counters and therefore adds neither
    trainable parameters nor global RNG consumption.
    """

    def _with_orbdiff_key(
        self,
        batch: BatchedData,
        *,
        stage: str,
        batch_idx: int,
    ) -> BatchedData:
        if stage not in ORBDIFF_STAGES:
            raise ValueError(f"unknown OrbDiff stage: {stage}")
        key = torch.tensor(
            [
                ORBDIFF_KEY_SCHEMA_VERSION,
                ORBDIFF_STAGES[stage],
                int(self.current_epoch),
                int(batch_idx),
                int(self.global_step),
                int(self.global_rank),
            ],
            dtype=torch.int64,
            # MatterGen's real ChemGraphBatch is a PyG object whose
            # GlobalStorage deliberately has no aggregate ``device``
            # attribute.  Position is a required diffusion field in this
            # task, so it is the unambiguous device anchor for both PyG and
            # SimpleBatchedData.
            device=batch["pos"].device,
        )
        loss = _find_orbdiff_loss(self)
        loss.runtime_tracker.register_key(key)
        return batch.replace(**{loss.rng_key_field: key})

    def training_step(
        self, train_batch: BatchedData, batch_idx: int
    ) -> Any:
        return super().training_step(
            self._with_orbdiff_key(
                train_batch, stage="train", batch_idx=batch_idx
            ),
            batch_idx,
        )

    def validation_step(
        self, val_batch: BatchedData, batch_idx: int
    ) -> Any:
        return super().validation_step(
            self._with_orbdiff_key(
                val_batch, stage="validation", batch_idx=batch_idx
            ),
            batch_idx,
        )

    def test_step(self, test_batch: BatchedData, batch_idx: int) -> Any:
        return super().test_step(
            self._with_orbdiff_key(
                test_batch, stage="test", batch_idx=batch_idx
            ),
            batch_idx,
        )


def _collective_device(trainer: Any, model: torch.nn.Module) -> torch.device:
    distributed = (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
    )
    if distributed:
        backend = str(torch.distributed.get_backend()).lower()
        if backend == "nccl":
            root_device = getattr(
                getattr(trainer, "strategy", None), "root_device", None
            )
            return torch.device(
                root_device
                if root_device is not None
                else ("cuda", torch.cuda.current_device())
            )
        if backend == "gloo":
            return torch.device("cpu")
        raise RuntimeError(f"unsupported OrbDiff receipt backend: {backend}")
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _all_gather_fixed(
    tensor: torch.Tensor, *, world_size: int
) -> list[torch.Tensor]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        if torch.distributed.get_world_size() != world_size:
            raise RuntimeError("OrbDiff receipt world size changed")
        result = [torch.empty_like(tensor) for _ in range(world_size)]
        torch.distributed.all_gather(result, tensor)
        return result
    if world_size != 1:
        raise RuntimeError("multi-rank OrbDiff run lost its process group")
    return [tensor]


def collect_orbdiff_training_evidence(
    trainer: Any,
    model: torch.nn.Module,
    *,
    expected_train_seed: int,
    declaration: Mapping[str, Any],
) -> dict[str, Any]:
    """Collect a fixed-size, all-rank receipt for the private orbit RNG."""

    loss = _find_orbdiff_loss(model)
    local = loss.runtime_tracker.local_evidence()
    rank = int(getattr(trainer, "global_rank", 0))
    world_size = int(getattr(trainer, "world_size", 1))
    orbit_seed = int(expected_train_seed) + ORBDIFF_SEED_OFFSET
    if (
        loss.orbit_rng.base_seed != orbit_seed
        or loss.num_orbit_samples != int(declaration["num_orbit_samples"])
    ):
        raise RuntimeError("OrbDiff runtime disagrees with its declaration")
    first = local["first_key"] or [0] * 6
    last = local["last_key"] or [0] * 6
    device = _collective_device(trainer, model)
    metadata = torch.tensor(
        [
            rank,
            orbit_seed,
            int(local["key_count"]),
            int(local["unique_key_count"]),
            int(local["key_collision_count"]),
            int(local["target_calls"]),
            int(local["ess_count"]),
            int(loss.orbit_rng.draw_count),
            int(loss.orbit_rng.explicit_draw_count),
            int(loss.orbit_rng.implicit_draw_count),
            int(local["first_key"] is not None),
            *first,
            *last,
        ],
        dtype=torch.int64,
        device=device,
    )
    digest = torch.tensor(
        list(bytes.fromhex(local["key_sequence_sha256"])),
        dtype=torch.uint8,
        device=device,
    )
    diagnostics = torch.tensor(
        [
            float("nan")
            if local["ess_mean"] is None
            else float(local["ess_mean"]),
            float("nan")
            if local["ess_min"] is None
            else float(local["ess_min"]),
            float("nan")
            if local["ess_max"] is None
            else float(local["ess_max"]),
            float("nan")
            if local["max_weight_mean"] is None
            else float(local["max_weight_mean"]),
            float("nan")
            if local["target_norm_mean"] is None
            else float(local["target_norm_mean"]),
        ],
        dtype=torch.float64,
        device=device,
    )
    gathered_meta = _all_gather_fixed(metadata, world_size=world_size)
    gathered_digest = _all_gather_fixed(digest, world_size=world_size)
    gathered_diag = _all_gather_fixed(diagnostics, world_size=world_size)
    ranks: list[dict[str, Any]] = []
    for meta_tensor, digest_tensor, diag_tensor in zip(
        gathered_meta, gathered_digest, gathered_diag
    ):
        values = [int(v) for v in meta_tensor.detach().cpu().tolist()]
        diag = [float(v) for v in diag_tensor.detach().cpu().tolist()]
        ranks.append(
            {
                "rank": values[0],
                "orbit_seed": values[1],
                "key_count": values[2],
                "unique_key_count": values[3],
                "key_collision_count": values[4],
                "target_calls": values[5],
                "ess_count": values[6],
                "rng_draw_count": values[7],
                "explicit_rng_draw_count": values[8],
                "implicit_rng_draw_count": values[9],
                "first_key": values[11:17] if values[10] else None,
                "last_key": values[17:23] if values[10] else None,
                "key_sequence_sha256": bytes(
                    digest_tensor.detach().cpu().tolist()
                ).hex(),
                "ess_mean": None if math.isnan(diag[0]) else diag[0],
                "ess_min": None if math.isnan(diag[1]) else diag[1],
                "ess_max": None if math.isnan(diag[2]) else diag[2],
                "max_weight_mean": (
                    None if math.isnan(diag[3]) else diag[3]
                ),
                "target_norm_mean": (
                    None if math.isnan(diag[4]) else diag[4]
                ),
            }
        )
    ranks.sort(key=lambda item: item["rank"])
    evidence = {
        "schema": ORBDIFF_TRAINING_RECEIPT_SCHEMA,
        "method_schema": ORBDIFF_SCHEMA,
        "key_schema": ORBDIFF_KEY_SCHEMA,
        "key_fields": [
            "schema_version",
            "stage",
            "epoch",
            "batch_idx",
            "global_step",
            "global_rank",
        ],
        "lightning_target": ORBDIFF_LIGHTNING_TARGET,
        "loss_target": ORBDIFF_LOSS_TARGET,
        "training_only_target_replacement": True,
        "denoiser_forwards_per_batch": 1,
        "additional_trainable_parameters": 0,
        "seed_offset": ORBDIFF_SEED_OFFSET,
        "seed_formula": ORBDIFF_SEED_FORMULA,
        "world_size": world_size,
        "declaration": dict(declaration),
        "ranks": ranks,
    }
    validate_orbdiff_training_evidence(
        evidence,
        expected_train_seed=expected_train_seed,
        expected_world_size=world_size,
        declaration=declaration,
    )
    return evidence


def validate_orbdiff_training_evidence(
    evidence: Any,
    *,
    expected_train_seed: int,
    expected_world_size: int,
    declaration: Mapping[str, Any],
) -> None:
    """Fail closed on exact keys, K=1 RNG neutrality, and K>1 draws."""

    if not isinstance(evidence, dict):
        raise ValueError("OrbDiff training receipt is not a mapping")
    expected_top_fields = {
        "schema",
        "method_schema",
        "key_schema",
        "key_fields",
        "lightning_target",
        "loss_target",
        "training_only_target_replacement",
        "denoiser_forwards_per_batch",
        "additional_trainable_parameters",
        "seed_offset",
        "seed_formula",
        "world_size",
        "declaration",
        "ranks",
    }
    if set(evidence) != expected_top_fields:
        raise ValueError("OrbDiff receipt has ambiguous top-level fields")
    expected_header = {
        "schema": ORBDIFF_TRAINING_RECEIPT_SCHEMA,
        "method_schema": ORBDIFF_SCHEMA,
        "key_schema": ORBDIFF_KEY_SCHEMA,
        "lightning_target": ORBDIFF_LIGHTNING_TARGET,
        "loss_target": ORBDIFF_LOSS_TARGET,
        "training_only_target_replacement": True,
        "denoiser_forwards_per_batch": 1,
        "additional_trainable_parameters": 0,
        "seed_offset": ORBDIFF_SEED_OFFSET,
        "seed_formula": ORBDIFF_SEED_FORMULA,
        "world_size": int(expected_world_size),
        "declaration": dict(declaration),
        "key_fields": [
            "schema_version",
            "stage",
            "epoch",
            "batch_idx",
            "global_step",
            "global_rank",
        ],
    }
    for key, expected in expected_header.items():
        if evidence.get(key) != expected:
            raise ValueError(f"OrbDiff receipt changed {key}")
    ranks = evidence.get("ranks")
    if not isinstance(ranks, list) or len(ranks) != expected_world_size:
        raise ValueError("OrbDiff receipt has wrong rank count")
    if [item.get("rank") for item in ranks] != list(
        range(expected_world_size)
    ):
        raise ValueError("OrbDiff receipt has wrong rank coverage")
    expected_rank_fields = {
        "rank",
        "orbit_seed",
        "key_count",
        "unique_key_count",
        "key_collision_count",
        "target_calls",
        "ess_count",
        "rng_draw_count",
        "explicit_rng_draw_count",
        "implicit_rng_draw_count",
        "first_key",
        "last_key",
        "key_sequence_sha256",
        "ess_mean",
        "ess_min",
        "ess_max",
        "max_weight_mean",
        "target_norm_mean",
    }
    k = int(declaration["num_orbit_samples"])
    expected_seed = int(expected_train_seed) + ORBDIFF_SEED_OFFSET
    for rank, item in enumerate(ranks):
        if not isinstance(item, dict) or set(item) != expected_rank_fields:
            raise ValueError("OrbDiff rank receipt has ambiguous fields")
        digest = item.get("key_sequence_sha256")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("OrbDiff rank key digest is invalid")
        key_count = int(item.get("key_count", -1))
        if (
            item.get("orbit_seed") != expected_seed
            or item.get("unique_key_count") != key_count
            or item.get("key_collision_count") != 0
            or item.get("implicit_rng_draw_count") != 0
            or key_count <= 0
        ):
            raise ValueError("OrbDiff rank RNG accounting failed")
        for endpoint in ("first_key", "last_key"):
            key = _key_tuple(item.get(endpoint))
            if key[5] != rank:
                raise ValueError("OrbDiff key rank field changed")
        if k == 1:
            if (
                item.get("target_calls") != 0
                or item.get("ess_count") != 0
                or item.get("rng_draw_count") != 0
                or item.get("explicit_rng_draw_count") != 0
                or any(
                    item.get(field) is not None
                    for field in (
                        "ess_mean",
                        "ess_min",
                        "ess_max",
                        "max_weight_mean",
                        "target_norm_mean",
                    )
                )
            ):
                raise ValueError("OrbDiff K=1 advanced target RNG")
        else:
            if (
                item.get("target_calls") != key_count
                or item.get("rng_draw_count") != key_count
                or item.get("explicit_rng_draw_count") != key_count
                or int(item.get("ess_count", 0)) <= 0
            ):
                raise ValueError("OrbDiff K>1 draw accounting failed")
            diagnostics = [
                item.get(field)
                for field in (
                    "ess_mean",
                    "ess_min",
                    "ess_max",
                    "max_weight_mean",
                    "target_norm_mean",
                )
            ]
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                for value in diagnostics
            ):
                raise ValueError("OrbDiff rank diagnostics are non-finite")
            ess_mean, ess_min, ess_max, max_weight, target_norm = [
                float(value) for value in diagnostics
            ]
            if (
                not 1.0 <= ess_min <= ess_mean <= ess_max <= k + 1e-5
                or not 1.0 / k - 1e-6 <= max_weight <= 1.0 + 1e-6
                or target_norm < 0.0
            ):
                raise ValueError("OrbDiff rank diagnostics are out of range")

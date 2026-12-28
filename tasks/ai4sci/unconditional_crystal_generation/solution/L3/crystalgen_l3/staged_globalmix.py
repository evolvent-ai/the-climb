"""Stage-aware global communication for fixed-N MatterGen.

This module preserves the official MatterGen A/X/L diffusion and GemNet
topology, but allows the same zero-initialized per-crystal set mixer to be
inserted after selected interaction blocks.  A late-only candidate tests
whether global communication is most useful after local geometry has formed;
an early+late candidate tests complementary composition planning and packing
correction.  No property, evaluator, clean target, or sampler signal is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import hashlib
from typing import Any

import torch
from torch import nn

from mattergen.common.gemnet.gemnet import GemNetT

from crystalgen_l3.basis_globalmix import (
    CrystalGlobalMixer,
    GLOBALMIX_BASE_STATE_CONTRACT,
    GLOBALMIX_GLOBAL_RNG_CONTRACT,
    GLOBALMIX_INITIALIZATION_SCHEMA,
    GLOBALMIX_PARAMETER_COUNT,
    GLOBALMIX_RANK_POLICY,
    GlobalMixInteractionBlock,
    _distributed_collective_device,
    _global_torch_rng_equal,
    _global_torch_rng_snapshot,
    _named_tensor_sha256,
)


SCHEMA = "mattergen_stage_selected_global_set_mixers_v1"
INSERTION = "selected_interaction_after_atom_skip_before_atom_edge_concat"
RECEIPT_SCHEMA = (
    "hundred_climbs.crystalgen_sun.staged_globalmix_initialization.v1"
)
SEED_FORMULA = "train_seed + 264192 * (block_index + 1)"
ALLOWED_BLOCK_SETS = ((3,), (0, 3))
MAX_TORCH_SEED = 2**63 - 1


def initialization_seed(train_seed: int, block_index: int) -> int:
    train_seed = int(train_seed)
    block_index = int(block_index)
    if block_index not in {0, 3}:
        raise ValueError("staged GlobalMix supports only blocks 0 and 3")
    value = train_seed + GLOBALMIX_PARAMETER_COUNT * (block_index + 1)
    if not 0 <= value < MAX_TORCH_SEED:
        raise ValueError("staged GlobalMix initialization seed is invalid")
    return value


def _state_sha256(items: Iterable[tuple[str, torch.Tensor]]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(items, key=lambda item: item[0]):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(b"\0")
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


class MatterGenStagedGlobalMixGemNetT(GemNetT):
    """GemNet-T with zero-init global mixers at frozen stage indices."""

    def __init__(
        self,
        *args,
        staged_global_mix_schema: str = SCHEMA,
        staged_global_mix_insertion: str = INSERTION,
        staged_global_mix_block_indices: Sequence[int],
        staged_global_mix_initialization_seeds: Sequence[int],
        staged_global_mix_bottleneck: int = 128,
        staged_global_mix_heads: int = 4,
        staged_global_mix_ffn: int = 256,
        staged_global_mix_zero_init: bool = True,
        staged_global_mix_initialization_schema: str = (
            GLOBALMIX_INITIALIZATION_SCHEMA
        ),
        staged_global_mix_global_rng_contract: str = (
            GLOBALMIX_GLOBAL_RNG_CONTRACT
        ),
        staged_global_mix_base_state_contract: str = (
            GLOBALMIX_BASE_STATE_CONTRACT
        ),
        **kwargs,
    ) -> None:
        indices = tuple(int(value) for value in staged_global_mix_block_indices)
        seeds = tuple(
            int(value) for value in staged_global_mix_initialization_seeds
        )
        if (
            str(staged_global_mix_schema) != SCHEMA
            or str(staged_global_mix_insertion) != INSERTION
            or indices not in ALLOWED_BLOCK_SETS
            or len(seeds) != len(indices)
            or staged_global_mix_zero_init is not True
            or str(staged_global_mix_initialization_schema)
            != GLOBALMIX_INITIALIZATION_SCHEMA
            or str(staged_global_mix_global_rng_contract)
            != GLOBALMIX_GLOBAL_RNG_CONTRACT
            or str(staged_global_mix_base_state_contract)
            != GLOBALMIX_BASE_STATE_CONTRACT
        ):
            raise ValueError("staged GlobalMix declaration changed")
        super().__init__(*args, **kwargs)
        if len(self.int_blocks) != 4:
            raise ValueError("staged GlobalMix requires four interaction blocks")
        base_before = _named_tensor_sha256(self.state_dict().items())
        rng_before = _global_torch_rng_snapshot()
        atom_width = int(self.atom_latent_emb.out_features)
        initial_hashes: dict[int, str] = {}
        for block_index, seed in zip(indices, seeds):
            mixer = CrystalGlobalMixer(
                atom_width=atom_width,
                bottleneck_width=int(staged_global_mix_bottleneck),
                num_heads=int(staged_global_mix_heads),
                ffn_width=int(staged_global_mix_ffn),
                initialization_seed=seed,
                initialization_schema=(
                    staged_global_mix_initialization_schema
                ),
            )
            if (
                atom_width == 512
                and int(staged_global_mix_bottleneck) == 128
                and int(staged_global_mix_heads) == 4
                and int(staged_global_mix_ffn) == 256
                and sum(p.numel() for p in mixer.parameters())
                != GLOBALMIX_PARAMETER_COUNT
            ):
                raise RuntimeError("staged GlobalMix inventory changed")
            self.int_blocks[block_index] = GlobalMixInteractionBlock(
                self.int_blocks[block_index], mixer
            )
            initial_hashes[block_index] = mixer.initial_state_sha256

        base_items: list[tuple[str, torch.Tensor]] = []
        for name, value in self.state_dict().items():
            rewritten = name
            skip = False
            for block_index in indices:
                mixer_prefix = f"int_blocks.{block_index}.mixer."
                base_prefix = f"int_blocks.{block_index}.base."
                if name.startswith(mixer_prefix):
                    skip = True
                    break
                if name.startswith(base_prefix):
                    rewritten = (
                        f"int_blocks.{block_index}."
                        + name.removeprefix(base_prefix)
                    )
                    break
            if not skip:
                base_items.append((rewritten, value))
        base_after = _named_tensor_sha256(base_items)
        if base_after != base_before:
            raise RuntimeError(
                "staged GlobalMix installation changed base GemNet state"
            )
        if not _global_torch_rng_equal(
            rng_before, _global_torch_rng_snapshot()
        ):
            raise RuntimeError(
                "staged GlobalMix installation advanced global RNG"
            )
        self.staged_global_mix_block_indices = indices
        self.staged_global_mix_initialization_seeds = seeds
        self.staged_global_mix_initial_state_sha256 = initial_hashes
        self.staged_global_mix_base_state_before_sha256 = base_before
        self.staged_global_mix_base_state_after_sha256 = base_after
        self.staged_global_mix_global_rng_preserved = True

    def forward(self, *args, batch: torch.Tensor, **kwargs):
        blocks: list[GlobalMixInteractionBlock] = []
        for index in self.staged_global_mix_block_indices:
            block = self.int_blocks[index]
            if not isinstance(block, GlobalMixInteractionBlock):
                raise RuntimeError("staged GlobalMix block was replaced")
            block.set_active_batch(batch)
            blocks.append(block)
        try:
            return GemNetT.forward(self, *args, batch=batch, **kwargs)
        finally:
            for block in blocks:
                block.clear_active_batch()


def _find(model: nn.Module) -> MatterGenStagedGlobalMixGemNetT:
    current: Any = model
    for attribute in ("diffusion_module", "model", "gemnet"):
        if not hasattr(current, attribute):
            raise RuntimeError("trained model has no staged GlobalMix path")
        current = getattr(current, attribute)
    if not isinstance(current, MatterGenStagedGlobalMixGemNetT):
        raise RuntimeError("trained model is not staged GlobalMix")
    return current


def _architecture(
    gemnet: MatterGenStagedGlobalMixGemNetT,
) -> list[dict[str, int]]:
    result: list[dict[str, int]] = []
    for index in gemnet.staged_global_mix_block_indices:
        mixer = gemnet.int_blocks[index].mixer
        result.append(
            {
                "block_index": int(index),
                "atom_width": int(mixer.input_projection.in_features),
                "bottleneck_width": int(
                    mixer.input_projection.out_features
                ),
                "num_heads": int(mixer.attention.num_heads),
                "ffn_width": int(mixer.ffn[0].out_features),
                "parameter_count": int(
                    sum(p.numel() for p in mixer.parameters())
                ),
            }
        )
    return result


def collect_staged_globalmix_initialization_evidence(
    trainer: Any,
    model: nn.Module,
    *,
    expected_train_seed: int,
) -> dict[str, Any]:
    gemnet = _find(model)
    indices = tuple(gemnet.staged_global_mix_block_indices)
    expected_seeds = tuple(
        initialization_seed(expected_train_seed, index)
        for index in indices
    )
    if (
        tuple(gemnet.staged_global_mix_initialization_seeds)
        != expected_seeds
        or gemnet.staged_global_mix_base_state_before_sha256
        != gemnet.staged_global_mix_base_state_after_sha256
        or gemnet.staged_global_mix_global_rng_preserved is not True
    ):
        raise RuntimeError("staged GlobalMix initialization contract failed")
    rank = int(getattr(trainer, "global_rank", 0))
    world_size = int(getattr(trainer, "world_size", 1))
    device = _distributed_collective_device(trainer, model)
    metadata = torch.tensor(
        [rank, len(indices), *indices, *expected_seeds],
        dtype=torch.int64,
        device=device,
    )
    hashes = [
        gemnet.staged_global_mix_initial_state_sha256[index]
        for index in indices
    ] + [
        gemnet.staged_global_mix_base_state_before_sha256,
        gemnet.staged_global_mix_base_state_after_sha256,
    ]
    digest = torch.tensor(
        list(bytes.fromhex("".join(hashes))),
        dtype=torch.uint8,
        device=device,
    )
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        gathered_metadata = [
            torch.empty_like(metadata) for _ in range(world_size)
        ]
        gathered_digest = [
            torch.empty_like(digest) for _ in range(world_size)
        ]
        torch.distributed.all_gather(gathered_metadata, metadata)
        torch.distributed.all_gather(gathered_digest, digest)
    elif world_size == 1:
        gathered_metadata = [metadata]
        gathered_digest = [digest]
    else:
        raise RuntimeError("staged GlobalMix lost its process group")
    ranks: list[dict[str, Any]] = []
    for meta, packed in zip(gathered_metadata, gathered_digest):
        values = [int(v) for v in meta.detach().cpu().tolist()]
        observed_rank, count = values[:2]
        observed_indices = values[2 : 2 + count]
        observed_seeds = values[2 + count :]
        raw = bytes(packed.detach().cpu().tolist())
        initial = {
            str(index): raw[offset * 32 : (offset + 1) * 32].hex()
            for offset, index in enumerate(observed_indices)
        }
        base_offset = count * 32
        ranks.append(
            {
                "rank": observed_rank,
                "block_indices": observed_indices,
                "initialization_seeds": observed_seeds,
                "initial_state_sha256": initial,
                "base_state_before_sha256": raw[
                    base_offset : base_offset + 32
                ].hex(),
                "base_state_after_sha256": raw[
                    base_offset + 32 : base_offset + 64
                ].hex(),
                "global_rng_preserved": True,
            }
        )
    ranks.sort(key=lambda item: item["rank"])
    if [item["rank"] for item in ranks] != list(range(world_size)):
        raise RuntimeError("staged GlobalMix rank coverage changed")
    return {
        "schema": RECEIPT_SCHEMA,
        "model_schema": SCHEMA,
        "insertion": INSERTION,
        "seed_formula": SEED_FORMULA,
        "rank_policy": GLOBALMIX_RANK_POLICY,
        "global_rng_contract": GLOBALMIX_GLOBAL_RNG_CONTRACT,
        "base_state_contract": GLOBALMIX_BASE_STATE_CONTRACT,
        "block_indices": list(indices),
        "architecture": _architecture(gemnet),
        "world_size": world_size,
        "ranks": ranks,
    }


def validate_staged_globalmix_initialization_evidence(
    evidence: Any,
    *,
    expected_train_seed: int,
    expected_world_size: int,
    expected_block_indices: Sequence[int],
) -> None:
    indices = tuple(int(value) for value in expected_block_indices)
    if indices not in ALLOWED_BLOCK_SETS or not isinstance(evidence, dict):
        raise ValueError("invalid staged GlobalMix receipt")
    expected_seeds = [
        initialization_seed(expected_train_seed, index)
        for index in indices
    ]
    expected_architecture = [
        {
            "block_index": index,
            "atom_width": 512,
            "bottleneck_width": 128,
            "num_heads": 4,
            "ffn_width": 256,
            "parameter_count": GLOBALMIX_PARAMETER_COUNT,
        }
        for index in indices
    ]
    expected_header = {
        "schema": RECEIPT_SCHEMA,
        "model_schema": SCHEMA,
        "insertion": INSERTION,
        "seed_formula": SEED_FORMULA,
        "rank_policy": GLOBALMIX_RANK_POLICY,
        "global_rng_contract": GLOBALMIX_GLOBAL_RNG_CONTRACT,
        "base_state_contract": GLOBALMIX_BASE_STATE_CONTRACT,
        "block_indices": list(indices),
        "architecture": expected_architecture,
        "world_size": int(expected_world_size),
    }
    for key, expected in expected_header.items():
        if evidence.get(key) != expected:
            raise ValueError(f"staged GlobalMix receipt changed {key}")
    expected_hashes = {
        str(index): CrystalGlobalMixer(
            atom_width=512,
            bottleneck_width=128,
            num_heads=4,
            ffn_width=256,
            initialization_seed=seed,
        ).initial_state_sha256
        for index, seed in zip(indices, expected_seeds)
    }
    ranks = evidence.get("ranks")
    if not isinstance(ranks, list) or len(ranks) != expected_world_size:
        raise ValueError("staged GlobalMix receipt has wrong rank count")
    for rank, item in enumerate(ranks):
        if (
            item.get("rank") != rank
            or item.get("block_indices") != list(indices)
            or item.get("initialization_seeds") != expected_seeds
            or item.get("initial_state_sha256") != expected_hashes
            or item.get("base_state_before_sha256")
            != item.get("base_state_after_sha256")
            or item.get("global_rng_preserved") is not True
        ):
            raise ValueError("staged GlobalMix rank evidence changed")

#!/usr/bin/env python3
"""CPU-auditable Phase/Chemistry MoE replacement for GlobalMix's FFN.

This module changes neither MatterGen diffusion targets nor its sampler.  The
only GemNet semantic change is a first-block global mixer whose dense FFN is
replaced by four crystal-routed low-rank experts.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Iterable

import torch
from torch import nn
from torch_geometric.utils import to_dense_batch

from mattergen.common.gemnet.gemnet import GemNetT
from mattergen.common.gemnet.layers.interaction_block import (
    InteractionBlockTripletsOnly,
)
from mattergen.diffusion.diffusion_module import DiffusionModule
from mattergen.diffusion.lightning_module import DiffusionLightningModule


SCHEMA = "mattergen_first_block_globalmix_phase_chem_moe_v1"
INSERTION = "first_interaction_after_atom_skip_before_atom_edge_concat"
ROUTER_INPUTS = (
    "shared_timestep_encoding,current_invariant_state,"
    "current_noisy_period_group_summary"
)
EXPERT_COUNT = 4
TOP_K = 2
ATOM_WIDTH = 512
BOTTLENECK_WIDTH = 128
ATTENTION_HEADS = 4
EXPERT_WIDTH = 32
TIME_WIDTH = 512
TIME_PROJECTION_WIDTH = 16
COMPOSITION_WIDTH = 5
ROUTER_WIDTH = BOTTLENECK_WIDTH + TIME_PROJECTION_WIDTH + COMPOSITION_WIDTH
LOAD_BALANCE_WEIGHT = 1.0e-3
DENSE_GLOBALMIX_PARAMETER_COUNT = 264_192
DENSE_FFN_PARAMETER_COUNT = 65_920
MOE_FFN_PARAMETER_COUNT = 42_514
PHASE_CHEM_MOE_PARAMETER_COUNT = 240_786
PARAMETER_REDUCTION = DENSE_GLOBALMIX_PARAMETER_COUNT - PHASE_CHEM_MOE_PARAMETER_COUNT
INITIALIZATION_SEED_OFFSET = PHASE_CHEM_MOE_PARAMETER_COUNT
INITIALIZATION_SEED_FORMULA = "train_seed + 240_786"
INITIALIZATION_SCHEMA = "crystalgen_phase_chem_moe_private_initialization_v1"
RANK_POLICY = "identical_private_initialization_on_every_rank"
GLOBAL_RNG_CONTRACT = (
    "preserve_torch_cpu_and_all_initialized_cuda_rng_states_bitwise"
)
BASE_STATE_CONTRACT = (
    "all_preexisting_gemnet_state_bitwise_unchanged_by_installation"
)
INITIALIZATION_RECEIPT_SCHEMA = (
    "hundred_climbs.crystalgen_sun.phase_chem_moe_initialization.v1"
)
DIFFUSION_WRAPPER_SCHEMA = (
    "mattergen_official_loss_plus_phase_chem_router_balance_v1"
)
LIGHTNING_LOGGING_SCHEMA = (
    "official_metrics_unchanged_router_diagnostics_epoch_only_v1"
)
MAX_TORCH_SEED = 2**63 - 1
MAX_ATOMIC_NUM = 100
MASK_TOKEN = 101


def _require_device_predicate(
    predicate: torch.Tensor,
    message: str,
) -> None:
    """Fail closed without synchronizing a valid CUDA training step."""

    if predicate.ndim != 0 or predicate.dtype != torch.bool:
        raise TypeError("device predicate must be one boolean scalar tensor")
    if predicate.device.type == "cuda":
        # This enqueues a device-side assertion.  Unlike bool(tensor), it does
        # not force a CUDA-to-host synchronization on every valid batch.
        torch._assert_async(predicate)
    elif not bool(predicate):
        raise ValueError(message)


def derive_initialization_seed(train_seed: int) -> int:
    train_seed = int(train_seed)
    if not 0 <= train_seed < MAX_TORCH_SEED:
        raise ValueError("train seed is outside torch's supported range")
    result = train_seed + INITIALIZATION_SEED_OFFSET
    if not 0 <= result < MAX_TORCH_SEED:
        raise ValueError("derived private initialization seed is out of range")
    return result


def _rng_snapshot() -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    cpu = torch.random.get_rng_state().clone()
    cuda: tuple[torch.Tensor, ...] = ()
    if torch.cuda.is_initialized():
        cuda = tuple(value.clone() for value in torch.cuda.get_rng_state_all())
    return cpu, cuda


def _rng_equal(
    left: tuple[torch.Tensor, tuple[torch.Tensor, ...]],
    right: tuple[torch.Tensor, tuple[torch.Tensor, ...]],
) -> bool:
    return (
        torch.equal(left[0], right[0])
        and len(left[1]) == len(right[1])
        and all(torch.equal(a, b) for a, b in zip(left[1], right[1]))
    )


def _state_sha256(items: Iterable[tuple[str, torch.Tensor]]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(items, key=lambda item: item[0]):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(str(value.dtype).encode())
        digest.update(b"\0")
        digest.update(str(tuple(value.shape)).encode())
        digest.update(b"\0")
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def periodic_table_features() -> torch.Tensor:
    """MatterGen runtime tokens 1..100 plus MASK=101 -> period/group."""

    from pymatgen.core.periodic_table import Element

    table = torch.zeros((MASK_TOKEN, 2), dtype=torch.float32)
    for atomic_number in range(1, MAX_ATOMIC_NUM + 1):
        element = Element.from_Z(atomic_number)
        period = float(element.row or 0)
        group = float(element.group or 3)
        table[atomic_number - 1, 0] = (period / 7.0) * 2.0 - 1.0
        table[atomic_number - 1, 1] = (group / 18.0) * 2.0 - 1.0
    # Row 100 is MatterGen MASK and deliberately has no chemistry signal.
    return table


@dataclass
class RouterAux:
    balance_loss: torch.Tensor
    weighted_loss: torch.Tensor
    soft_fraction: torch.Tensor
    hard_fraction: torch.Tensor
    entropy: torch.Tensor
    top_indices: torch.Tensor
    drop_rate: torch.Tensor
    overflow_rate: torch.Tensor


class PhaseChemMoEFFN(nn.Module):
    """Four low-rank experts with one top-2 decision per crystal."""

    def __init__(
        self,
        *,
        bottleneck_width: int = BOTTLENECK_WIDTH,
        time_width: int = TIME_WIDTH,
        time_projection_width: int = TIME_PROJECTION_WIDTH,
        expert_width: int = EXPERT_WIDTH,
        expert_count: int = EXPERT_COUNT,
        top_k: int = TOP_K,
        load_balance_weight: float = LOAD_BALANCE_WEIGHT,
    ) -> None:
        super().__init__()
        if expert_count != EXPERT_COUNT or top_k != TOP_K:
            raise ValueError("v1 requires exactly four experts and top-2 routing")
        if min(bottleneck_width, time_width, time_projection_width, expert_width) <= 0:
            raise ValueError("MoE widths must be positive")
        if float(load_balance_weight) != LOAD_BALANCE_WEIGHT:
            raise ValueError("load-balance weight changed")
        self.bottleneck_width = int(bottleneck_width)
        self.time_width = int(time_width)
        self.router_width = (
            int(bottleneck_width)
            + int(time_projection_width)
            + COMPOSITION_WIDTH
        )
        self.expert_count = int(expert_count)
        self.top_k = int(top_k)
        self.load_balance_weight = float(load_balance_weight)
        self.time_projection = nn.Linear(time_width, time_projection_width)
        self.router_norm = nn.LayerNorm(self.router_width)
        self.router = nn.Linear(self.router_width, expert_count)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(bottleneck_width, expert_width),
                    nn.SiLU(),
                    nn.Linear(expert_width, bottleneck_width),
                )
                for _ in range(expert_count)
            ]
        )
        self.register_buffer(
            "period_group_table", periodic_table_features(), persistent=True
        )

    @staticmethod
    def _validate_batch(batch: torch.Tensor, crystal_count: int) -> None:
        if batch.ndim != 1 or batch.dtype != torch.long:
            raise ValueError("batch must be a one-dimensional torch.long tensor")
        if batch.numel() == 0:
            if crystal_count != 0:
                raise ValueError("empty atoms cannot describe nonempty crystals")
            return
        if crystal_count <= 0:
            raise ValueError("nonempty atoms require nonempty crystals")
        differences = batch[1:] - batch[:-1]
        valid_batch = (
            (batch[0] == 0)
            & (batch[-1] == crystal_count - 1)
            & torch.all(differences >= 0)
            & torch.all(differences <= 1)
        )
        _require_device_predicate(
            valid_batch,
            "batch ids must be grouped, contiguous, and cover timestep rows",
        )

    def composition_summary(
        self,
        noisy_atom_types: torch.Tensor,
        batch: torch.Tensor,
        crystal_count: int,
    ) -> torch.Tensor:
        if (
            noisy_atom_types.ndim != 1
            or noisy_atom_types.shape != batch.shape
            or noisy_atom_types.dtype != torch.long
        ):
            raise ValueError("noisy atom tokens must be torch.long [N]")
        if noisy_atom_types.numel():
            _require_device_predicate(
                torch.all(
                    (noisy_atom_types >= 1)
                    & (noisy_atom_types <= MASK_TOKEN)
                ),
                "noisy atom token is outside MatterGen 1..101",
            )
        self._validate_batch(batch, crystal_count)
        if crystal_count == 0:
            return self.period_group_table.new_zeros((0, COMPOSITION_WIDTH))
        features = self.period_group_table[noisy_atom_types - 1]
        real = (noisy_atom_types <= MAX_ATOMIC_NUM).to(features.dtype)
        totals = features.new_zeros((crystal_count, 2))
        squares = features.new_zeros((crystal_count, 2))
        real_count = features.new_zeros((crystal_count, 1))
        atom_count = features.new_zeros((crystal_count, 1))
        totals.index_add_(0, batch, features * real[:, None])
        squares.index_add_(0, batch, features.square() * real[:, None])
        real_count.index_add_(0, batch, real[:, None])
        atom_count.index_add_(0, batch, torch.ones_like(real[:, None]))
        denominator = real_count.clamp_min(1.0)
        mean = totals / denominator
        variance = (squares / denominator - mean.square()).clamp_min(0.0)
        std = variance.sqrt()
        mask_fraction = 1.0 - real_count / atom_count.clamp_min(1.0)
        return torch.cat((mean, std, mask_fraction), dim=-1)

    def forward(
        self,
        atom_state: torch.Tensor,
        valid: torch.Tensor,
        pooled_invariant: torch.Tensor,
        shared_timestep_encoding: torch.Tensor,
        noisy_atom_types: torch.Tensor,
        batch: torch.Tensor,
    ) -> tuple[torch.Tensor, RouterAux]:
        if atom_state.ndim != 3 or valid.shape != atom_state.shape[:2]:
            raise ValueError("MoE expects dense [B,L,H] state and [B,L] mask")
        crystal_count = atom_state.shape[0]
        if atom_state.shape[-1] != self.bottleneck_width:
            raise ValueError("MoE bottleneck width changed")
        if pooled_invariant.shape != (crystal_count, self.bottleneck_width):
            raise ValueError("pooled invariant context shape changed")
        if shared_timestep_encoding.shape != (crystal_count, self.time_width):
            raise ValueError(
                "shared timestep encoding must be exact; property concatenation is forbidden"
            )
        composition = self.composition_summary(
            noisy_atom_types, batch, crystal_count
        ).to(device=atom_state.device, dtype=atom_state.dtype)
        router_input = torch.cat(
            (
                pooled_invariant,
                self.time_projection(
                    shared_timestep_encoding.to(dtype=atom_state.dtype)
                ),
                composition,
            ),
            dim=-1,
        )
        probabilities = torch.softmax(
            self.router(self.router_norm(router_input)), dim=-1
        )
        top_probability, top_indices = torch.topk(
            probabilities, k=self.top_k, dim=-1, sorted=True
        )
        top_probability = top_probability / top_probability.sum(
            dim=-1, keepdim=True
        )
        weights = probabilities.new_zeros(probabilities.shape)
        weights.scatter_(1, top_indices, top_probability)
        expert_values = torch.stack(
            [expert(atom_state) for expert in self.experts], dim=2
        )
        mixed = (
            expert_values * weights[:, None, :, None]
        ).sum(dim=2)
        soft_fraction = probabilities.mean(dim=0)
        hard_fraction = (
            torch.nn.functional.one_hot(
                top_indices, num_classes=self.expert_count
            )
            .to(probabilities.dtype)
            .mean(dim=(0, 1))
        )
        target = 1.0 / self.expert_count
        balance = (
            (soft_fraction - target).square().mean()
            + (hard_fraction - target).square().mean()
        )
        entropy = -(
            probabilities
            * probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny).log()
        ).sum(dim=-1).mean()
        zero = balance.detach().new_zeros(())
        return mixed, RouterAux(
            balance_loss=balance,
            weighted_loss=balance * self.load_balance_weight,
            soft_fraction=soft_fraction.detach(),
            hard_fraction=hard_fraction.detach(),
            entropy=entropy.detach(),
            top_indices=top_indices.detach(),
            drop_rate=zero,
            overflow_rate=zero,
        )


class CrystalPhaseChemMoEGlobalMixer(nn.Module):
    """GlobalMix topology with only its FFN replaced by Phase/Chem MoE."""

    def __init__(
        self,
        *,
        atom_width: int = ATOM_WIDTH,
        bottleneck_width: int = BOTTLENECK_WIDTH,
        num_heads: int = ATTENTION_HEADS,
        expert_width: int = EXPERT_WIDTH,
        time_width: int = TIME_WIDTH,
        initialization_seed: int,
        initialization_schema: str = INITIALIZATION_SCHEMA,
    ) -> None:
        super().__init__()
        if bottleneck_width % num_heads:
            raise ValueError("bottleneck must be divisible by attention heads")
        if initialization_schema != INITIALIZATION_SCHEMA:
            raise ValueError("private initialization schema changed")
        if not 0 <= int(initialization_seed) < MAX_TORCH_SEED:
            raise ValueError("private initialization seed is invalid")
        before = _rng_snapshot()
        with torch.random.fork_rng(devices=[], enabled=True):
            torch.random.default_generator.manual_seed(int(initialization_seed))
            self.input_projection = nn.Linear(atom_width, bottleneck_width)
            self.attention_norm = nn.LayerNorm(bottleneck_width)
            self.attention = nn.MultiheadAttention(
                bottleneck_width, num_heads, dropout=0.0, batch_first=True
            )
            self.ffn_norm = nn.LayerNorm(bottleneck_width)
            self.ffn = PhaseChemMoEFFN(
                bottleneck_width=bottleneck_width,
                time_width=time_width,
                expert_width=expert_width,
            )
            self.output_projection = nn.Linear(bottleneck_width, atom_width)
        if any(value.device.type != "cpu" for value in self.parameters()):
            raise RuntimeError("Phase/Chem MoE must be constructed on CPU")
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        after = _rng_snapshot()
        if not _rng_equal(before, after):
            raise RuntimeError("Phase/Chem MoE construction advanced global RNG")
        parameter_count = sum(value.numel() for value in self.parameters())
        if (
            atom_width == ATOM_WIDTH
            and bottleneck_width == BOTTLENECK_WIDTH
            and num_heads == ATTENTION_HEADS
            and expert_width == EXPERT_WIDTH
            and time_width == TIME_WIDTH
            and parameter_count != PHASE_CHEM_MOE_PARAMETER_COUNT
        ):
            raise RuntimeError("Phase/Chem MoE parameter inventory changed")
        self.initialization_seed = int(initialization_seed)
        self.initial_state_sha256 = _state_sha256(self.state_dict().items())
        self.parameter_count = parameter_count
        self._pending_router_aux: RouterAux | None = None

    def forward(
        self,
        atom_state: torch.Tensor,
        batch: torch.Tensor,
        shared_timestep_encoding: torch.Tensor,
        noisy_atom_types: torch.Tensor,
    ) -> torch.Tensor:
        if atom_state.ndim != 2 or atom_state.shape[0] != batch.shape[0]:
            raise ValueError("mixer expects atom state [N,H] aligned with batch")
        if batch.numel() == 0:
            if shared_timestep_encoding.shape[0] != 0:
                raise ValueError("empty atom state has nonempty timestep rows")
            return atom_state
        projected = self.input_projection(atom_state)
        dense, valid = to_dense_batch(projected, batch=batch)
        normalized = self.attention_norm(dense)
        attended, _ = self.attention(
            normalized, normalized, normalized,
            key_padding_mask=~valid, need_weights=False,
        )
        dense = dense + attended
        ffn_input = self.ffn_norm(dense)
        counts = valid.sum(dim=1, keepdim=True).clamp_min(1)
        pooled = (ffn_input * valid[..., None]).sum(dim=1) / counts
        mixed, aux = self.ffn(
            ffn_input, valid, pooled, shared_timestep_encoding,
            noisy_atom_types, batch,
        )
        dense = dense + mixed
        self._pending_router_aux = aux
        delta = self.output_projection(dense[valid])
        return atom_state + delta

    def consume_router_aux(self) -> RouterAux:
        value = self._pending_router_aux
        self._pending_router_aux = None
        if value is None:
            raise RuntimeError("router auxiliary loss was not produced or was consumed twice")
        return value


class PhaseChemMoEInteractionBlock(nn.Module):
    """Preserve upstream first interaction block and insert one mixer."""

    def __init__(
        self,
        base: InteractionBlockTripletsOnly,
        mixer: CrystalPhaseChemMoEGlobalMixer,
    ) -> None:
        super().__init__()
        self.base = base
        self.mixer = mixer
        self._context: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def set_context(
        self,
        batch: torch.Tensor,
        shared_timestep_encoding: torch.Tensor,
        noisy_atom_types: torch.Tensor,
    ) -> None:
        if self._context is not None:
            raise RuntimeError("nested Phase/Chem MoE forward is unsupported")
        self._context = (batch, shared_timestep_encoding, noisy_atom_types)

    def clear_context(self) -> None:
        self._context = None

    def forward(
        self, h, m, rbf3, cbf3, id3_ragged_idx, id_swap,
        id3_ba, id3_ca, rbf_h, idx_s, idx_t,
    ):
        if self._context is None:
            raise RuntimeError("Phase/Chem MoE did not receive noisy context")
        batch, timestep, noisy_atom_types = self._context
        base = self.base
        x_ca_skip = base.dense_ca(m)
        x3 = base.trip_interaction(
            m, rbf3, cbf3, id3_ragged_idx, id_swap, id3_ba, id3_ca
        )
        x = (x_ca_skip + x3) * base.inv_sqrt_2
        for layer in base.layers_before_skip:
            x = layer(x)
        m = (m + x) * base.inv_sqrt_2
        for layer in base.layers_after_skip:
            m = layer(m)
        h2 = base.atom_update(h, m, rbf_h, idx_t)
        h = (h + h2) * base.skip_connection_factor
        h = self.mixer(h, batch, timestep, noisy_atom_types)
        m2 = base.concat_layer(h, m, idx_s, idx_t)
        for layer in base.residual_m:
            m2 = layer(m2)
        return h, (m + m2) * base.inv_sqrt_2


class MatterGenPhaseChemMoEGemNetT(GemNetT):
    """MatterGen GemNet-T with the preregistered first-block MoE mixer."""

    def __init__(
        self,
        *args,
        phase_chem_moe_schema: str = SCHEMA,
        phase_chem_moe_insertion: str = INSERTION,
        phase_chem_moe_initialization_seed: int,
        phase_chem_moe_bottleneck: int = BOTTLENECK_WIDTH,
        phase_chem_moe_heads: int = ATTENTION_HEADS,
        phase_chem_moe_expert_count: int = EXPERT_COUNT,
        phase_chem_moe_top_k: int = TOP_K,
        phase_chem_moe_expert_width: int = EXPERT_WIDTH,
        phase_chem_moe_time_width: int = TIME_WIDTH,
        phase_chem_moe_time_projection_width: int = TIME_PROJECTION_WIDTH,
        phase_chem_moe_composition_width: int = COMPOSITION_WIDTH,
        phase_chem_moe_router_width: int | None = None,
        phase_chem_moe_router_inputs: str = ROUTER_INPUTS,
        phase_chem_moe_router_scope: str = (
            "one_top2_decision_per_crystal_shared_by_all_atoms"
        ),
        phase_chem_moe_expert_drop: bool = False,
        phase_chem_moe_expert_overflow: bool = False,
        phase_chem_moe_official_targets_unchanged: bool = True,
        phase_chem_moe_official_sampler_unchanged: bool = True,
        phase_chem_moe_zero_init: bool = True,
        phase_chem_moe_initialization_schema: str = INITIALIZATION_SCHEMA,
        phase_chem_moe_global_rng_contract: str = GLOBAL_RNG_CONTRACT,
        phase_chem_moe_base_state_contract: str = BASE_STATE_CONTRACT,
        phase_chem_moe_allowed_router_inputs: tuple[str, ...] | list[str] = (
            "shared_timestep_encoding",
            "current_invariant_state",
            "current_noisy_atomic_numbers_period_group_summary",
        ),
        phase_chem_moe_forbidden_router_inputs: tuple[str, ...] | list[str] = (
            "clean_targets",
            "clean_coordinates",
            "clean_lattice",
            "property_columns",
            "row_id",
            "formation_energy",
            "e_above_hull",
            "MatterSim",
            "S.U.N.",
        ),
        **kwargs,
    ) -> None:
        if phase_chem_moe_schema != SCHEMA or phase_chem_moe_insertion != INSERTION:
            raise ValueError("Phase/Chem MoE identity changed")
        expected_router_width = (
            int(phase_chem_moe_bottleneck)
            + int(phase_chem_moe_time_projection_width)
            + int(phase_chem_moe_composition_width)
        )
        declared_router_width = (
            expected_router_width
            if phase_chem_moe_router_width is None
            else int(phase_chem_moe_router_width)
        )
        if (
            int(phase_chem_moe_expert_count) != EXPERT_COUNT
            or int(phase_chem_moe_top_k) != TOP_K
            or int(phase_chem_moe_time_projection_width)
            != TIME_PROJECTION_WIDTH
            or int(phase_chem_moe_composition_width) != COMPOSITION_WIDTH
            or declared_router_width != expected_router_width
            or str(phase_chem_moe_router_inputs) != ROUTER_INPUTS
            or str(phase_chem_moe_router_scope)
            != "one_top2_decision_per_crystal_shared_by_all_atoms"
            or phase_chem_moe_expert_drop is not False
            or phase_chem_moe_expert_overflow is not False
            or phase_chem_moe_official_targets_unchanged is not True
            or phase_chem_moe_official_sampler_unchanged is not True
            or phase_chem_moe_zero_init is not True
            or str(phase_chem_moe_initialization_schema)
            != INITIALIZATION_SCHEMA
            or str(phase_chem_moe_global_rng_contract)
            != GLOBAL_RNG_CONTRACT
            or str(phase_chem_moe_base_state_contract)
            != BASE_STATE_CONTRACT
        ):
            raise ValueError("Phase/Chem MoE declaration changed")
        if list(phase_chem_moe_allowed_router_inputs) != [
            "shared_timestep_encoding",
            "current_invariant_state",
            "current_noisy_atomic_numbers_period_group_summary",
        ]:
            raise ValueError("Phase/Chem MoE allowed router inputs changed")
        if list(phase_chem_moe_forbidden_router_inputs) != [
            "clean_targets",
            "clean_coordinates",
            "clean_lattice",
            "property_columns",
            "row_id",
            "formation_energy",
            "e_above_hull",
            "MatterSim",
            "S.U.N.",
        ]:
            raise ValueError("Phase/Chem MoE forbidden inputs changed")
        super().__init__(*args, **kwargs)
        if not self.int_blocks:
            raise ValueError("Phase/Chem MoE requires an interaction block")
        base_before = _state_sha256(self.state_dict().items())
        rng_before = _rng_snapshot()
        atom_width = int(self.atom_latent_emb.out_features)
        mixer = CrystalPhaseChemMoEGlobalMixer(
            atom_width=atom_width,
            bottleneck_width=int(phase_chem_moe_bottleneck),
            num_heads=int(phase_chem_moe_heads),
            expert_width=int(phase_chem_moe_expert_width),
            time_width=int(phase_chem_moe_time_width),
            initialization_seed=int(phase_chem_moe_initialization_seed),
            initialization_schema=str(
                phase_chem_moe_initialization_schema
            ),
        )
        self.int_blocks[0] = PhaseChemMoEInteractionBlock(
            self.int_blocks[0], mixer
        )
        base_items: list[tuple[str, torch.Tensor]] = []
        for name, value in self.state_dict().items():
            if name.startswith("int_blocks.0.mixer."):
                continue
            if name.startswith("int_blocks.0.base."):
                name = "int_blocks.0." + name.removeprefix("int_blocks.0.base.")
            base_items.append((name, value))
        base_after = _state_sha256(base_items)
        if base_before != base_after or not _rng_equal(rng_before, _rng_snapshot()):
            raise RuntimeError("MoE installation changed base state or global RNG")
        self.phase_chem_moe_base_state_before_sha256 = base_before
        self.phase_chem_moe_base_state_after_sha256 = base_after
        self.phase_chem_moe_initial_state_sha256 = mixer.initial_state_sha256
        self.phase_chem_moe_schema = SCHEMA
        self.phase_chem_moe_insertion = INSERTION
        self.phase_chem_moe_initialization_seed = int(
            phase_chem_moe_initialization_seed
        )
        self.phase_chem_moe_initialization_schema = INITIALIZATION_SCHEMA
        self.phase_chem_moe_global_rng_preserved = True

    def forward(
        self, *args, z: torch.Tensor, atom_types: torch.Tensor,
        batch: torch.Tensor, **kwargs,
    ):
        first = self.int_blocks[0]
        if not isinstance(first, PhaseChemMoEInteractionBlock):
            raise RuntimeError("first block lost Phase/Chem MoE")
        if z.ndim != 2 or z.shape[1] != first.mixer.ffn.time_width:
            raise ValueError(
                "GemNet z must be the exact shared timestep encoding; properties are forbidden"
            )
        first.set_context(batch, z, atom_types)
        try:
            return super().forward(
                *args, z=z, atom_types=atom_types, batch=batch, **kwargs
            )
        finally:
            first.clear_context()

    def consume_router_aux(self) -> RouterAux:
        first = self.int_blocks[0]
        if not isinstance(first, PhaseChemMoEInteractionBlock):
            raise RuntimeError("first block lost Phase/Chem MoE")
        return first.mixer.consume_router_aux()


def combine_official_and_router_loss(
    official_loss: torch.Tensor,
    model: MatterGenPhaseChemMoEGemNetT,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Add only the frozen router regularizer to untouched official loss."""

    if official_loss.ndim != 0:
        raise ValueError("official MatterGen loss must be one finite scalar")
    _require_device_predicate(
        torch.isfinite(official_loss),
        "official MatterGen loss must be one finite scalar",
    )
    aux = model.consume_router_aux()
    total = official_loss + aux.weighted_loss
    return total, {
        "official_loss": official_loss.detach(),
        "router_balance_loss": aux.balance_loss.detach(),
        "router_weighted_loss": aux.weighted_loss.detach(),
        "router_entropy": aux.entropy,
        "router_soft_fraction": aux.soft_fraction,
        "router_hard_fraction": aux.hard_fraction,
        "router_drop_rate": aux.drop_rate,
        "router_overflow_rate": aux.overflow_rate,
    }


class PhaseChemMoEDiffusionModule(DiffusionModule):
    """Official MatterGen diffusion plus one additive router regularizer.

    Only ``calc_loss`` changes.  Corruption, official field targets/losses,
    ``score_fn`` and sampling behavior are inherited without modification.
    """

    def __init__(
        self,
        *args,
        phase_chem_moe_loss_schema: str = DIFFUSION_WRAPPER_SCHEMA,
        router_balance_weight: float = LOAD_BALANCE_WEIGHT,
        **kwargs,
    ) -> None:
        if phase_chem_moe_loss_schema != DIFFUSION_WRAPPER_SCHEMA:
            raise ValueError("Phase/Chem MoE diffusion wrapper schema changed")
        if float(router_balance_weight) != LOAD_BALANCE_WEIGHT:
            raise ValueError("Phase/Chem MoE router balance weight changed")
        super().__init__(*args, **kwargs)
        self.phase_chem_moe_loss_schema = DIFFUSION_WRAPPER_SCHEMA
        self.router_balance_weight = float(router_balance_weight)
        if not isinstance(
            getattr(self.model, "gemnet", None),
            MatterGenPhaseChemMoEGemNetT,
        ):
            raise ValueError(
                "Phase/Chem MoE diffusion wrapper requires its GemNet target"
            )

    def calc_loss(self, batch, node_is_unmasked=None):
        official_loss, official_metrics = super().calc_loss(
            batch, node_is_unmasked=node_is_unmasked
        )
        total, router = combine_official_and_router_loss(
            official_loss, self.model.gemnet
        )
        metrics = dict(official_metrics)
        for key in (
            "router_balance_loss",
            "router_weighted_loss",
            "router_entropy",
            "router_drop_rate",
            "router_overflow_rate",
        ):
            value = router[key]
            if value.ndim != 0:
                raise RuntimeError(f"{key} must be scalar for Lightning logging")
            metrics[key] = value
        for prefix in ("router_soft_fraction", "router_hard_fraction"):
            values = router[prefix]
            if values.shape != (EXPERT_COUNT,):
                raise RuntimeError(f"{prefix} expert inventory changed")
            for expert_index, value in enumerate(values.unbind()):
                metrics[f"{prefix}_{expert_index}"] = value
        return total, metrics


def phase_chem_metric_log_spec(
    metric_name: str,
    *,
    train: bool,
) -> tuple[str, dict[str, bool]]:
    """Return the exact logging policy without changing metric reduction."""

    step_type = "train" if train else "val"
    is_router_diagnostic = metric_name.startswith("router_")
    if train and is_router_diagnostic:
        # Naming the sole epoch aggregate explicitly preserves the v3 gate
        # column (``*_train_epoch``) even though Lightning no longer forks a
        # simultaneous per-step metric.
        return f"{metric_name}_{step_type}_epoch", {
            "on_step": False,
            "on_epoch": True,
            "prog_bar": False,
            "sync_dist": True,
        }
    return f"{metric_name}_{step_type}", {
        "on_step": train,
        "on_epoch": True,
        "prog_bar": train,
        "sync_dist": True,
    }


class PhaseChemMoELightningModule(DiffusionLightningModule):
    """Keep official logging intact; synchronize router diagnostics per epoch."""

    phase_chem_moe_logging_schema = LIGHTNING_LOGGING_SCHEMA

    def _calc_loss(self, batch, train: bool):
        loss, metrics = self.diffusion_module.calc_loss(batch)
        step_type = "train" if train else "val"
        batch_size = batch.get_batch_size()
        self.log(
            f"loss_{step_type}",
            loss,
            on_step=train,
            on_epoch=True,
            prog_bar=train,
            batch_size=batch_size,
            sync_dist=True,
        )
        for name, value in metrics.items():
            log_name, policy = phase_chem_metric_log_spec(
                name,
                train=train,
            )
            self.log(
                log_name,
                value,
                batch_size=batch_size,
                **policy,
            )
        return loss


def _find_phase_chem_moe_gemnet(model: nn.Module) -> MatterGenPhaseChemMoEGemNetT:
    current: Any = model
    for attribute in ("diffusion_module", "model", "gemnet"):
        if not hasattr(current, attribute):
            raise RuntimeError(
                "trained model has no Phase/Chem MoE GemNet path"
            )
        current = getattr(current, attribute)
    if not isinstance(current, MatterGenPhaseChemMoEGemNetT):
        raise RuntimeError("trained model did not instantiate Phase/Chem MoE")
    return current


def _collective_device(trainer: Any, model: nn.Module) -> torch.device:
    distributed = (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
    )
    if distributed and str(torch.distributed.get_backend()).lower() == "nccl":
        root_device = getattr(
            getattr(trainer, "strategy", None), "root_device", None
        )
        if root_device is None:
            root_device = next(model.parameters()).device
        return torch.device(root_device)
    return torch.device("cpu")


def collect_phase_chem_moe_initialization_evidence(
    trainer: Any,
    model: nn.Module,
    *,
    expected_train_seed: int,
) -> dict[str, Any]:
    """Collect rank-wise proof of deterministic private initialization."""

    gemnet = _find_phase_chem_moe_gemnet(model)
    first = gemnet.int_blocks[0]
    if not isinstance(first, PhaseChemMoEInteractionBlock):
        raise RuntimeError("trained model lost its Phase/Chem MoE block")
    mixer = first.mixer
    expected_seed = derive_initialization_seed(expected_train_seed)
    if gemnet.phase_chem_moe_initialization_seed != expected_seed:
        raise RuntimeError("Phase/Chem MoE initialization seed changed")
    if (
        gemnet.phase_chem_moe_base_state_before_sha256
        != gemnet.phase_chem_moe_base_state_after_sha256
        or gemnet.phase_chem_moe_global_rng_preserved is not True
    ):
        raise RuntimeError("Phase/Chem MoE installation contract failed")
    architecture = {
        "atom_width": int(mixer.input_projection.in_features),
        "bottleneck_width": int(mixer.input_projection.out_features),
        "num_heads": int(mixer.attention.num_heads),
        "expert_count": int(mixer.ffn.expert_count),
        "top_k": int(mixer.ffn.top_k),
        "expert_width": int(
            mixer.ffn.experts[0][0].out_features
        ),
        "time_width": int(mixer.ffn.time_width),
        "router_width": int(mixer.ffn.router_width),
        "parameter_count": int(
            sum(parameter.numel() for parameter in mixer.parameters())
        ),
    }
    expected_architecture = {
        "atom_width": ATOM_WIDTH,
        "bottleneck_width": BOTTLENECK_WIDTH,
        "num_heads": ATTENTION_HEADS,
        "expert_count": EXPERT_COUNT,
        "top_k": TOP_K,
        "expert_width": EXPERT_WIDTH,
        "time_width": TIME_WIDTH,
        "router_width": ROUTER_WIDTH,
        "parameter_count": PHASE_CHEM_MOE_PARAMETER_COUNT,
    }
    if architecture != expected_architecture:
        raise RuntimeError("Phase/Chem MoE architecture changed")
    observed_rank = int(getattr(trainer, "global_rank", 0))
    world_size = int(getattr(trainer, "world_size", 1))
    device = _collective_device(trainer, model)
    metadata = torch.tensor(
        [observed_rank, expected_seed], dtype=torch.int64, device=device
    )
    digest_bytes = bytes.fromhex(
        gemnet.phase_chem_moe_initial_state_sha256
        + gemnet.phase_chem_moe_base_state_before_sha256
        + gemnet.phase_chem_moe_base_state_after_sha256
    )
    digests = torch.tensor(
        list(digest_bytes), dtype=torch.uint8, device=device
    )
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        if torch.distributed.get_world_size() != world_size:
            raise RuntimeError(
                "Phase/Chem MoE evidence world size changed"
            )
        gathered_metadata = [
            torch.empty_like(metadata) for _ in range(world_size)
        ]
        gathered_digests = [
            torch.empty_like(digests) for _ in range(world_size)
        ]
        torch.distributed.all_gather(gathered_metadata, metadata)
        torch.distributed.all_gather(gathered_digests, digests)
    elif world_size == 1:
        gathered_metadata = [metadata]
        gathered_digests = [digests]
    else:
        raise RuntimeError(
            "multi-rank Phase/Chem MoE run lost its process group"
        )
    ranks = []
    for rank_metadata, rank_digests in zip(
        gathered_metadata, gathered_digests
    ):
        rank, initialization_seed = [
            int(value)
            for value in rank_metadata.detach().cpu().tolist()
        ]
        raw = bytes(rank_digests.detach().cpu().tolist())
        ranks.append(
            {
                "rank": rank,
                "initialization_seed": initialization_seed,
                "initial_state_sha256": raw[:32].hex(),
                "base_state_before_sha256": raw[32:64].hex(),
                "base_state_after_sha256": raw[64:96].hex(),
                "global_rng_preserved": True,
            }
        )
    ranks.sort(key=lambda item: item["rank"])
    if [item["rank"] for item in ranks] != list(range(world_size)):
        raise RuntimeError("Phase/Chem MoE rank coverage changed")
    if len({item["initial_state_sha256"] for item in ranks}) != 1:
        raise RuntimeError("Phase/Chem MoE initialization differs by rank")
    if any(
        item["initialization_seed"] != expected_seed
        or item["base_state_before_sha256"]
        != item["base_state_after_sha256"]
        for item in ranks
    ):
        raise RuntimeError("Phase/Chem MoE rank contract failed")
    return {
        "schema": INITIALIZATION_RECEIPT_SCHEMA,
        "initialization_schema": INITIALIZATION_SCHEMA,
        "seed_offset": INITIALIZATION_SEED_OFFSET,
        "seed_formula": INITIALIZATION_SEED_FORMULA,
        "rank_policy": RANK_POLICY,
        "global_rng_contract": GLOBAL_RNG_CONTRACT,
        "base_state_contract": BASE_STATE_CONTRACT,
        "architecture": architecture,
        "world_size": world_size,
        "ranks": ranks,
    }


def validate_phase_chem_moe_initialization_evidence(
    evidence: Any,
    *,
    expected_train_seed: int,
    expected_world_size: int,
) -> None:
    """Fail closed on a saved rank-identical initialization receipt."""

    expected_seed = derive_initialization_seed(expected_train_seed)
    expected_architecture = {
        "atom_width": ATOM_WIDTH,
        "bottleneck_width": BOTTLENECK_WIDTH,
        "num_heads": ATTENTION_HEADS,
        "expert_count": EXPERT_COUNT,
        "top_k": TOP_K,
        "expert_width": EXPERT_WIDTH,
        "time_width": TIME_WIDTH,
        "router_width": ROUTER_WIDTH,
        "parameter_count": PHASE_CHEM_MOE_PARAMETER_COUNT,
    }
    expected_header = {
        "schema": INITIALIZATION_RECEIPT_SCHEMA,
        "initialization_schema": INITIALIZATION_SCHEMA,
        "seed_offset": INITIALIZATION_SEED_OFFSET,
        "seed_formula": INITIALIZATION_SEED_FORMULA,
        "rank_policy": RANK_POLICY,
        "global_rng_contract": GLOBAL_RNG_CONTRACT,
        "base_state_contract": BASE_STATE_CONTRACT,
        "architecture": expected_architecture,
        "world_size": int(expected_world_size),
    }
    if not isinstance(evidence, dict):
        raise ValueError(
            "Phase/Chem MoE initialization receipt is not a mapping"
        )
    for key, expected in expected_header.items():
        if evidence.get(key) != expected:
            raise ValueError(
                f"Phase/Chem MoE initialization receipt changed {key}"
            )
    ranks = evidence.get("ranks")
    if (
        not isinstance(ranks, list)
        or len(ranks) != int(expected_world_size)
    ):
        raise ValueError(
            "Phase/Chem MoE initialization receipt has wrong rank count"
        )
    expected_initial_hash = CrystalPhaseChemMoEGlobalMixer(
        initialization_seed=expected_seed
    ).initial_state_sha256
    initial_hashes: set[str] = set()
    for rank, item in enumerate(ranks):
        if (
            not isinstance(item, dict)
            or item.get("rank") != rank
            or item.get("initialization_seed") != expected_seed
            or item.get("global_rng_preserved") is not True
            or item.get("base_state_before_sha256")
            != item.get("base_state_after_sha256")
        ):
            raise ValueError(
                "Phase/Chem MoE rank initialization evidence is invalid"
            )
        for field in (
            "initial_state_sha256",
            "base_state_before_sha256",
            "base_state_after_sha256",
        ):
            value = item.get(field)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in value
                )
            ):
                raise ValueError(
                    "Phase/Chem MoE initialization digest is invalid"
                )
        initial_hashes.add(item["initial_state_sha256"])
    if initial_hashes != {expected_initial_hash}:
        raise ValueError(
            "Phase/Chem MoE receipt is not bound to deterministic initialization"
        )

"""Compatible winner-soup for the MP-20 CrystalGen L3 search.

The module keeps the successful dense GlobalMix path intact and adds a
chemistry/timestep-routed expert residual in parallel after the same global
attention.  It does not replace the MatterGen A/X/L corruptions, official
field losses, or sampler.  A periodic hierarchical element head is composed
outside this GemNet by the existing denoiser.
"""

from __future__ import annotations

import hashlib
from typing import Any, Iterable

import torch
from torch import nn
from torch_geometric.utils import to_dense_batch

from mattergen.common.gemnet.gemnet import GemNetT
from mattergen.diffusion.diffusion_module import DiffusionModule

from crystalgen_l3.basis_globalmix import (
    CrystalGlobalMixer,
    GlobalMixInteractionBlock,
    MatterGenGlobalMixGemNetT,
    _distributed_collective_device,
    _global_torch_rng_equal,
    _global_torch_rng_snapshot,
    _named_tensor_sha256,
    derive_globalmix_initialization_seed,
)
from crystalgen_l3.phase_chem_moe import (
    COMPOSITION_WIDTH,
    EXPERT_COUNT,
    EXPERT_WIDTH,
    LOAD_BALANCE_WEIGHT,
    PHASE_CHEM_MOE_PARAMETER_COUNT,
    TIME_PROJECTION_WIDTH,
    TIME_WIDTH,
    PhaseChemMoEFFN,
    RouterAux,
    combine_official_and_router_loss,
)


SCHEMA = "mattergen_globalmix_parallel_phasechem_hierhead_soup_v1"
INSERTION = (
    "first_interaction_after_atom_skip_before_atom_edge_concat;"
    "dense_ffn_plus_parallel_phasechem_expert_residual"
)
EXPERT_RESIDUAL_SCALE = 0.25
EXPERT_INITIALIZATION_SEED_OFFSET = 864_192
EXPERT_INITIALIZATION_SEED_FORMULA = "train_seed + 864_192"
EXPERT_INITIALIZATION_SCHEMA = (
    "crystalgen_winner_soup_expert_private_initialization_v1"
)
DIFFUSION_WRAPPER_SCHEMA = (
    "mattergen_official_loss_plus_winner_soup_router_balance_v1"
)
INITIALIZATION_RECEIPT_SCHEMA = (
    "hundred_climbs.crystalgen_sun.winner_soup_initialization_receipt.v1"
)
INITIALIZATION_RANK_POLICY = (
    "identical_private_initialization_on_every_rank"
)
MAX_TORCH_SEED = 2**63 - 1


def _state_sha256(
    items: Iterable[tuple[str, torch.Tensor]],
) -> str:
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


class DenseGlobalMixPlusPhaseChemMixer(CrystalGlobalMixer):
    """Exact dense GlobalMix with a scaled parallel expert FFN residual."""

    def __init__(
        self,
        *,
        parent: CrystalGlobalMixer,
        expert_initialization_seed: int,
        expert_residual_scale: float = EXPERT_RESIDUAL_SCALE,
    ) -> None:
        # Deliberately do not call CrystalGlobalMixer.__init__: the exact
        # already-initialized parent modules are transferred without copying
        # or reinitializing any parameter.
        nn.Module.__init__(self)
        if type(parent) is not CrystalGlobalMixer:
            raise ValueError("winner soup requires the exact dense mixer")
        if float(expert_residual_scale) != EXPERT_RESIDUAL_SCALE:
            raise ValueError("winner-soup expert residual scale changed")
        expert_initialization_seed = int(expert_initialization_seed)
        if not 0 <= expert_initialization_seed < MAX_TORCH_SEED:
            raise ValueError("winner-soup expert seed is outside torch range")

        self.input_projection = parent.input_projection
        self.attention_norm = parent.attention_norm
        self.attention = parent.attention
        self.ffn_norm = parent.ffn_norm
        self.ffn = parent.ffn
        self.output_projection = parent.output_projection
        self.initialization_seed = parent.initialization_seed
        self.initialization_schema = parent.initialization_schema
        self.initial_state_sha256 = parent.initial_state_sha256
        dense_before = _named_tensor_sha256(self.state_dict().items())

        rng_before = _global_torch_rng_snapshot()
        with torch.random.fork_rng(devices=[], enabled=True):
            torch.random.default_generator.manual_seed(
                expert_initialization_seed
            )
            self.expert_ffn = PhaseChemMoEFFN(
                bottleneck_width=self.input_projection.out_features,
                time_width=TIME_WIDTH,
                time_projection_width=TIME_PROJECTION_WIDTH,
                expert_width=EXPERT_WIDTH,
                expert_count=EXPERT_COUNT,
                top_k=2,
                load_balance_weight=LOAD_BALANCE_WEIGHT,
            )
        if any(
            parameter.device.type != "cpu"
            for parameter in self.expert_ffn.parameters()
        ):
            raise RuntimeError("winner-soup expert must initialize on CPU")
        if not _global_torch_rng_equal(
            rng_before, _global_torch_rng_snapshot()
        ):
            raise RuntimeError(
                "winner-soup expert construction advanced global RNG"
            )
        dense_after = _named_tensor_sha256(
            (name, value)
            for name, value in self.state_dict().items()
            if not name.startswith("expert_ffn.")
            and name != "expert_ffn.period_group_table"
        )
        if dense_after != dense_before:
            raise RuntimeError(
                "installing the expert residual changed dense GlobalMix"
            )
        self.expert_initialization_seed = expert_initialization_seed
        self.expert_initial_state_sha256 = _state_sha256(
            self.expert_ffn.state_dict().items()
        )
        self.expert_global_rng_preserved = True
        self.expert_residual_scale = EXPERT_RESIDUAL_SCALE
        self._pending_router_aux: RouterAux | None = None

    def forward(
        self,
        atom_state: torch.Tensor,
        batch: torch.Tensor,
        shared_timestep_encoding: torch.Tensor,
        noisy_atom_types: torch.Tensor,
    ) -> torch.Tensor:
        if (
            atom_state.ndim != 2
            or batch.ndim != 1
            or atom_state.shape[0] != batch.shape[0]
        ):
            raise ValueError(
                "winner-soup mixer expects aligned [N,H] and [N] tensors"
            )
        if batch.numel() == 0:
            if shared_timestep_encoding.shape[0] != 0:
                raise ValueError("empty atoms have nonempty timestep rows")
            return atom_state
        projected = self.input_projection(atom_state)
        dense, valid = to_dense_batch(projected, batch=batch)
        normalized = self.attention_norm(dense)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=~valid,
            need_weights=False,
        )
        dense = dense + attended
        ffn_input = self.ffn_norm(dense)
        dense_delta = self.ffn(ffn_input)
        counts = valid.sum(dim=1, keepdim=True).clamp_min(1)
        pooled = (ffn_input * valid[..., None]).sum(dim=1) / counts
        expert_delta, aux = self.expert_ffn(
            ffn_input,
            valid,
            pooled,
            shared_timestep_encoding,
            noisy_atom_types,
            batch,
        )
        dense = (
            dense
            + dense_delta
            + self.expert_residual_scale * expert_delta
        )
        self._pending_router_aux = aux
        delta = self.output_projection(dense[valid])
        return atom_state + delta

    def consume_router_aux(self) -> RouterAux:
        value = self._pending_router_aux
        self._pending_router_aux = None
        if value is None:
            raise RuntimeError(
                "winner-soup router auxiliary was absent or consumed twice"
            )
        return value


class WinnerSoupInteractionBlock(GlobalMixInteractionBlock):
    """First GemNet block with dense and routed global residuals."""

    def __init__(self, base: nn.Module, mixer: nn.Module) -> None:
        super().__init__(base, mixer)
        self._context: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
        ) = None

    def set_context(
        self,
        batch: torch.Tensor,
        shared_timestep_encoding: torch.Tensor,
        noisy_atom_types: torch.Tensor,
    ) -> None:
        if self._context is not None:
            raise RuntimeError("nested winner-soup forward is unsupported")
        self._context = (
            batch,
            shared_timestep_encoding,
            noisy_atom_types,
        )

    def clear_context(self) -> None:
        self._context = None

    def forward(
        self,
        h,
        m,
        rbf3,
        cbf3,
        id3_ragged_idx,
        id_swap,
        id3_ba,
        id3_ca,
        rbf_h,
        idx_s,
        idx_t,
    ):
        if self._context is None:
            raise RuntimeError("winner-soup block did not receive context")
        batch, timestep, noisy_atom_types = self._context
        base = self.base
        x_ca_skip = base.dense_ca(m)
        x3 = base.trip_interaction(
            m,
            rbf3,
            cbf3,
            id3_ragged_idx,
            id_swap,
            id3_ba,
            id3_ca,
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


class MatterGenWinnerSoupGemNetT(MatterGenGlobalMixGemNetT):
    """Dense GlobalMix backbone plus one parallel Phase/Chem expert path."""

    def __init__(
        self,
        *args,
        winner_soup_schema: str = SCHEMA,
        winner_soup_insertion: str = INSERTION,
        winner_soup_expert_initialization_seed: int,
        winner_soup_expert_residual_scale: float = EXPERT_RESIDUAL_SCALE,
        winner_soup_expert_initialization_schema: str = (
            EXPERT_INITIALIZATION_SCHEMA
        ),
        # These Phase/Chem declaration fields are explicit so Hydra cannot
        # silently forward an unverified field into upstream GemNet.
        phase_chem_moe_schema: str,
        phase_chem_moe_insertion: str,
        phase_chem_moe_initialization_seed: int,
        phase_chem_moe_bottleneck: int,
        phase_chem_moe_heads: int,
        phase_chem_moe_expert_count: int,
        phase_chem_moe_top_k: int,
        phase_chem_moe_expert_width: int,
        phase_chem_moe_time_width: int,
        phase_chem_moe_time_projection_width: int,
        phase_chem_moe_composition_width: int,
        phase_chem_moe_router_width: int,
        phase_chem_moe_router_inputs: str,
        phase_chem_moe_router_scope: str,
        phase_chem_moe_expert_drop: bool,
        phase_chem_moe_expert_overflow: bool,
        phase_chem_moe_official_targets_unchanged: bool,
        phase_chem_moe_official_sampler_unchanged: bool,
        phase_chem_moe_zero_init: bool,
        phase_chem_moe_initialization_schema: str,
        phase_chem_moe_global_rng_contract: str,
        phase_chem_moe_base_state_contract: str,
        phase_chem_moe_allowed_router_inputs: list[str],
        phase_chem_moe_forbidden_router_inputs: list[str],
        **kwargs,
    ) -> None:
        del (
            phase_chem_moe_initialization_seed,
            phase_chem_moe_initialization_schema,
            phase_chem_moe_global_rng_contract,
            phase_chem_moe_base_state_contract,
        )
        if (
            winner_soup_schema != SCHEMA
            or winner_soup_insertion != INSERTION
            or float(winner_soup_expert_residual_scale)
            != EXPERT_RESIDUAL_SCALE
            or winner_soup_expert_initialization_schema
            != EXPERT_INITIALIZATION_SCHEMA
            or phase_chem_moe_schema
            != "mattergen_first_block_globalmix_phase_chem_moe_v1"
            or not str(phase_chem_moe_insertion).startswith(
                "first_interaction_after_atom_skip"
            )
            or int(phase_chem_moe_bottleneck) != 128
            or int(phase_chem_moe_heads) != 4
            or int(phase_chem_moe_expert_count) != EXPERT_COUNT
            or int(phase_chem_moe_top_k) != 2
            or int(phase_chem_moe_expert_width) != EXPERT_WIDTH
            or int(phase_chem_moe_time_width) != TIME_WIDTH
            or int(phase_chem_moe_time_projection_width)
            != TIME_PROJECTION_WIDTH
            or int(phase_chem_moe_composition_width)
            != COMPOSITION_WIDTH
            or int(phase_chem_moe_router_width) != 149
            or "timestep" not in str(phase_chem_moe_router_inputs)
            or str(phase_chem_moe_router_scope)
            != "one_top2_decision_per_crystal_shared_by_all_atoms"
            or phase_chem_moe_expert_drop is not False
            or phase_chem_moe_expert_overflow is not False
            or phase_chem_moe_official_targets_unchanged is not True
            or phase_chem_moe_official_sampler_unchanged is not True
            or phase_chem_moe_zero_init is not True
            or "MatterSim" not in phase_chem_moe_forbidden_router_inputs
            or "S.U.N." not in phase_chem_moe_forbidden_router_inputs
            or "shared_timestep_encoding"
            not in phase_chem_moe_allowed_router_inputs
        ):
            raise ValueError("winner-soup declaration changed")
        super().__init__(*args, **kwargs)
        first = self.int_blocks[0]
        if type(first) is not GlobalMixInteractionBlock:
            raise RuntimeError("winner soup lost exact GlobalMix parent")
        parent_state = _named_tensor_sha256(self.state_dict().items())
        expert_seed = int(winner_soup_expert_initialization_seed)
        mixer = DenseGlobalMixPlusPhaseChemMixer(
            parent=first.mixer,
            expert_initialization_seed=expert_seed,
            expert_residual_scale=EXPERT_RESIDUAL_SCALE,
        )
        self.int_blocks[0] = WinnerSoupInteractionBlock(
            first.base, mixer
        )
        after_parent_state = _named_tensor_sha256(
            (name, value)
            for name, value in self.state_dict().items()
            if not name.startswith(
                "int_blocks.0.mixer.expert_ffn."
            )
        )
        if after_parent_state != parent_state:
            raise RuntimeError(
                "winner-soup installation changed dense GlobalMix parent"
            )
        self.winner_soup_parent_state_before_sha256 = parent_state
        self.winner_soup_parent_state_after_sha256 = after_parent_state
        self.winner_soup_global_rng_preserved = (
            mixer.expert_global_rng_preserved
        )
        self.winner_soup_schema = SCHEMA
        self.winner_soup_insertion = INSERTION
        self.winner_soup_expert_initialization_seed = expert_seed
        self.winner_soup_expert_initial_state_sha256 = (
            mixer.expert_initial_state_sha256
        )
        self.winner_soup_expert_residual_scale = EXPERT_RESIDUAL_SCALE

    def forward(
        self,
        *args,
        z: torch.Tensor,
        atom_types: torch.Tensor,
        batch: torch.Tensor,
        **kwargs,
    ):
        first = self.int_blocks[0]
        if not isinstance(first, WinnerSoupInteractionBlock):
            raise RuntimeError("first block lost winner-soup composition")
        if z.ndim != 2 or z.shape[1] != TIME_WIDTH:
            raise ValueError(
                "winner-soup z must be exact shared timestep encoding"
            )
        first.set_context(batch, z, atom_types)
        try:
            return GemNetT.forward(
                self,
                *args,
                z=z,
                atom_types=atom_types,
                batch=batch,
                **kwargs,
            )
        finally:
            first.clear_context()

    def consume_router_aux(self) -> RouterAux:
        first = self.int_blocks[0]
        if not isinstance(first, WinnerSoupInteractionBlock):
            raise RuntimeError("first block lost winner-soup composition")
        return first.mixer.consume_router_aux()


class WinnerSoupDiffusionModule(DiffusionModule):
    """Official MatterGen loss plus the same small router-balance term."""

    def __init__(
        self,
        *args,
        winner_soup_loss_schema: str = DIFFUSION_WRAPPER_SCHEMA,
        router_balance_weight: float = LOAD_BALANCE_WEIGHT,
        **kwargs,
    ) -> None:
        if winner_soup_loss_schema != DIFFUSION_WRAPPER_SCHEMA:
            raise ValueError("winner-soup diffusion schema changed")
        if float(router_balance_weight) != LOAD_BALANCE_WEIGHT:
            raise ValueError("winner-soup router balance weight changed")
        super().__init__(*args, **kwargs)
        if not isinstance(
            getattr(self.model, "gemnet", None),
            MatterGenWinnerSoupGemNetT,
        ):
            raise ValueError(
                "winner-soup diffusion wrapper requires its GemNet"
            )
        self.winner_soup_loss_schema = DIFFUSION_WRAPPER_SCHEMA
        self.router_balance_weight = LOAD_BALANCE_WEIGHT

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
                raise RuntimeError(f"{key} must be scalar")
            metrics[key] = value
        for prefix in ("router_soft_fraction", "router_hard_fraction"):
            values = router[prefix]
            if values.shape != (EXPERT_COUNT,):
                raise RuntimeError(f"{prefix} expert inventory changed")
            for index, value in enumerate(values.unbind()):
                metrics[f"{prefix}_{index}"] = value
        return total, metrics


def winner_soup_static_identity(
    gemnet: MatterGenWinnerSoupGemNetT,
) -> dict[str, Any]:
    """Return evaluator-blind architectural evidence for receipts/tests."""

    if not isinstance(gemnet, MatterGenWinnerSoupGemNetT):
        raise TypeError("expected MatterGenWinnerSoupGemNetT")
    first = gemnet.int_blocks[0]
    mixer = first.mixer
    return {
        "schema": SCHEMA,
        "insertion": INSERTION,
        "dense_globalmix_preserved": True,
        "dense_globalmix_parameter_count": 264_192,
        "parallel_expert_parameter_count": sum(
            parameter.numel()
            for parameter in mixer.expert_ffn.parameters()
        ),
        "parallel_expert_reference_parameter_count": (
            PHASE_CHEM_MOE_PARAMETER_COUNT
        ),
        "expert_residual_scale": mixer.expert_residual_scale,
        "expert_initialization_seed": (
            gemnet.winner_soup_expert_initialization_seed
        ),
        "expert_initial_state_sha256": (
            gemnet.winner_soup_expert_initial_state_sha256
        ),
        "router_inputs": (
            "shared timestep + current invariant state + "
            "current noisy composition"
        ),
        "official_AXL_targets_unchanged": True,
        "official_sampler_unchanged": True,
        "score_or_property_inputs": False,
    }


def _find_winner_soup_gemnet(
    model: nn.Module,
) -> MatterGenWinnerSoupGemNetT:
    current: Any = model
    for attribute in ("diffusion_module", "model", "gemnet"):
        if not hasattr(current, attribute):
            raise RuntimeError(
                "trained model has no winner-soup GemNet path"
            )
        current = getattr(current, attribute)
    if not isinstance(current, MatterGenWinnerSoupGemNetT):
        raise RuntimeError(
            "trained model did not instantiate the winner soup"
        )
    return current


def _expected_expert_initial_state_sha256(seed: int) -> str:
    rng_before = _global_torch_rng_snapshot()
    with torch.random.fork_rng(devices=[], enabled=True):
        torch.random.default_generator.manual_seed(int(seed))
        expert = PhaseChemMoEFFN(
            bottleneck_width=128,
            time_width=TIME_WIDTH,
            time_projection_width=TIME_PROJECTION_WIDTH,
            expert_width=EXPERT_WIDTH,
            expert_count=EXPERT_COUNT,
            top_k=2,
            load_balance_weight=LOAD_BALANCE_WEIGHT,
        )
    if not _global_torch_rng_equal(
        rng_before, _global_torch_rng_snapshot()
    ):
        raise RuntimeError(
            "reconstructing winner-soup expert advanced global RNG"
        )
    return _state_sha256(expert.state_dict().items())


def _winner_soup_architecture(
    mixer: DenseGlobalMixPlusPhaseChemMixer,
) -> dict[str, Any]:
    dense_parameter_count = sum(
        parameter.numel()
        for name, parameter in mixer.named_parameters()
        if not name.startswith("expert_ffn.")
    )
    expert_parameter_count = sum(
        parameter.numel()
        for parameter in mixer.expert_ffn.parameters()
    )
    return {
        "atom_width": int(mixer.input_projection.in_features),
        "bottleneck_width": int(mixer.input_projection.out_features),
        "num_heads": int(mixer.attention.num_heads),
        "dense_ffn_width": int(mixer.ffn[0].out_features),
        "expert_count": int(mixer.expert_ffn.expert_count),
        "top_k": int(mixer.expert_ffn.top_k),
        "expert_width": int(
            mixer.expert_ffn.experts[0][0].out_features
        ),
        "time_width": int(mixer.expert_ffn.time_width),
        "router_width": int(mixer.expert_ffn.router_width),
        "dense_parameter_count": int(dense_parameter_count),
        "expert_parameter_count": int(expert_parameter_count),
        "total_mixer_parameter_count": int(
            dense_parameter_count + expert_parameter_count
        ),
        "expert_residual_scale": float(
            mixer.expert_residual_scale
        ),
    }


def collect_winner_soup_initialization_evidence(
    trainer: Any,
    model: nn.Module,
    *,
    expected_train_seed: int,
) -> dict[str, Any]:
    """Collect rank-wise proof for both private initialization streams."""

    gemnet = _find_winner_soup_gemnet(model)
    first = gemnet.int_blocks[0]
    if not isinstance(first, WinnerSoupInteractionBlock):
        raise RuntimeError("trained model lost its winner-soup block")
    mixer = first.mixer
    if not isinstance(mixer, DenseGlobalMixPlusPhaseChemMixer):
        raise RuntimeError("trained model lost its winner-soup mixer")

    dense_seed = derive_globalmix_initialization_seed(
        int(expected_train_seed)
    )
    expert_seed = int(expected_train_seed) + (
        EXPERT_INITIALIZATION_SEED_OFFSET
    )
    if (
        gemnet.global_mix_initialization_seed != dense_seed
        or gemnet.winner_soup_expert_initialization_seed
        != expert_seed
        or gemnet.global_mix_base_state_before_sha256
        != gemnet.global_mix_base_state_after_sha256
        or gemnet.winner_soup_parent_state_before_sha256
        != gemnet.winner_soup_parent_state_after_sha256
        or gemnet.global_mix_global_rng_preserved is not True
        or gemnet.winner_soup_global_rng_preserved is not True
    ):
        raise RuntimeError(
            "winner-soup private initialization contract failed"
        )

    architecture = _winner_soup_architecture(mixer)
    observed_rank = int(getattr(trainer, "global_rank", 0))
    world_size = int(getattr(trainer, "world_size", 1))
    device = _distributed_collective_device(trainer, model)
    metadata = torch.tensor(
        [observed_rank, dense_seed, expert_seed],
        dtype=torch.int64,
        device=device,
    )
    digest_fields = (
        gemnet.global_mix_initial_state_sha256,
        gemnet.winner_soup_expert_initial_state_sha256,
        gemnet.global_mix_base_state_before_sha256,
        gemnet.global_mix_base_state_after_sha256,
        gemnet.winner_soup_parent_state_before_sha256,
        gemnet.winner_soup_parent_state_after_sha256,
    )
    digests = torch.tensor(
        list(bytes.fromhex("".join(digest_fields))),
        dtype=torch.uint8,
        device=device,
    )
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        if torch.distributed.get_world_size() != world_size:
            raise RuntimeError(
                "winner-soup initialization world size changed"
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
            "multi-rank winner-soup run lost its process group"
        )

    names = (
        "dense_initial_state_sha256",
        "expert_initial_state_sha256",
        "base_state_before_sha256",
        "base_state_after_sha256",
        "dense_parent_before_sha256",
        "dense_parent_after_sha256",
    )
    ranks: list[dict[str, Any]] = []
    for rank_metadata, rank_digests in zip(
        gathered_metadata, gathered_digests
    ):
        rank, rank_dense_seed, rank_expert_seed = [
            int(value)
            for value in rank_metadata.detach().cpu().tolist()
        ]
        raw = bytes(rank_digests.detach().cpu().tolist())
        item: dict[str, Any] = {
            "rank": rank,
            "dense_initialization_seed": rank_dense_seed,
            "expert_initialization_seed": rank_expert_seed,
            "global_rng_preserved": True,
        }
        for index, name in enumerate(names):
            item[name] = raw[index * 32 : (index + 1) * 32].hex()
        ranks.append(item)
    ranks.sort(key=lambda item: item["rank"])
    if [item["rank"] for item in ranks] != list(range(world_size)):
        raise RuntimeError(
            "winner-soup initialization rank coverage changed"
        )
    if (
        len(
            {
                (
                    item["dense_initial_state_sha256"],
                    item["expert_initial_state_sha256"],
                )
                for item in ranks
            }
        )
        != 1
    ):
        raise RuntimeError(
            "winner-soup initialization differs across ranks"
        )
    for item in ranks:
        if (
            item["dense_initialization_seed"] != dense_seed
            or item["expert_initialization_seed"] != expert_seed
            or item["base_state_before_sha256"]
            != item["base_state_after_sha256"]
            or item["dense_parent_before_sha256"]
            != item["dense_parent_after_sha256"]
        ):
            raise RuntimeError(
                "winner-soup rank initialization contract failed"
            )
    return {
        "schema": INITIALIZATION_RECEIPT_SCHEMA,
        "winner_soup_schema": SCHEMA,
        "dense_initialization_seed_offset": 264_192,
        "dense_initialization_seed_formula": (
            "train_seed + 264_192"
        ),
        "expert_initialization_seed_offset": (
            EXPERT_INITIALIZATION_SEED_OFFSET
        ),
        "expert_initialization_seed_formula": (
            EXPERT_INITIALIZATION_SEED_FORMULA
        ),
        "rank_policy": INITIALIZATION_RANK_POLICY,
        "architecture": architecture,
        "world_size": world_size,
        "ranks": ranks,
    }


def validate_winner_soup_initialization_evidence(
    evidence: Any,
    *,
    expected_train_seed: int,
    expected_world_size: int,
) -> None:
    """Fail closed on saved dense-plus-expert initialization evidence."""

    if not isinstance(evidence, dict):
        raise ValueError(
            "winner-soup initialization receipt is not a mapping"
        )
    dense_seed = derive_globalmix_initialization_seed(
        int(expected_train_seed)
    )
    expert_seed = int(expected_train_seed) + (
        EXPERT_INITIALIZATION_SEED_OFFSET
    )
    expected_dense = CrystalGlobalMixer(
        atom_width=512,
        bottleneck_width=128,
        num_heads=4,
        ffn_width=256,
        initialization_seed=dense_seed,
    )
    expected_expert_hash = _expected_expert_initial_state_sha256(
        expert_seed
    )
    dense_parameter_count = sum(
        parameter.numel() for parameter in expected_dense.parameters()
    )
    with torch.random.fork_rng(devices=[], enabled=True):
        torch.random.default_generator.manual_seed(expert_seed)
        expected_expert = PhaseChemMoEFFN(
            bottleneck_width=128,
            time_width=TIME_WIDTH,
            time_projection_width=TIME_PROJECTION_WIDTH,
            expert_width=EXPERT_WIDTH,
            expert_count=EXPERT_COUNT,
            top_k=2,
            load_balance_weight=LOAD_BALANCE_WEIGHT,
        )
    expert_parameter_count = sum(
        parameter.numel() for parameter in expected_expert.parameters()
    )
    expected_header = {
        "schema": INITIALIZATION_RECEIPT_SCHEMA,
        "winner_soup_schema": SCHEMA,
        "dense_initialization_seed_offset": 264_192,
        "dense_initialization_seed_formula": (
            "train_seed + 264_192"
        ),
        "expert_initialization_seed_offset": (
            EXPERT_INITIALIZATION_SEED_OFFSET
        ),
        "expert_initialization_seed_formula": (
            EXPERT_INITIALIZATION_SEED_FORMULA
        ),
        "rank_policy": INITIALIZATION_RANK_POLICY,
        "architecture": {
            "atom_width": 512,
            "bottleneck_width": 128,
            "num_heads": 4,
            "dense_ffn_width": 256,
            "expert_count": EXPERT_COUNT,
            "top_k": 2,
            "expert_width": EXPERT_WIDTH,
            "time_width": TIME_WIDTH,
            "router_width": 149,
            "dense_parameter_count": dense_parameter_count,
            "expert_parameter_count": expert_parameter_count,
            "total_mixer_parameter_count": (
                dense_parameter_count + expert_parameter_count
            ),
            "expert_residual_scale": EXPERT_RESIDUAL_SCALE,
        },
        "world_size": int(expected_world_size),
    }
    for key, expected in expected_header.items():
        if evidence.get(key) != expected:
            raise ValueError(
                f"winner-soup initialization receipt changed {key}"
            )
    ranks = evidence.get("ranks")
    if (
        not isinstance(ranks, list)
        or len(ranks) != int(expected_world_size)
    ):
        raise ValueError(
            "winner-soup initialization receipt has wrong rank count"
        )
    digest_fields = (
        "dense_initial_state_sha256",
        "expert_initial_state_sha256",
        "base_state_before_sha256",
        "base_state_after_sha256",
        "dense_parent_before_sha256",
        "dense_parent_after_sha256",
    )
    for rank, item in enumerate(ranks):
        if (
            not isinstance(item, dict)
            or item.get("rank") != rank
            or item.get("dense_initialization_seed") != dense_seed
            or item.get("expert_initialization_seed") != expert_seed
            or item.get("global_rng_preserved") is not True
            or item.get("base_state_before_sha256")
            != item.get("base_state_after_sha256")
            or item.get("dense_parent_before_sha256")
            != item.get("dense_parent_after_sha256")
            or item.get("dense_initial_state_sha256")
            != expected_dense.initial_state_sha256
            or item.get("expert_initial_state_sha256")
            != expected_expert_hash
        ):
            raise ValueError(
                "winner-soup rank initialization evidence is invalid"
            )
        for field in digest_fields:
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
                    "winner-soup initialization digest is invalid"
                )

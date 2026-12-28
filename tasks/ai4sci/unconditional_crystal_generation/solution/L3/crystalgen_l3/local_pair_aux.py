"""MP-20 structure-only local-packing auxiliary task for MatterGen.

The candidate keeps MatterGen's official A/X/L corruption, denoising targets,
sampler, and early GlobalMix path.  During training only, a small symmetric
head reads final atom states plus the current noisy pair distance and predicts
the clean 27-image minimum periodic distance for local atom pairs.  The target
is deterministically derived from the same clean MP-20 structure; no energy,
stability, novelty, property column, evaluator, or benchmark threshold is
available to the model.  The auxiliary head is not evaluated during sampling.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Iterable

import torch
from torch import nn
from torch.nn import functional as F

from mattergen.diffusion.diffusion_module import DiffusionModule

from crystalgen_l3.basis_globalmix import (
    GLOBALMIX_PARAMETER_COUNT,
    MatterGenGlobalMixGemNetT,
    _distributed_collective_device,
    _global_torch_rng_equal,
    _global_torch_rng_snapshot,
    _named_tensor_sha256,
)


SCHEMA = "mattergen_globalmix_clean_local_pair_aux_v1"
DIFFUSION_SCHEMA = "mattergen_official_loss_plus_local_pair_aux_v1"
TARGET_SCHEMA = "clean_27_image_minimum_periodic_pair_distance_v1"
INSERTION = "training_only_final_atom_state_symmetric_pair_head"
LOCAL_PAIR_CUTOFF_ANGSTROM = 4.0
LOCAL_PAIR_HUBER_BETA_ANGSTROM = 0.25
LOCAL_PAIR_LOSS_WEIGHT = 0.05
LOCAL_PAIR_RBF_COUNT = 16
LOCAL_PAIR_RBF_MAX_ANGSTROM = 8.0
LOCAL_PAIR_RBF_WIDTH_ANGSTROM = 0.5
LOCAL_PAIR_HIDDEN_WIDTH = 128
LOCAL_PAIR_MIN_PREDICTION_ANGSTROM = 0.5
LOCAL_PAIR_PARAMETER_COUNT = 133_377
LOCAL_PAIR_INITIALIZATION_SEED_OFFSET = (
    GLOBALMIX_PARAMETER_COUNT + LOCAL_PAIR_PARAMETER_COUNT
)
LOCAL_PAIR_INITIALIZATION_SEED_FORMULA = (
    "train_seed + 264192 + 133377"
)
INITIALIZATION_SCHEMA = "crystalgen_local_pair_private_initialization_v1"
RECEIPT_SCHEMA = (
    "hundred_climbs.crystalgen_sun.local_pair_initialization.v1"
)
MAX_TORCH_SEED = 2**63 - 1


def initialization_seed(train_seed: int) -> int:
    value = int(train_seed) + LOCAL_PAIR_INITIALIZATION_SEED_OFFSET
    if not 0 <= value < MAX_TORCH_SEED:
        raise ValueError("local-pair initialization seed is outside range")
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


@dataclass
class LocalPairPrediction:
    prediction: torch.Tensor
    source: torch.Tensor
    target: torch.Tensor
    crystal: torch.Tensor


class MatterGenGlobalMixLocalPairGemNetT(MatterGenGlobalMixGemNetT):
    """Early GlobalMix plus a training-only clean local-pair head."""

    def __init__(
        self,
        *args,
        local_pair_schema: str = SCHEMA,
        local_pair_target_schema: str = TARGET_SCHEMA,
        local_pair_insertion: str = INSERTION,
        local_pair_initialization_seed: int,
        local_pair_initialization_schema: str = INITIALIZATION_SCHEMA,
        local_pair_hidden_width: int = LOCAL_PAIR_HIDDEN_WIDTH,
        local_pair_rbf_count: int = LOCAL_PAIR_RBF_COUNT,
        local_pair_cutoff_angstrom: float = (
            LOCAL_PAIR_CUTOFF_ANGSTROM
        ),
        **kwargs,
    ) -> None:
        if (
            str(local_pair_schema) != SCHEMA
            or str(local_pair_target_schema) != TARGET_SCHEMA
            or str(local_pair_insertion) != INSERTION
            or str(local_pair_initialization_schema)
            != INITIALIZATION_SCHEMA
            or int(local_pair_hidden_width) != LOCAL_PAIR_HIDDEN_WIDTH
            or int(local_pair_rbf_count) != LOCAL_PAIR_RBF_COUNT
            or float(local_pair_cutoff_angstrom)
            != LOCAL_PAIR_CUTOFF_ANGSTROM
        ):
            raise ValueError("local-pair declaration changed")
        seed = int(local_pair_initialization_seed)
        if not 0 <= seed < MAX_TORCH_SEED:
            raise ValueError("local-pair initialization seed is invalid")
        super().__init__(*args, **kwargs)

        parent_before = _named_tensor_sha256(self.state_dict().items())
        rng_before = _global_torch_rng_snapshot()
        atom_width = int(self.atom_latent_emb.out_features)
        input_width = 2 * atom_width + LOCAL_PAIR_RBF_COUNT
        with torch.random.fork_rng(devices=[], enabled=True):
            torch.random.default_generator.manual_seed(seed)
            self.local_pair_head = nn.Sequential(
                nn.Linear(input_width, LOCAL_PAIR_HIDDEN_WIDTH),
                nn.SiLU(),
                nn.Linear(LOCAL_PAIR_HIDDEN_WIDTH, 1),
            )
        if any(
            parameter.device.type != "cpu"
            for parameter in self.local_pair_head.parameters()
        ):
            raise RuntimeError("local-pair head must initialize on CPU")
        if (
            atom_width == 512
            and sum(
                parameter.numel()
                for parameter in self.local_pair_head.parameters()
            )
            != LOCAL_PAIR_PARAMETER_COUNT
        ):
            raise RuntimeError("local-pair parameter inventory changed")
        self.register_buffer(
            "local_pair_rbf_centers",
            torch.linspace(
                0.0,
                LOCAL_PAIR_RBF_MAX_ANGSTROM,
                LOCAL_PAIR_RBF_COUNT,
            ),
            persistent=True,
        )
        shifts = torch.tensor(
            [
                [i, j, k]
                for i in (-1.0, 0.0, 1.0)
                for j in (-1.0, 0.0, 1.0)
                for k in (-1.0, 0.0, 1.0)
            ],
            dtype=torch.float32,
        )
        self.register_buffer(
            "local_pair_periodic_shifts",
            shifts,
            persistent=True,
        )
        parent_items = [
            (name, value)
            for name, value in self.state_dict().items()
            if not name.startswith("local_pair_")
        ]
        parent_after = _named_tensor_sha256(parent_items)
        if parent_before != parent_after:
            raise RuntimeError(
                "local-pair installation changed its GlobalMix parent"
            )
        if not _global_torch_rng_equal(
            rng_before, _global_torch_rng_snapshot()
        ):
            raise RuntimeError(
                "local-pair installation advanced global torch RNG"
            )
        self.local_pair_schema = SCHEMA
        self.local_pair_target_schema = TARGET_SCHEMA
        self.local_pair_insertion = INSERTION
        self.local_pair_initialization_seed = seed
        self.local_pair_initialization_schema = INITIALIZATION_SCHEMA
        self.local_pair_hidden_width = LOCAL_PAIR_HIDDEN_WIDTH
        self.local_pair_rbf_count = LOCAL_PAIR_RBF_COUNT
        self.local_pair_cutoff_angstrom = (
            LOCAL_PAIR_CUTOFF_ANGSTROM
        )
        self.local_pair_initial_state_sha256 = _state_sha256(
            (
                (name, value)
                for name, value in self.state_dict().items()
                if name.startswith("local_pair_")
            )
        )
        self.local_pair_parent_before_sha256 = parent_before
        self.local_pair_parent_after_sha256 = parent_after
        self.local_pair_global_rng_preserved = True
        self._local_pair_graph: tuple[
            torch.Tensor, torch.Tensor
        ] | None = None
        self._local_pair_prediction: LocalPairPrediction | None = None

    def generate_interaction_graph(self, *args, **kwargs):
        result = super().generate_interaction_graph(*args, **kwargs)
        if self.training:
            self._local_pair_graph = (result[0], result[2])
        return result

    def _predict_local_pairs(
        self, node_embeddings: torch.Tensor, batch: torch.Tensor
    ) -> LocalPairPrediction:
        if self._local_pair_graph is None:
            raise RuntimeError("local-pair graph was not captured")
        edge_index, noisy_distance = self._local_pair_graph
        source, target = edge_index
        distinct = source < target
        source = source[distinct]
        target = target[distinct]
        noisy_distance = noisy_distance[distinct]
        if source.numel() == 0:
            empty_float = node_embeddings.new_empty((0,))
            empty_long = batch.new_empty((0,))
            return LocalPairPrediction(
                prediction=empty_float,
                source=empty_long,
                target=empty_long,
                crystal=empty_long,
            )
        node_count = int(node_embeddings.shape[0])
        key = source.to(torch.int64) * node_count + target.to(torch.int64)
        unique_key, inverse = torch.unique(
            key, sorted=True, return_inverse=True
        )
        minimum_noisy_distance = torch.full(
            (unique_key.numel(),),
            torch.inf,
            dtype=noisy_distance.dtype,
            device=noisy_distance.device,
        )
        minimum_noisy_distance.scatter_reduce_(
            0,
            inverse,
            noisy_distance,
            reduce="amin",
            include_self=True,
        )
        unique_source = torch.div(
            unique_key, node_count, rounding_mode="floor"
        )
        unique_target = unique_key.remainder(node_count)
        crystal = batch[unique_source]
        rbf = torch.exp(
            -0.5
            * (
                (
                    minimum_noisy_distance[:, None]
                    - self.local_pair_rbf_centers[None]
                )
                / LOCAL_PAIR_RBF_WIDTH_ANGSTROM
            ).square()
        )
        left = node_embeddings[unique_source]
        right = node_embeddings[unique_target]
        features = torch.cat(
            [left + right, (left - right).abs(), rbf], dim=-1
        )
        prediction = (
            F.softplus(self.local_pair_head(features).squeeze(-1))
            + LOCAL_PAIR_MIN_PREDICTION_ANGSTROM
        )
        return LocalPairPrediction(
            prediction=prediction,
            source=unique_source,
            target=unique_target,
            crystal=crystal,
        )

    def forward(self, *args, batch: torch.Tensor, **kwargs):
        self._local_pair_graph = None
        self._local_pair_prediction = None
        output = super().forward(*args, batch=batch, **kwargs)
        if self.training:
            self._local_pair_prediction = self._predict_local_pairs(
                output.node_embeddings, batch
            )
        self._local_pair_graph = None
        return output

    def consume_local_pair_prediction(self) -> LocalPairPrediction:
        value = self._local_pair_prediction
        self._local_pair_prediction = None
        if value is None:
            raise RuntimeError("local-pair prediction is absent or stale")
        return value


def _minimum_periodic_distance(
    prediction: LocalPairPrediction,
    clean_batch: Any,
    shifts: torch.Tensor,
) -> torch.Tensor:
    delta = (
        clean_batch["pos"][prediction.target]
        - clean_batch["pos"][prediction.source]
    )
    shifted = delta[:, None, :] + shifts[None].to(
        dtype=delta.dtype, device=delta.device
    )
    lattice = clean_batch["cell"][prediction.crystal]
    cartesian = torch.einsum("eki,eij->ekj", shifted, lattice)
    return cartesian.square().sum(-1).sqrt().amin(dim=1)


def local_pair_auxiliary_loss(
    gemnet: MatterGenGlobalMixLocalPairGemNetT,
    clean_batch: Any,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    auxiliary = gemnet.consume_local_pair_prediction()
    if auxiliary.prediction.numel() == 0:
        raise RuntimeError("training batch contains no distinct atom pairs")
    with torch.no_grad():
        target = _minimum_periodic_distance(
            auxiliary,
            clean_batch,
            gemnet.local_pair_periodic_shifts,
        )
        local = target <= LOCAL_PAIR_CUTOFF_ANGSTROM
    if not bool(local.any()):
        raise RuntimeError("training batch contains no local clean pairs")
    prediction = auxiliary.prediction[local]
    target = target[local]
    crystal = auxiliary.crystal[local]
    per_pair = F.smooth_l1_loss(
        prediction,
        target,
        reduction="none",
        beta=LOCAL_PAIR_HUBER_BETA_ANGSTROM,
    )
    batch_size = int(clean_batch.get_batch_size())
    sums = per_pair.new_zeros((batch_size,))
    counts = per_pair.new_zeros((batch_size,))
    sums.scatter_add_(0, crystal, per_pair)
    counts.scatter_add_(0, crystal, torch.ones_like(per_pair))
    valid = counts > 0
    unweighted = (sums[valid] / counts[valid]).mean()
    weighted = LOCAL_PAIR_LOSS_WEIGHT * unweighted
    if not bool(torch.isfinite(weighted)):
        raise RuntimeError("local-pair auxiliary loss is non-finite")
    return weighted, {
        "local_pair_aux_loss": unweighted.detach(),
        "local_pair_weighted_loss": weighted.detach(),
        "local_pair_count": local.sum().to(
            dtype=unweighted.dtype
        ).detach(),
        "local_pair_crystal_coverage": valid.float().mean().detach(),
    }


class LocalPairAuxDiffusionModule(DiffusionModule):
    """Official MatterGen loss plus one structure-only auxiliary task."""

    def __init__(
        self,
        *args,
        local_pair_diffusion_schema: str = DIFFUSION_SCHEMA,
        local_pair_loss_weight: float = LOCAL_PAIR_LOSS_WEIGHT,
        **kwargs,
    ) -> None:
        if (
            str(local_pair_diffusion_schema) != DIFFUSION_SCHEMA
            or float(local_pair_loss_weight) != LOCAL_PAIR_LOSS_WEIGHT
        ):
            raise ValueError("local-pair diffusion declaration changed")
        super().__init__(*args, **kwargs)
        if not isinstance(
            getattr(self.model, "gemnet", None),
            MatterGenGlobalMixLocalPairGemNetT,
        ):
            raise ValueError(
                "local-pair diffusion requires local-pair GlobalMix GemNet"
            )
        self.local_pair_diffusion_schema = DIFFUSION_SCHEMA
        self.local_pair_loss_weight = LOCAL_PAIR_LOSS_WEIGHT

    def calc_loss(self, batch, node_is_unmasked=None):
        official_loss, metrics = super().calc_loss(
            batch, node_is_unmasked=node_is_unmasked
        )
        weighted, auxiliary_metrics = local_pair_auxiliary_loss(
            self.model.gemnet, batch
        )
        result = dict(metrics)
        result.update(auxiliary_metrics)
        return official_loss + weighted, result


def _find(
    model: nn.Module,
) -> MatterGenGlobalMixLocalPairGemNetT:
    current: Any = model
    for attribute in ("diffusion_module", "model", "gemnet"):
        if not hasattr(current, attribute):
            raise RuntimeError("trained model has no local-pair path")
        current = getattr(current, attribute)
    if not isinstance(current, MatterGenGlobalMixLocalPairGemNetT):
        raise RuntimeError("trained model is not local-pair GlobalMix")
    return current


def collect_local_pair_initialization_evidence(
    trainer: Any,
    model: nn.Module,
    *,
    expected_train_seed: int,
) -> dict[str, Any]:
    gemnet = _find(model)
    expected_seed = initialization_seed(expected_train_seed)
    if (
        gemnet.local_pair_initialization_seed != expected_seed
        or gemnet.local_pair_parent_before_sha256
        != gemnet.local_pair_parent_after_sha256
        or gemnet.local_pair_global_rng_preserved is not True
    ):
        raise RuntimeError("local-pair initialization contract failed")
    rank = int(getattr(trainer, "global_rank", 0))
    world_size = int(getattr(trainer, "world_size", 1))
    device = _distributed_collective_device(trainer, model)
    metadata = torch.tensor(
        [rank, expected_seed, LOCAL_PAIR_PARAMETER_COUNT],
        dtype=torch.int64,
        device=device,
    )
    packed = torch.tensor(
        list(
            bytes.fromhex(
                gemnet.local_pair_initial_state_sha256
                + gemnet.local_pair_parent_before_sha256
                + gemnet.local_pair_parent_after_sha256
            )
        ),
        dtype=torch.uint8,
        device=device,
    )
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        gathered_metadata = [
            torch.empty_like(metadata) for _ in range(world_size)
        ]
        gathered_packed = [
            torch.empty_like(packed) for _ in range(world_size)
        ]
        torch.distributed.all_gather(gathered_metadata, metadata)
        torch.distributed.all_gather(gathered_packed, packed)
    elif world_size == 1:
        gathered_metadata = [metadata]
        gathered_packed = [packed]
    else:
        raise RuntimeError("local-pair model lost its process group")
    ranks = []
    for item, digest in zip(gathered_metadata, gathered_packed):
        values = [int(value) for value in item.detach().cpu().tolist()]
        raw = bytes(digest.detach().cpu().tolist())
        ranks.append(
            {
                "rank": values[0],
                "initialization_seed": values[1],
                "parameter_count": values[2],
                "initial_state_sha256": raw[:32].hex(),
                "parent_before_sha256": raw[32:64].hex(),
                "parent_after_sha256": raw[64:96].hex(),
                "global_rng_preserved": True,
            }
        )
    ranks.sort(key=lambda item: item["rank"])
    return {
        "schema": RECEIPT_SCHEMA,
        "model_schema": SCHEMA,
        "target_schema": TARGET_SCHEMA,
        "diffusion_schema": DIFFUSION_SCHEMA,
        "insertion": INSERTION,
        "initialization_seed_formula": (
            LOCAL_PAIR_INITIALIZATION_SEED_FORMULA
        ),
        "loss_weight": LOCAL_PAIR_LOSS_WEIGHT,
        "local_cutoff_angstrom": LOCAL_PAIR_CUTOFF_ANGSTROM,
        "huber_beta_angstrom": LOCAL_PAIR_HUBER_BETA_ANGSTROM,
        "parameter_count": LOCAL_PAIR_PARAMETER_COUNT,
        "world_size": world_size,
        "ranks": ranks,
    }


def validate_local_pair_initialization_evidence(
    evidence: Any,
    *,
    expected_train_seed: int,
    expected_world_size: int,
) -> None:
    if not isinstance(evidence, dict):
        raise ValueError("local-pair evidence is absent")
    expected_header = {
        "schema": RECEIPT_SCHEMA,
        "model_schema": SCHEMA,
        "target_schema": TARGET_SCHEMA,
        "diffusion_schema": DIFFUSION_SCHEMA,
        "insertion": INSERTION,
        "initialization_seed_formula": (
            LOCAL_PAIR_INITIALIZATION_SEED_FORMULA
        ),
        "loss_weight": LOCAL_PAIR_LOSS_WEIGHT,
        "local_cutoff_angstrom": LOCAL_PAIR_CUTOFF_ANGSTROM,
        "huber_beta_angstrom": LOCAL_PAIR_HUBER_BETA_ANGSTROM,
        "parameter_count": LOCAL_PAIR_PARAMETER_COUNT,
        "world_size": int(expected_world_size),
    }
    for key, expected in expected_header.items():
        if evidence.get(key) != expected:
            raise ValueError(f"local-pair evidence changed {key}")
    ranks = evidence.get("ranks")
    expected_seed = initialization_seed(expected_train_seed)
    if not isinstance(ranks, list) or len(ranks) != expected_world_size:
        raise ValueError("local-pair evidence has wrong rank count")
    initial_hashes = set()
    parent_hashes = set()
    for rank, item in enumerate(ranks):
        if (
            item.get("rank") != rank
            or item.get("initialization_seed") != expected_seed
            or item.get("parameter_count")
            != LOCAL_PAIR_PARAMETER_COUNT
            or item.get("parent_before_sha256")
            != item.get("parent_after_sha256")
            or item.get("global_rng_preserved") is not True
        ):
            raise ValueError("local-pair rank evidence changed")
        initial_hashes.add(item.get("initial_state_sha256"))
        parent_hashes.add(item.get("parent_before_sha256"))
    if len(initial_hashes) != 1 or len(parent_hashes) != 1:
        raise ValueError("local-pair DDP initialization diverged")

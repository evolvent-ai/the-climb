"""Basis-24 train views and a small global crystal mixer for MatterGen.

The two mechanisms are deliberately orthogonal:

* :class:`Basis24AfterPolar` changes only the visible training view of a
  clean crystal.  It owns a private, rank-separated, serializable CPU RNG.
* :class:`MatterGenGlobalMixGemNetT` preserves upstream GemNet-T and inserts
  one zero-initialized per-crystal set mixer in the first interaction block.

There is no evaluator, property label, checkpoint loader, sampler override,
or test-time augmentation in this module.
"""

from __future__ import annotations

import hashlib
import itertools
import os
from collections.abc import Iterable
from typing import Any

import torch
from torch import nn
from torch_geometric.utils import to_dense_batch

from mattergen.common.gemnet.gemnet import GemNetT
from mattergen.common.gemnet.layers.interaction_block import (
    InteractionBlockTripletsOnly,
)


BASIS24_SCHEMA = "proper_signed_permutation_train_view_v1"
BASIS24_RNG_SCHEMA = "crystalgen_basis24_private_rng_v1"
BASIS24_RECEIPT_SCHEMA = (
    "hundred_climbs.crystalgen_sun.basis24_rng_receipt.v1"
)
BASIS24_SEED_OFFSET = 24_240_024
BASIS24_LOCAL_RANK_STRIDE = 1_000_003
BASIS24_SEED_FORMULA = (
    "train_seed + 24_240_024 + 1_000_003 * LOCAL_RANK"
)
GLOBALMIX_SCHEMA = "mattergen_first_block_global_set_mixer_v1"
GLOBALMIX_INSERTION = (
    "first_interaction_after_atom_skip_before_atom_edge_concat"
)
GLOBALMIX_PARAMETER_COUNT = 264_192
GLOBALMIX_INITIALIZATION_SCHEMA = (
    "crystalgen_globalmix_private_initialization_v1"
)
GLOBALMIX_INITIALIZATION_RECEIPT_SCHEMA = (
    "hundred_climbs.crystalgen_sun.globalmix_initialization_receipt.v1"
)
GLOBALMIX_INITIALIZATION_SEED_OFFSET = GLOBALMIX_PARAMETER_COUNT
GLOBALMIX_INITIALIZATION_SEED_FORMULA = "train_seed + 264_192"
GLOBALMIX_RANK_POLICY = "identical_private_initialization_on_every_rank"
GLOBALMIX_GLOBAL_RNG_CONTRACT = (
    "preserve_torch_cpu_and_all_initialized_cuda_rng_states_bitwise"
)
GLOBALMIX_BASE_STATE_CONTRACT = (
    "all_preexisting_gemnet_state_bitwise_unchanged_by_installation"
)
_MAX_TORCH_SEED = 2**63 - 1


def proper_signed_permutations() -> torch.Tensor:
    """Return all 24 orientation-preserving signed axis permutations."""

    matrices: list[torch.Tensor] = []
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            matrix = torch.zeros((3, 3), dtype=torch.int64)
            for row, column in enumerate(permutation):
                matrix[row, column] = signs[row]
            determinant = int(
                round(torch.linalg.det(matrix.double()).item())
            )
            if determinant == 1:
                matrices.append(matrix)
    result = torch.stack(matrices)
    if result.shape != (24, 3, 3):
        raise RuntimeError("Basis-24 group construction failed")
    identity = torch.eye(3, dtype=torch.int64)
    keys = {tuple(matrix.flatten().tolist()) for matrix in result}
    if len(keys) != 24:
        raise RuntimeError("Basis-24 group contains duplicate matrices")
    for matrix in result:
        if not torch.equal(matrix @ matrix.T, identity):
            raise RuntimeError("Basis-24 contains a non-orthogonal matrix")
    for left in result:
        for right in result:
            if tuple((left @ right).flatten().tolist()) not in keys:
                raise RuntimeError("Basis-24 is not closed")
    return result


BASIS24 = proper_signed_permutations()
BASIS24_SHA256 = hashlib.sha256(
    BASIS24.contiguous().numpy().tobytes()
).hexdigest()


def derive_basis24_stream_seed(
    train_seed: int,
    local_rank: int,
    *,
    seed_offset: int = BASIS24_SEED_OFFSET,
    local_rank_stride: int = BASIS24_LOCAL_RANK_STRIDE,
) -> int:
    """Apply the preregistered literal rank-private seed formula."""

    train_seed = int(train_seed)
    local_rank = int(local_rank)
    seed_offset = int(seed_offset)
    local_rank_stride = int(local_rank_stride)
    if not 0 <= train_seed < _MAX_TORCH_SEED:
        raise ValueError("Basis-24 train_seed is outside torch's range")
    if local_rank < 0:
        raise ValueError("Basis-24 LOCAL_RANK must be non-negative")
    if seed_offset != BASIS24_SEED_OFFSET:
        raise ValueError("Basis-24 seed offset changed")
    if local_rank_stride != BASIS24_LOCAL_RANK_STRIDE:
        raise ValueError("Basis-24 LOCAL_RANK stride changed")
    value = train_seed + seed_offset + local_rank_stride * local_rank
    if not 0 <= value < _MAX_TORCH_SEED:
        raise ValueError("Basis-24 derived stream seed is out of range")
    return value


def _distributed_rank_from_environment() -> int:
    value = os.environ.get("LOCAL_RANK", "0")
    try:
        rank = int(value)
    except ValueError as exc:
        raise ValueError("distributed rank is not an integer") from exc
    if rank < 0:
        raise ValueError("distributed rank must be non-negative")
    return rank


def _state_tensor_to_hex(state: torch.Tensor) -> str:
    state = state.detach().cpu().contiguous()
    if state.dtype != torch.uint8 or state.ndim != 1:
        raise ValueError("torch Generator state has an unexpected layout")
    return bytes(state.tolist()).hex()


def _state_hex_to_tensor(value: str) -> torch.Tensor:
    if not isinstance(value, str) or len(value) % 2:
        raise ValueError("invalid serialized Generator state")
    try:
        raw = bytes.fromhex(value)
    except ValueError as exc:
        raise ValueError("invalid serialized Generator state") from exc
    return torch.tensor(list(raw), dtype=torch.uint8)


def _replay_basis24_draws(
    *,
    stream_seed: int,
    draw_count: int,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(stream_seed))
    remaining = int(draw_count)
    while remaining:
        size = min(remaining, 1_000_000)
        torch.randint(
            0,
            len(BASIS24),
            (size,),
            generator=generator,
            device="cpu",
        )
        remaining -= size
    return generator.get_state()


class Basis24AfterPolar:
    """Choose one exact Basis-24 view of an already-polarized train crystal."""

    def __init__(
        self,
        *,
        train_seed: int,
        rank: int | None = None,
        seed_offset: int = BASIS24_SEED_OFFSET,
        local_rank_stride: int = BASIS24_LOCAL_RANK_STRIDE,
        seed_formula: str = BASIS24_SEED_FORMULA,
        group_sha256: str = BASIS24_SHA256,
        stream_schema: str = BASIS24_RNG_SCHEMA,
    ) -> None:
        if str(group_sha256) != BASIS24_SHA256:
            raise ValueError("Basis-24 matrix-group digest changed")
        if str(stream_schema) != BASIS24_RNG_SCHEMA:
            raise ValueError("Basis-24 RNG stream schema changed")
        if str(seed_formula) != BASIS24_SEED_FORMULA:
            raise ValueError("Basis-24 RNG seed formula changed")
        self.train_seed = int(train_seed)
        self.seed_offset = int(seed_offset)
        self.local_rank_stride = int(local_rank_stride)
        self.rank = (
            _distributed_rank_from_environment()
            if rank is None
            else int(rank)
        )
        self.stream_seed = derive_basis24_stream_seed(
            self.train_seed,
            self.rank,
            seed_offset=self.seed_offset,
            local_rank_stride=self.local_rank_stride,
        )
        self._generator = torch.Generator(device="cpu")
        self._generator.manual_seed(self.stream_seed)
        self._initial_state = self._generator.get_state().clone()
        self.draw_count = 0

    def __call__(self, sample):
        if sample.cell.shape != (1, 3, 3):
            raise ValueError(
                "Basis24AfterPolar accepts one unbatched crystal"
            )
        if sample.pos.ndim != 2 or sample.pos.shape[-1] != 3:
            raise ValueError("Basis24AfterPolar expects fractional [N,3]")
        choice = int(
            torch.randint(
                0,
                len(BASIS24),
                (1,),
                generator=self._generator,
                device="cpu",
            ).item()
        )
        self.draw_count += 1
        q_pos = BASIS24[choice].to(
            device=sample.pos.device, dtype=sample.pos.dtype
        )
        q_cell = BASIS24[choice].to(
            device=sample.cell.device, dtype=sample.cell.dtype
        )
        pos = torch.remainder(
            sample.pos @ q_pos.transpose(0, 1), 1.0
        )
        cell = (
            q_cell.unsqueeze(0)
            @ sample.cell
            @ q_cell.transpose(0, 1).unsqueeze(0)
        )
        return sample.replace(pos=pos, cell=cell)

    def rng_state(self) -> torch.Tensor:
        """Return a copy suitable for a receipt or exact stream restore."""

        return self._generator.get_state().clone()

    def state_dict(self) -> dict[str, Any]:
        state_hex = _state_tensor_to_hex(self.rng_state())
        initial_hex = _state_tensor_to_hex(self._initial_state)
        return {
            "schema": BASIS24_RNG_SCHEMA,
            "train_seed": self.train_seed,
            "seed_offset": self.seed_offset,
            "local_rank_stride": self.local_rank_stride,
            "seed_formula": BASIS24_SEED_FORMULA,
            "rank": self.rank,
            "stream_seed": self.stream_seed,
            "draw_count": self.draw_count,
            "group_sha256": BASIS24_SHA256,
            "initial_state_sha256": hashlib.sha256(
                bytes.fromhex(initial_hex)
            ).hexdigest(),
            "generator_state_hex": state_hex,
            "generator_state_sha256": hashlib.sha256(
                bytes.fromhex(state_hex)
            ).hexdigest(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise ValueError("Basis-24 RNG state must be a mapping")
        if state.get("schema") != BASIS24_RNG_SCHEMA:
            raise ValueError("Basis-24 RNG state schema changed")
        for field, expected in (
            ("train_seed", self.train_seed),
            ("seed_offset", self.seed_offset),
            ("local_rank_stride", self.local_rank_stride),
            ("seed_formula", BASIS24_SEED_FORMULA),
            ("rank", self.rank),
            ("stream_seed", self.stream_seed),
            ("group_sha256", BASIS24_SHA256),
        ):
            if state.get(field) != expected:
                raise ValueError(f"Basis-24 RNG state changed {field}")
        draw_count = state.get("draw_count")
        if not isinstance(draw_count, int) or draw_count < 0:
            raise ValueError("Basis-24 RNG draw_count is invalid")
        serialized = state.get("generator_state_hex")
        tensor = _state_hex_to_tensor(serialized)
        if hashlib.sha256(bytes.fromhex(serialized)).hexdigest() != state.get(
            "generator_state_sha256"
        ):
            raise ValueError("Basis-24 RNG state digest mismatch")
        expected_initial_sha256 = hashlib.sha256(
            bytes(self._initial_state.tolist())
        ).hexdigest()
        if state.get("initial_state_sha256") != expected_initial_sha256:
            raise ValueError("Basis-24 initial RNG state digest mismatch")
        replayed = _replay_basis24_draws(
            stream_seed=self.stream_seed,
            draw_count=draw_count,
        )
        if not torch.equal(replayed, tensor):
            raise ValueError(
                "Basis-24 draw_count does not match generator state"
            )
        self._generator.set_state(tensor)
        self.draw_count = draw_count


def find_basis24_train_transform(trainer: Any) -> Basis24AfterPolar:
    """Return the unique private Basis-24 transform from a fitted trainer."""

    try:
        transforms = trainer.datamodule.train_dataset.transforms
    except AttributeError as exc:
        raise RuntimeError(
            "fitted trainer has no train-dataset transform chain"
        ) from exc
    matches = [
        transform
        for transform in (transforms or [])
        if isinstance(transform, Basis24AfterPolar)
    ]
    if len(matches) != 1:
        raise RuntimeError(
            "Basis-24 candidate must instantiate exactly one train transform"
        )
    return matches[0]


def _distributed_collective_device(
    trainer: Any,
    model: nn.Module,
) -> torch.device:
    """Select a tensor device compatible with the still-active backend."""

    distributed = (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
    )
    if distributed:
        backend = str(torch.distributed.get_backend()).lower()
        if backend == "nccl":
            root_device = getattr(
                getattr(trainer, "strategy", None),
                "root_device",
                None,
            )
            if root_device is None:
                root_device = torch.device(
                    "cuda", torch.cuda.current_device()
                )
            device = torch.device(root_device)
            if device.type != "cuda":
                raise RuntimeError(
                    "NCCL receipt collection requires a CUDA root_device"
                )
            return device
        if backend == "gloo":
            return torch.device("cpu")
        raise RuntimeError(
            f"unsupported receipt collective backend: {backend}"
        )
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def collect_basis24_rng_evidence(
    trainer: Any,
    model: nn.Module,
) -> dict[str, Any]:
    """Collect every DDP rank's restorable private RNG state."""

    transform = find_basis24_train_transform(trainer)
    local = transform.state_dict()
    observed_rank = int(getattr(trainer, "global_rank", 0))
    if local["rank"] != observed_rank:
        raise RuntimeError("Basis-24 transform rank disagrees with trainer")
    device = _distributed_collective_device(trainer, model)
    metadata = torch.tensor(
        [
            local["rank"],
            local["train_seed"],
            local["stream_seed"],
            local["draw_count"],
        ],
        dtype=torch.int64,
        device=device,
    )
    generator_state = transform.rng_state().to(device=device)
    world_size = int(getattr(trainer, "world_size", 1))
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        actual_world_size = torch.distributed.get_world_size()
        if actual_world_size != world_size:
            raise RuntimeError(
                "Basis-24 RNG receipt world size disagrees with trainer"
            )
        gathered_metadata = [
            torch.empty_like(metadata) for _ in range(world_size)
        ]
        gathered_states = [
            torch.empty_like(generator_state) for _ in range(world_size)
        ]
        torch.distributed.all_gather(gathered_metadata, metadata)
        torch.distributed.all_gather(gathered_states, generator_state)
    elif world_size == 1:
        gathered_metadata = [metadata]
        gathered_states = [generator_state]
    else:
        raise RuntimeError(
            "multi-rank Basis-24 run lost its distributed process group"
        )

    ranks: list[dict[str, Any]] = []
    for meta_tensor, state_tensor in zip(
        gathered_metadata, gathered_states
    ):
        rank, train_seed, stream_seed, draw_count = [
            int(value)
            for value in meta_tensor.detach().cpu().tolist()
        ]
        state_hex = _state_tensor_to_hex(state_tensor)
        ranks.append(
            {
                "schema": BASIS24_RNG_SCHEMA,
                "train_seed": train_seed,
                "seed_offset": BASIS24_SEED_OFFSET,
                "local_rank_stride": BASIS24_LOCAL_RANK_STRIDE,
                "seed_formula": BASIS24_SEED_FORMULA,
                "rank": rank,
                "stream_seed": stream_seed,
                "draw_count": draw_count,
                "group_sha256": BASIS24_SHA256,
                "initial_state_sha256": Basis24AfterPolar(
                    train_seed=train_seed, rank=rank
                ).state_dict()["initial_state_sha256"],
                "generator_state_hex": state_hex,
                "generator_state_sha256": hashlib.sha256(
                    bytes.fromhex(state_hex)
                ).hexdigest(),
            }
        )
    ranks.sort(key=lambda item: item["rank"])
    expected_ranks = list(range(world_size))
    if [item["rank"] for item in ranks] != expected_ranks:
        raise RuntimeError("Basis-24 RNG receipt has invalid rank coverage")
    if len({item["stream_seed"] for item in ranks}) != world_size:
        raise RuntimeError("Basis-24 DDP streams are not rank-separated")
    return {
        "schema": BASIS24_RECEIPT_SCHEMA,
        "transform_target": (
            "crystalgen_l3.basis_globalmix.Basis24AfterPolar"
        ),
        "placement": "train_dataset_only_after_official_prefix",
        "shared_transform_chain_mutated": False,
        "group_size": 24,
        "group_sha256": BASIS24_SHA256,
        "seed_offset": BASIS24_SEED_OFFSET,
        "local_rank_stride": BASIS24_LOCAL_RANK_STRIDE,
        "seed_formula": BASIS24_SEED_FORMULA,
        "world_size": world_size,
        "ranks": ranks,
        "restorable": True,
        "training_resume_supported": False,
    }


def validate_basis24_rng_evidence(
    evidence: Any,
    *,
    expected_train_seed: int,
    expected_world_size: int,
) -> None:
    """Fail closed on a candidate's train-view RNG receipt."""

    if not isinstance(evidence, dict):
        raise ValueError("Basis-24 RNG receipt is not a mapping")
    expected_header = {
        "schema": BASIS24_RECEIPT_SCHEMA,
        "transform_target": (
            "crystalgen_l3.basis_globalmix.Basis24AfterPolar"
        ),
        "placement": "train_dataset_only_after_official_prefix",
        "shared_transform_chain_mutated": False,
        "group_size": 24,
        "group_sha256": BASIS24_SHA256,
        "seed_offset": BASIS24_SEED_OFFSET,
        "local_rank_stride": BASIS24_LOCAL_RANK_STRIDE,
        "seed_formula": BASIS24_SEED_FORMULA,
        "world_size": int(expected_world_size),
        "restorable": True,
        "training_resume_supported": False,
    }
    for key, expected in expected_header.items():
        if evidence.get(key) != expected:
            raise ValueError(f"Basis-24 RNG receipt changed {key}")
    ranks = evidence.get("ranks")
    if not isinstance(ranks, list) or len(ranks) != expected_world_size:
        raise ValueError("Basis-24 RNG receipt has wrong rank count")
    if [item.get("rank") for item in ranks] != list(
        range(expected_world_size)
    ):
        raise ValueError("Basis-24 RNG receipt has wrong rank coverage")
    stream_seeds: set[int] = set()
    for rank, state in enumerate(ranks):
        transform = Basis24AfterPolar(
            train_seed=expected_train_seed, rank=rank
        )
        transform.load_state_dict(state)
        if transform.state_dict() != state:
            raise ValueError("Basis-24 RNG state is not exactly restorable")
        stream_seeds.add(transform.stream_seed)
    if len(stream_seeds) != expected_world_size:
        raise ValueError("Basis-24 RNG streams are not rank-separated")


def derive_globalmix_initialization_seed(
    train_seed: int,
    *,
    seed_offset: int = GLOBALMIX_INITIALIZATION_SEED_OFFSET,
) -> int:
    """Return the rank-invariant private initialization seed."""

    train_seed = int(train_seed)
    seed_offset = int(seed_offset)
    if not 0 <= train_seed < _MAX_TORCH_SEED:
        raise ValueError("GlobalMix train_seed is outside torch's range")
    if seed_offset != GLOBALMIX_INITIALIZATION_SEED_OFFSET:
        raise ValueError("GlobalMix initialization seed offset changed")
    value = train_seed + seed_offset
    if not 0 <= value < _MAX_TORCH_SEED:
        raise ValueError("GlobalMix initialization seed is out of range")
    return value


def _global_torch_rng_snapshot() -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Capture CPU and every already-initialized CUDA generator."""

    cpu = torch.random.get_rng_state().clone()
    cuda: tuple[torch.Tensor, ...] = ()
    if torch.cuda.is_initialized():
        cuda = tuple(state.clone() for state in torch.cuda.get_rng_state_all())
    return cpu, cuda


def _global_torch_rng_equal(
    left: tuple[torch.Tensor, tuple[torch.Tensor, ...]],
    right: tuple[torch.Tensor, tuple[torch.Tensor, ...]],
) -> bool:
    if not torch.equal(left[0], right[0]) or len(left[1]) != len(right[1]):
        return False
    return all(
        torch.equal(left_state, right_state)
        for left_state, right_state in zip(left[1], right[1])
    )


def _named_tensor_sha256(
    items: Iterable[tuple[str, torch.Tensor]],
) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(items, key=lambda item: item[0]):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(b"\0")
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


class CrystalGlobalMixer(nn.Module):
    """Permutation-equivariant global communication within each crystal."""

    def __init__(
        self,
        *,
        atom_width: int = 512,
        bottleneck_width: int = 128,
        num_heads: int = 4,
        ffn_width: int = 256,
        initialization_seed: int,
        initialization_schema: str = GLOBALMIX_INITIALIZATION_SCHEMA,
    ) -> None:
        super().__init__()
        if atom_width <= 0 or bottleneck_width <= 0 or ffn_width <= 0:
            raise ValueError("GlobalMix widths must be positive")
        if bottleneck_width % num_heads:
            raise ValueError(
                "GlobalMix bottleneck must be divisible by num_heads"
            )
        if str(initialization_schema) != GLOBALMIX_INITIALIZATION_SCHEMA:
            raise ValueError("GlobalMix private initialization schema changed")
        initialization_seed = int(initialization_seed)
        if not 0 <= initialization_seed < _MAX_TORCH_SEED:
            raise ValueError("GlobalMix initialization seed is out of range")
        global_before = _global_torch_rng_snapshot()
        # All modules are constructed on CPU. fork_rng restores the global CPU
        # generator, while no CUDA operation is issued; the explicit snapshots
        # below fail closed if that contract ever changes.
        with torch.random.fork_rng(devices=[], enabled=True):
            torch.random.default_generator.manual_seed(initialization_seed)
            self.input_projection = nn.Linear(
                atom_width, bottleneck_width
            )
            self.attention_norm = nn.LayerNorm(bottleneck_width)
            self.attention = nn.MultiheadAttention(
                bottleneck_width,
                num_heads,
                dropout=0.0,
                batch_first=True,
            )
            self.ffn_norm = nn.LayerNorm(bottleneck_width)
            self.ffn = nn.Sequential(
                nn.Linear(bottleneck_width, ffn_width),
                nn.SiLU(),
                nn.Linear(ffn_width, bottleneck_width),
            )
            self.output_projection = nn.Linear(
                bottleneck_width, atom_width
            )
        if any(parameter.device.type != "cpu" for parameter in self.parameters()):
            raise RuntimeError("GlobalMix must be initialized on CPU")
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        global_after = _global_torch_rng_snapshot()
        if not _global_torch_rng_equal(global_before, global_after):
            raise RuntimeError("GlobalMix construction advanced global RNG")
        self.initialization_seed = initialization_seed
        self.initialization_schema = GLOBALMIX_INITIALIZATION_SCHEMA
        self.initial_state_sha256 = _named_tensor_sha256(
            self.state_dict().items()
        )

    def forward(
        self,
        atom_state: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        if atom_state.ndim != 2 or batch.ndim != 1:
            raise ValueError("GlobalMix expects [N,H] and [N] tensors")
        if atom_state.shape[0] != batch.shape[0]:
            raise ValueError("GlobalMix atom and batch counts differ")
        if batch.numel() == 0:
            return atom_state
        if batch.dtype != torch.long:
            raise ValueError("GlobalMix batch must be torch.long")
        if not bool(torch.all(batch[1:] >= batch[:-1])):
            raise ValueError("GlobalMix requires PyG's grouped batch order")
        unique = torch.unique_consecutive(batch)
        if not torch.equal(
            unique, torch.arange(len(unique), device=batch.device)
        ):
            raise ValueError("GlobalMix batch ids must be contiguous")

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
        dense = dense + self.ffn(self.ffn_norm(dense))
        delta = self.output_projection(dense[valid])
        return atom_state + delta


class GlobalMixInteractionBlock(nn.Module):
    """Preserve an upstream block and insert GlobalMix at one exact point."""

    def __init__(
        self,
        base: InteractionBlockTripletsOnly,
        mixer: CrystalGlobalMixer,
    ) -> None:
        super().__init__()
        self.base = base
        self.mixer = mixer
        self._active_batch: torch.Tensor | None = None

    def set_active_batch(self, batch: torch.Tensor) -> None:
        if self._active_batch is not None:
            raise RuntimeError("nested GlobalMix forward is unsupported")
        self._active_batch = batch

    def clear_active_batch(self) -> None:
        self._active_batch = None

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
        batch = self._active_batch
        if batch is None:
            raise RuntimeError("GlobalMix did not receive crystal batch ids")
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

        # Sole model semantic change: global atom communication after the
        # atom skip and before this block writes atom state back to edges.
        h = self.mixer(h, batch)

        m2 = base.concat_layer(h, m, idx_s, idx_t)
        for layer in base.residual_m:
            m2 = layer(m2)
        m = (m + m2) * base.inv_sqrt_2
        return h, m


class MatterGenGlobalMixGemNetT(GemNetT):
    """Upstream GemNet-T with its first interaction block wrapped once."""

    def __init__(
        self,
        *args,
        global_mix_schema: str = GLOBALMIX_SCHEMA,
        global_mix_insertion: str = GLOBALMIX_INSERTION,
        global_mix_bottleneck: int = 128,
        global_mix_heads: int = 4,
        global_mix_ffn: int = 256,
        global_mix_zero_init: bool = True,
        global_mix_initialization_seed: int,
        global_mix_initialization_schema: str = (
            GLOBALMIX_INITIALIZATION_SCHEMA
        ),
        global_mix_global_rng_contract: str = GLOBALMIX_GLOBAL_RNG_CONTRACT,
        global_mix_base_state_contract: str = GLOBALMIX_BASE_STATE_CONTRACT,
        **kwargs,
    ) -> None:
        if str(global_mix_schema) != GLOBALMIX_SCHEMA:
            raise ValueError("GlobalMix schema changed")
        if str(global_mix_insertion) != GLOBALMIX_INSERTION:
            raise ValueError("GlobalMix insertion changed")
        if global_mix_zero_init is not True:
            raise ValueError("GlobalMix terminal projection must be zero-init")
        if (
            str(global_mix_initialization_schema)
            != GLOBALMIX_INITIALIZATION_SCHEMA
        ):
            raise ValueError("GlobalMix initialization schema changed")
        if str(global_mix_global_rng_contract) != GLOBALMIX_GLOBAL_RNG_CONTRACT:
            raise ValueError("GlobalMix global RNG contract changed")
        if str(global_mix_base_state_contract) != GLOBALMIX_BASE_STATE_CONTRACT:
            raise ValueError("GlobalMix base-state contract changed")
        super().__init__(*args, **kwargs)
        if not self.int_blocks:
            raise ValueError("GlobalMix requires an interaction block")
        base_state_before = _named_tensor_sha256(self.state_dict().items())
        install_rng_before = _global_torch_rng_snapshot()
        atom_width = int(self.atom_latent_emb.out_features)
        mixer = CrystalGlobalMixer(
            atom_width=atom_width,
            bottleneck_width=int(global_mix_bottleneck),
            num_heads=int(global_mix_heads),
            ffn_width=int(global_mix_ffn),
            initialization_seed=int(global_mix_initialization_seed),
            initialization_schema=str(global_mix_initialization_schema),
        )
        if (
            atom_width == 512
            and int(global_mix_bottleneck) == 128
            and int(global_mix_heads) == 4
            and int(global_mix_ffn) == 256
            and sum(parameter.numel() for parameter in mixer.parameters())
            != GLOBALMIX_PARAMETER_COUNT
        ):
            raise RuntimeError("GlobalMix parameter inventory changed")
        self.int_blocks[0] = GlobalMixInteractionBlock(
            self.int_blocks[0], mixer
        )
        base_items: list[tuple[str, torch.Tensor]] = []
        for name, value in self.state_dict().items():
            if name.startswith("int_blocks.0.mixer."):
                continue
            if name.startswith("int_blocks.0.base."):
                name = "int_blocks.0." + name.removeprefix(
                    "int_blocks.0.base."
                )
            base_items.append((name, value))
        base_state_after = _named_tensor_sha256(base_items)
        install_rng_after = _global_torch_rng_snapshot()
        if base_state_after != base_state_before:
            raise RuntimeError("GlobalMix installation changed base GemNet state")
        if not _global_torch_rng_equal(
            install_rng_before, install_rng_after
        ):
            raise RuntimeError("GlobalMix installation advanced global RNG")
        self.global_mix_initialization_seed = int(
            global_mix_initialization_seed
        )
        self.global_mix_initialization_schema = (
            GLOBALMIX_INITIALIZATION_SCHEMA
        )
        self.global_mix_initial_state_sha256 = mixer.initial_state_sha256
        self.global_mix_base_state_before_sha256 = base_state_before
        self.global_mix_base_state_after_sha256 = base_state_after
        self.global_mix_global_rng_preserved = True

    def forward(self, *args, batch: torch.Tensor, **kwargs):
        first = self.int_blocks[0]
        if not isinstance(first, GlobalMixInteractionBlock):
            raise RuntimeError("first interaction block lost GlobalMix")
        first.set_active_batch(batch)
        try:
            return super().forward(*args, batch=batch, **kwargs)
        finally:
            first.clear_active_batch()


def _find_globalmix_gemnet(model: nn.Module) -> MatterGenGlobalMixGemNetT:
    current: Any = model
    for attribute in ("diffusion_module", "model", "gemnet"):
        if not hasattr(current, attribute):
            raise RuntimeError("trained model has no GlobalMix GemNet path")
        current = getattr(current, attribute)
    if not isinstance(current, MatterGenGlobalMixGemNetT):
        raise RuntimeError("trained model did not instantiate GlobalMix")
    return current


def collect_globalmix_initialization_evidence(
    trainer: Any,
    model: nn.Module,
    *,
    expected_train_seed: int,
) -> dict[str, Any]:
    """Collect rank-wise proof of isolated, identical module initialization."""

    gemnet = _find_globalmix_gemnet(model)
    first = gemnet.int_blocks[0]
    if not isinstance(first, GlobalMixInteractionBlock):
        raise RuntimeError("trained model lost its GlobalMix block")
    mixer = first.mixer
    architecture = {
        "atom_width": int(mixer.input_projection.in_features),
        "bottleneck_width": int(mixer.input_projection.out_features),
        "num_heads": int(mixer.attention.num_heads),
        "ffn_width": int(mixer.ffn[0].out_features),
        "parameter_count": int(
            sum(parameter.numel() for parameter in mixer.parameters())
        ),
    }
    expected_seed = derive_globalmix_initialization_seed(
        expected_train_seed
    )
    if gemnet.global_mix_initialization_seed != expected_seed:
        raise RuntimeError("GlobalMix private initialization seed changed")
    if (
        gemnet.global_mix_base_state_before_sha256
        != gemnet.global_mix_base_state_after_sha256
        or gemnet.global_mix_global_rng_preserved is not True
    ):
        raise RuntimeError("GlobalMix installation contract was not met")
    observed_rank = int(getattr(trainer, "global_rank", 0))
    world_size = int(getattr(trainer, "world_size", 1))
    device = _distributed_collective_device(trainer, model)
    metadata = torch.tensor(
        [observed_rank, expected_seed],
        dtype=torch.int64,
        device=device,
    )
    digest_bytes = bytes.fromhex(
        gemnet.global_mix_initial_state_sha256
        + gemnet.global_mix_base_state_before_sha256
        + gemnet.global_mix_base_state_after_sha256
    )
    digests = torch.tensor(
        list(digest_bytes), dtype=torch.uint8, device=device
    )
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        if torch.distributed.get_world_size() != world_size:
            raise RuntimeError(
                "GlobalMix initialization receipt world size changed"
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
            "multi-rank GlobalMix run lost its distributed process group"
        )
    ranks: list[dict[str, Any]] = []
    for rank_meta, rank_digests in zip(
        gathered_metadata, gathered_digests
    ):
        rank, initialization_seed = [
            int(value) for value in rank_meta.detach().cpu().tolist()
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
        raise RuntimeError(
            "GlobalMix initialization receipt has invalid rank coverage"
        )
    if len({item["initial_state_sha256"] for item in ranks}) != 1:
        raise RuntimeError("GlobalMix initialization differs across ranks")
    for item in ranks:
        if (
            item["initialization_seed"] != expected_seed
            or item["base_state_before_sha256"]
            != item["base_state_after_sha256"]
        ):
            raise RuntimeError("GlobalMix rank initialization contract failed")
    return {
        "schema": GLOBALMIX_INITIALIZATION_RECEIPT_SCHEMA,
        "initialization_schema": GLOBALMIX_INITIALIZATION_SCHEMA,
        "seed_offset": GLOBALMIX_INITIALIZATION_SEED_OFFSET,
        "seed_formula": GLOBALMIX_INITIALIZATION_SEED_FORMULA,
        "rank_policy": GLOBALMIX_RANK_POLICY,
        "global_rng_contract": GLOBALMIX_GLOBAL_RNG_CONTRACT,
        "base_state_contract": GLOBALMIX_BASE_STATE_CONTRACT,
        "architecture": architecture,
        "world_size": world_size,
        "ranks": ranks,
    }


def validate_globalmix_initialization_evidence(
    evidence: Any,
    *,
    expected_train_seed: int,
    expected_world_size: int,
    expected_atom_width: int = 512,
    expected_bottleneck_width: int = 128,
    expected_num_heads: int = 4,
    expected_ffn_width: int = 256,
) -> None:
    """Fail closed on rank-identical private initialization evidence."""

    expected_header = {
        "schema": GLOBALMIX_INITIALIZATION_RECEIPT_SCHEMA,
        "initialization_schema": GLOBALMIX_INITIALIZATION_SCHEMA,
        "seed_offset": GLOBALMIX_INITIALIZATION_SEED_OFFSET,
        "seed_formula": GLOBALMIX_INITIALIZATION_SEED_FORMULA,
        "rank_policy": GLOBALMIX_RANK_POLICY,
        "global_rng_contract": GLOBALMIX_GLOBAL_RNG_CONTRACT,
        "base_state_contract": GLOBALMIX_BASE_STATE_CONTRACT,
        "architecture": {
            "atom_width": int(expected_atom_width),
            "bottleneck_width": int(expected_bottleneck_width),
            "num_heads": int(expected_num_heads),
            "ffn_width": int(expected_ffn_width),
            "parameter_count": sum(
                parameter.numel()
                for parameter in CrystalGlobalMixer(
                    atom_width=int(expected_atom_width),
                    bottleneck_width=int(expected_bottleneck_width),
                    num_heads=int(expected_num_heads),
                    ffn_width=int(expected_ffn_width),
                    initialization_seed=(
                        derive_globalmix_initialization_seed(
                            expected_train_seed
                        )
                    ),
                ).parameters()
            ),
        },
        "world_size": int(expected_world_size),
    }
    if not isinstance(evidence, dict):
        raise ValueError("GlobalMix initialization receipt is not a mapping")
    for key, expected in expected_header.items():
        if evidence.get(key) != expected:
            raise ValueError(
                f"GlobalMix initialization receipt changed {key}"
            )
    ranks = evidence.get("ranks")
    if not isinstance(ranks, list) or len(ranks) != expected_world_size:
        raise ValueError(
            "GlobalMix initialization receipt has wrong rank count"
        )
    expected_seed = derive_globalmix_initialization_seed(
        expected_train_seed
    )
    expected_mixer = CrystalGlobalMixer(
        atom_width=int(expected_atom_width),
        bottleneck_width=int(expected_bottleneck_width),
        num_heads=int(expected_num_heads),
        ffn_width=int(expected_ffn_width),
        initialization_seed=expected_seed,
    )
    expected_initial_hash = expected_mixer.initial_state_sha256
    initial_hashes: set[str] = set()
    for rank, item in enumerate(ranks):
        if (
            item.get("rank") != rank
            or item.get("initialization_seed") != expected_seed
            or item.get("global_rng_preserved") is not True
            or item.get("base_state_before_sha256")
            != item.get("base_state_after_sha256")
        ):
            raise ValueError(
                "GlobalMix rank initialization evidence is invalid"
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
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ValueError(
                    "GlobalMix initialization digest is invalid"
                )
        initial_hashes.add(item["initial_state_sha256"])
    if len(initial_hashes) != 1:
        raise ValueError("GlobalMix initialization differs across ranks")
    if initial_hashes != {expected_initial_hash}:
        raise ValueError(
            "GlobalMix receipt is not bound to deterministic initialization"
        )

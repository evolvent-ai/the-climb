"""Short-horizon denoiser EMA with a terminal, generation-ready checkpoint.

The shadow is created only after DDP synchronization, updated exactly once
after every optimizer step, and copied into the live denoiser only after
training has ended.  It is deliberately not registered as module state:
the terminal checkpoint contains one unambiguous set of EMA-selected model
weights and remains strictly loadable for generation without a teacher or
second checkpoint.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import math
import re
from typing import Any

import torch

from mattergen.diffusion.lightning_module import DiffusionLightningModule


EMA_SCHEMA = "hundred_climbs.crystalgen_sun.terminal_denoiser_ema.v1"
SELECTION_SCHEMA = (
    "hundred_climbs.crystalgen_sun.terminal_ema_selection.v1"
)
DECAY = 0.999
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def hash_named_tensors(values: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(values):
        tensor = values[name]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"state entry {name} is not a tensor")
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(b"\0")
        digest.update(
            value.reshape(-1).view(torch.uint8).numpy().tobytes()
        )
    return digest.hexdigest()


class TerminalEMALightningModule(DiffusionLightningModule):
    """Official MatterGen Lightning module plus a train-time EMA shadow."""

    def __init__(
        self,
        diffusion_module,
        optimizer_partial=None,
        scheduler_partials=None,
        *,
        terminal_ema_decay: float = DECAY,
        terminal_ema_schema: str = EMA_SCHEMA,
    ) -> None:
        if (
            float(terminal_ema_decay) != DECAY
            or str(terminal_ema_schema) != EMA_SCHEMA
        ):
            raise ValueError("terminal EMA declaration changed")
        super().__init__(
            diffusion_module=diffusion_module,
            optimizer_partial=optimizer_partial,
            scheduler_partials=scheduler_partials,
        )
        self.terminal_ema_decay = DECAY
        self.terminal_ema_schema = EMA_SCHEMA
        self._terminal_ema_shadow: dict[str, torch.Tensor] | None = None
        self._terminal_ema_update_count = 0
        self._terminal_ema_finalized = False

    def on_fit_start(self) -> None:
        super().on_fit_start()
        if (
            self._terminal_ema_shadow is not None
            or self._terminal_ema_update_count != 0
            or self._terminal_ema_finalized
        ):
            raise RuntimeError("terminal EMA refuses resumed or reused state")
        state = self.diffusion_module.model.state_dict()
        self._terminal_ema_shadow = {
            name: value.detach().clone() for name, value in state.items()
        }

    @torch.no_grad()
    def _update_terminal_ema(self) -> None:
        shadow = self._terminal_ema_shadow
        if shadow is None or self._terminal_ema_finalized:
            raise RuntimeError("terminal EMA update outside active training")
        current = self.diffusion_module.model.state_dict()
        if current.keys() != shadow.keys():
            raise RuntimeError("terminal EMA state inventory changed")
        first = self._terminal_ema_update_count == 0
        copy_groups: dict[
            tuple[torch.device, torch.dtype],
            tuple[list[torch.Tensor], list[torch.Tensor]],
        ] = {}
        lerp_groups: dict[
            tuple[torch.device, torch.dtype],
            tuple[list[torch.Tensor], list[torch.Tensor]],
        ] = {}
        for name, value in current.items():
            source = value.detach()
            target = shadow[name]
            if (
                source.device != target.device
                or source.dtype != target.dtype
                or source.shape != target.shape
            ):
                raise RuntimeError(
                    f"terminal EMA tensor identity changed for {name}"
                )
            groups = (
                copy_groups
                if first
                or not (
                    source.is_floating_point() or source.is_complex()
                )
                else lerp_groups
            )
            targets, sources = groups.setdefault(
                (source.device, source.dtype), ([], [])
            )
            targets.append(target)
            sources.append(source)
        for targets, sources in copy_groups.values():
            torch._foreach_copy_(targets, sources)
        for targets, sources in lerp_groups.values():
            torch._foreach_lerp_(targets, sources, 1.0 - DECAY)
        self._terminal_ema_update_count += 1

    def optimizer_step(
        self,
        epoch: int,
        batch_idx: int,
        optimizer,
        optimizer_closure=None,
    ) -> None:
        super().optimizer_step(
            epoch=epoch,
            batch_idx=batch_idx,
            optimizer=optimizer,
            optimizer_closure=optimizer_closure,
        )
        self._update_terminal_ema()

    @torch.no_grad()
    def finalize_terminal_ema(
        self,
        *,
        trainer_global_step: int,
        expected_world_size: int,
    ) -> dict[str, Any]:
        """Prove rank consensus, select EMA, and discard the shadow."""

        shadow = self._terminal_ema_shadow
        updates = self._terminal_ema_update_count
        if (
            shadow is None
            or self._terminal_ema_finalized
            or updates <= 0
            or updates != int(trainer_global_step)
        ):
            raise RuntimeError(
                "terminal EMA update count does not match global_step"
            )
        raw_state = self.diffusion_module.model.state_dict()
        raw_sha256 = hash_named_tensors(raw_state)
        ema_sha256 = hash_named_tensors(shadow)
        if raw_sha256 == ema_sha256:
            raise RuntimeError("terminal raw and EMA denoisers are identical")

        world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_available()
            and torch.distributed.is_initialized()
            else 1
        )
        if world_size != int(expected_world_size):
            raise RuntimeError("terminal EMA DDP world size changed")
        # Lightning moves registered parameters back to CPU before
        # ``Trainer.fit`` returns, while the NCCL process group remains live.
        # Use the process-group device for the small rank-consensus payload.
        backend = (
            str(torch.distributed.get_backend())
            if world_size > 1
            else ""
        )
        if backend == "nccl":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "terminal EMA NCCL consensus has no CUDA device"
                )
            device = torch.device("cuda", torch.cuda.current_device())
        elif backend == "gloo":
            device = torch.device("cpu")
        else:
            device = next(self.parameters()).device
        metadata = torch.tensor(
            [updates],
            dtype=torch.int64,
            device=device,
        )
        digest = torch.tensor(
            list(bytes.fromhex(raw_sha256 + ema_sha256)),
            dtype=torch.uint8,
            device=device,
        )
        if world_size > 1:
            gathered_metadata = [
                torch.empty_like(metadata) for _ in range(world_size)
            ]
            gathered_digest = [
                torch.empty_like(digest) for _ in range(world_size)
            ]
            torch.distributed.all_gather(gathered_metadata, metadata)
            torch.distributed.all_gather(gathered_digest, digest)
        else:
            gathered_metadata = [metadata]
            gathered_digest = [digest]
        ranks: list[dict[str, Any]] = []
        for rank, (rank_meta, rank_digest) in enumerate(
            zip(gathered_metadata, gathered_digest)
        ):
            raw = bytes(rank_digest.detach().cpu().tolist())
            ranks.append(
                {
                    "rank": rank,
                    "update_count": int(rank_meta.item()),
                    "raw_denoiser_sha256": raw[:32].hex(),
                    "ema_denoiser_sha256": raw[32:].hex(),
                }
            )
        if any(
            item["update_count"] != updates
            or item["raw_denoiser_sha256"] != raw_sha256
            or item["ema_denoiser_sha256"] != ema_sha256
            for item in ranks
        ):
            raise RuntimeError("terminal EMA states diverged across ranks")

        incompatible = self.diffusion_module.model.load_state_dict(
            shadow, strict=True
        )
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError("terminal EMA selection was not strict")
        selected_sha256 = hash_named_tensors(
            self.diffusion_module.model.state_dict()
        )
        if selected_sha256 != ema_sha256:
            raise RuntimeError("live terminal denoiser is not the EMA")
        self._terminal_ema_shadow = None
        self._terminal_ema_finalized = True
        return {
            "schema": EMA_SCHEMA,
            "decay": DECAY,
            "update_count": updates,
            "initialized_after_ddp_sync": True,
            "update_event": "after_each_optimizer_step",
            "first_update_policy": "exact_copy",
            "averaged_state": "diffusion_module.model_full_state",
            "effective_horizon_steps": 1.0 / (1.0 - DECAY),
            "half_life_steps": math.log(0.5) / math.log(DECAY),
            "generation_selection": "terminal_checkpoint_ema_only",
            "raw_denoiser_sha256": raw_sha256,
            "ema_denoiser_sha256": ema_sha256,
            "selected_denoiser_sha256": selected_sha256,
            "states_distinct": True,
            "world_size": world_size,
            "ranks": ranks,
        }


def validate_terminal_ema_evidence(
    value: Any,
    *,
    expected_global_step: int,
    expected_world_size: int,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("terminal EMA evidence is absent")
    expected_keys = {
        "schema",
        "decay",
        "update_count",
        "initialized_after_ddp_sync",
        "update_event",
        "first_update_policy",
        "averaged_state",
        "effective_horizon_steps",
        "half_life_steps",
        "generation_selection",
        "raw_denoiser_sha256",
        "ema_denoiser_sha256",
        "selected_denoiser_sha256",
        "states_distinct",
        "world_size",
        "ranks",
    }
    if set(value) != expected_keys:
        raise ValueError("terminal EMA evidence fields are ambiguous")
    fixed = {
        "schema": EMA_SCHEMA,
        "decay": DECAY,
        "update_count": int(expected_global_step),
        "initialized_after_ddp_sync": True,
        "update_event": "after_each_optimizer_step",
        "first_update_policy": "exact_copy",
        "averaged_state": "diffusion_module.model_full_state",
        "generation_selection": "terminal_checkpoint_ema_only",
        "states_distinct": True,
        "world_size": int(expected_world_size),
    }
    for field, expected in fixed.items():
        if value.get(field) != expected:
            raise ValueError(f"terminal EMA evidence changed {field}")
    for field in (
        "raw_denoiser_sha256",
        "ema_denoiser_sha256",
        "selected_denoiser_sha256",
    ):
        digest = value.get(field)
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise ValueError(f"terminal EMA evidence has invalid {field}")
    if (
        value["raw_denoiser_sha256"] == value["ema_denoiser_sha256"]
        or value["selected_denoiser_sha256"]
        != value["ema_denoiser_sha256"]
    ):
        raise ValueError("terminal EMA selection is ambiguous")
    if not math.isclose(
        float(value.get("effective_horizon_steps", math.nan)),
        1.0 / (1.0 - DECAY),
        rel_tol=0.0,
        abs_tol=1e-9,
    ) or not math.isclose(
        float(value.get("half_life_steps", math.nan)),
        math.log(0.5) / math.log(DECAY),
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ValueError("terminal EMA horizon changed")
    ranks = value.get("ranks")
    if not isinstance(ranks, list) or len(ranks) != expected_world_size:
        raise ValueError("terminal EMA rank coverage changed")
    for rank, item in enumerate(ranks):
        if item != {
            "rank": rank,
            "update_count": int(expected_global_step),
            "raw_denoiser_sha256": value["raw_denoiser_sha256"],
            "ema_denoiser_sha256": value["ema_denoiser_sha256"],
        }:
            raise ValueError("terminal EMA rank consensus changed")
    return dict(value)


def validate_checkpoint_selected_ema(
    model: Any,
    evidence: Any,
    *,
    expected_global_step: int,
    expected_world_size: int,
) -> dict[str, Any]:
    validated = validate_terminal_ema_evidence(
        evidence,
        expected_global_step=expected_global_step,
        expected_world_size=expected_world_size,
    )
    active = hash_named_tensors(model.diffusion_module.model.state_dict())
    if active != validated["ema_denoiser_sha256"]:
        raise ValueError("restored checkpoint did not select terminal EMA")
    return {
        "schema": SELECTION_SCHEMA,
        "selected": "ema",
        "strict_terminal_checkpoint_restore": True,
        "raw_denoiser_sha256": validated["raw_denoiser_sha256"],
        "ema_denoiser_sha256": validated["ema_denoiser_sha256"],
        "active_denoiser_sha256": active,
        "update_count": validated["update_count"],
        "decay": validated["decay"],
    }


def checkpoint_selected_denoiser_sha256(payload: Any) -> str:
    """Hash the selected denoiser directly from a Lightning checkpoint."""

    if not isinstance(payload, Mapping):
        raise ValueError("terminal EMA checkpoint is not a mapping")
    state = payload.get("state_dict")
    if not isinstance(state, Mapping):
        raise ValueError("terminal EMA checkpoint has no state_dict")
    prefix = "diffusion_module.model."
    selected = {
        str(name).removeprefix(prefix): value
        for name, value in state.items()
        if str(name).startswith(prefix)
    }
    if not selected:
        raise ValueError("terminal EMA checkpoint has no denoiser state")
    return hash_named_tensors(selected)

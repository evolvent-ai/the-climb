"""Checkpoint save/resume (DeepSpec @005e03b8, unchanged except that the resolved
config is dumped as JSON instead of copying a config *file*: this harness has no
config file — the recipe is frozen code and the package supplies MODEL_ARGS)."""
import json
import os
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import FullStateDictConfig, StateDictType

from deepspec.utils import (
    config_to_plain_dict,
    ensure_dir,
    is_global_main_process,
    print_on_global_main,
    print_on_local_main,
    safe_symlink,
)


TRAIN_CONFIG_FILE_NAME = "train_config.json"


def discover_latest_checkpoint(checkpoint_dir):
    latest_link = os.path.join(checkpoint_dir, "step_latest")
    if not (os.path.islink(latest_link) or os.path.isdir(latest_link)):
        return None
    return os.path.realpath(latest_link)


def save_train_config(*, train_config, checkpoint_dir: str) -> str:
    dest_path = os.path.join(checkpoint_dir, TRAIN_CONFIG_FILE_NAME)
    if not is_global_main_process():
        return dest_path
    ensure_dir(checkpoint_dir)
    with open(dest_path, "w", encoding="utf-8") as handle:
        json.dump(config_to_plain_dict(train_config), handle, indent=2, default=str)
    return dest_path


@dataclass(frozen=True)
class TrainingResumeState:
    next_micro_step: int


def load_resume_draft_model(*, resume_checkpoint_dir, draft_model, device, precision_dtype, global_rank):
    state_path = _rank_training_state_path(resume_checkpoint_dir, global_rank)
    assert os.path.exists(state_path)
    resumed_model = type(draft_model).from_pretrained(
        resume_checkpoint_dir,
        dtype=precision_dtype,
        attn_implementation=str(draft_model.config._attn_implementation),
    )
    resumed_model = resumed_model.to(device=device, dtype=precision_dtype)
    resumed_model.set_embedding_head_trainable(False)
    return resumed_model


def load_training_state(*, resume_checkpoint_dir, optimizer, global_rank, world_size,
                        local_batch_size, gradient_accumulation_steps, micro_batches_per_epoch):
    state_path = _rank_training_state_path(resume_checkpoint_dir, global_rank)
    assert os.path.exists(state_path)
    checkpoint = torch.load(state_path, map_location="cpu", weights_only=False)
    optimizer.load_state_dict(checkpoint["optimizer"])
    next_micro_step = int(checkpoint["next_micro_step"])
    assert next_micro_step % gradient_accumulation_steps == 0
    assert int(checkpoint["global_rank"]) == int(global_rank)
    assert int(checkpoint["world_size"]) == int(world_size)
    assert int(checkpoint["local_batch_size"]) == int(local_batch_size)
    torch.set_rng_state(checkpoint["torch_rng"])
    torch.cuda.set_rng_state(checkpoint["torch_cuda_rng"])
    np.random.set_state(checkpoint["numpy_rng"])
    random.setstate(checkpoint["python_rng"])
    global_step = next_micro_step // gradient_accumulation_steps
    current_epoch = next_micro_step // micro_batches_per_epoch + 1
    print_on_global_main(f"AUTO-RESUME from {resume_checkpoint_dir}, next_micro_step={next_micro_step}")
    print_on_local_main(f"Resumed: global_step={global_step}, epoch={current_epoch}")
    return TrainingResumeState(next_micro_step=next_micro_step)


def save_checkpoint(*, model, draft_model, optimizer, checkpoint_dir_root, train_config,
                    next_micro_step, gradient_accumulation_steps, global_rank, world_size,
                    local_batch_size) -> str:
    assert next_micro_step % gradient_accumulation_steps == 0
    global_step = next_micro_step // gradient_accumulation_steps
    checkpoint_dir = os.path.join(checkpoint_dir_root, f"step_{global_step}")
    if is_global_main_process():
        ensure_dir(checkpoint_dir)
        save_train_config(train_config=train_config, checkpoint_dir=checkpoint_dir)
    dist.barrier()
    _save_model_checkpoint(model=model, draft_model=draft_model, checkpoint_dir=checkpoint_dir)
    training_state = _serialize_training_state(
        optimizer=optimizer, next_micro_step=next_micro_step,
        gradient_accumulation_steps=gradient_accumulation_steps,
        global_rank=global_rank, world_size=world_size, local_batch_size=local_batch_size,
    )
    torch.save(training_state, _rank_training_state_path(checkpoint_dir, global_rank))
    dist.barrier()
    if is_global_main_process():
        safe_symlink(checkpoint_dir, os.path.join(checkpoint_dir_root, "step_latest"))
        print_on_global_main(f"Saved checkpoint to {checkpoint_dir}")
    dist.barrier()
    return checkpoint_dir


def _rank_training_state_path(checkpoint_dir: str, global_rank: int) -> str:
    return os.path.join(checkpoint_dir, f"training_state.rank{int(global_rank)}.pt")


def _serialize_training_state(*, optimizer, next_micro_step, gradient_accumulation_steps,
                              global_rank, world_size, local_batch_size):
    assert next_micro_step % gradient_accumulation_steps == 0
    return {
        "next_micro_step": int(next_micro_step),
        "optimizer": optimizer.state_dict(),
        "global_rank": int(global_rank),
        "world_size": int(world_size),
        "local_batch_size": int(local_batch_size),
        "torch_rng": torch.get_rng_state(),
        "torch_cuda_rng": torch.cuda.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
    }


def _full_model_state_dict(model):
    assert isinstance(model, FSDP), "training model must be wrapped in FSDP"
    state_dict_config = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, state_dict_config):
        return model.state_dict()


def _save_model_checkpoint(*, model, draft_model, checkpoint_dir: str):
    state_dict = _full_model_state_dict(model)
    if is_global_main_process():
        draft_state_dict = {}
        for key, value in state_dict.items():
            normalized_key = key
            if normalized_key.startswith("_orig_mod."):
                normalized_key = normalized_key[len("_orig_mod."):]
            draft_state_dict[normalized_key] = value
        assert draft_state_dict, "Failed to extract draft model state_dict from checkpoint."
        draft_model.save_pretrained(checkpoint_dir, state_dict=draft_state_dict)

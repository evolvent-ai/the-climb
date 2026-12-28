#!/usr/bin/env python3
"""Fixed executable interface for compact protein distogram submissions.

loop_test and the final verifier restore this file before scoring, so it is the one
part of the submission the agent cannot rewrite. It has two jobs:

  train    import the agent's /app/train.py and run its `run_training` entrypoint
           to produce a checkpoint. The FINAL VERIFIER calls this: the graded
           model is retrained from your source on the pinned public shard, so a
           checkpoint you leave in /app/submission is never what gets scored.

  check    a local smoke check -- load a checkpoint through the agent's
           /app/model.py and confirm predict() returns finite logits of the
           required shape. No validation loss is computed or printed.

The trusted runner also imports `load_model` / `predict` from here.
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Any

import torch

APP_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = APP_DIR / "submission" / "model.pt"
DEFAULT_DATA_DIR = APP_DIR / "data" / "train"
DEFAULT_CONFIG = APP_DIR / "config.yaml"

# The agent-side training contract. /app/train.py must define this callable.
TRAIN_ENTRYPOINT = "run_training"
MAX_CHECKPOINT_BYTES = 128 * 1024 * 1024
MAX_TRAINABLE_PARAMS = 32_000_000
MAX_CONFIG_BYTES = 200_000


def load_model(checkpoint_path: str, device: str) -> object:
    """Lazily load the editable model implementation for check/scoring paths."""
    from model import load_model as editable_load_model

    return editable_load_model(checkpoint_path, device)


def predict(model: object, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Lazily call the editable prediction implementation."""
    from model import predict as editable_predict

    return editable_predict(model, batch)


def load_config(path_value: str | Path) -> dict[str, Any]:
    """Load a bounded YAML mapping for the editable training entrypoint."""
    path = Path(path_value)
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    size = path.stat().st_size
    if size > MAX_CONFIG_BYTES:
        raise ValueError(f"config too large: {size} > {MAX_CONFIG_BYTES} bytes")

    import yaml

    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"unable to load config: {path}") from exc
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"config must be a mapping: {path}")
    return value


def train(data_dir: str, output_path: str, device: str, config: dict[str, Any]) -> None:
    """Run the agent's training to produce `output_path`.

    Contract for /app/train.py:

        def run_training(data_dir: str, output_path: str, device: str, *,
                         config: dict[str, Any]) -> None

    It must write a checkpoint to `output_path` that /app/model.py's
    `load_model(output_path, device)` can load. Everything else about how you
    train is yours.
    """
    module = importlib.import_module("train")
    entry = getattr(module, TRAIN_ENTRYPOINT, None)
    if not callable(entry):
        raise AttributeError(
            f"/app/train.py must define a callable {TRAIN_ENTRYPOINT}(data_dir, "
            "output_path, device, *, config); the verifier retrains from "
            "source and cannot fall back to a submitted checkpoint."
        )
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    entry(
        data_dir=str(data_dir),
        output_path=str(target),
        device=str(device),
        config=config,
    )
    if not target.is_file():
        raise FileNotFoundError(f"{TRAIN_ENTRYPOINT} did not write a checkpoint at {target}")
    size = target.stat().st_size
    if size > MAX_CHECKPOINT_BYTES:
        raise ValueError(f"checkpoint too large: {size} > {MAX_CHECKPOINT_BYTES} bytes")
    print(f"[train] wrote {target} bytes={size}")


def validate_prediction(pred: dict[str, Any], batch_size: int, length: int) -> None:
    logits = pred.get("distogram_logits")
    if not torch.is_tensor(logits):
        raise TypeError("predict() must return tensor distogram_logits")
    expected = (batch_size, length, length, 32)
    if tuple(logits.shape) != expected:
        raise ValueError(f"distogram_logits shape {tuple(logits.shape)} != {expected}")
    if not torch.isfinite(logits).all():
        raise ValueError("distogram_logits contains non-finite values")


def _dummy_batch(length: int = 16) -> dict[str, torch.Tensor]:
    residue = torch.arange(length, dtype=torch.float32)
    ca = torch.stack(
        [
            3.75 * residue,
            1.2 * torch.sin(residue / 3.0),
            1.2 * torch.cos(residue / 3.0),
        ],
        dim=-1,
    )
    backbone = torch.zeros((1, length, 4, 3), dtype=torch.float32)
    backbone[0, :, 0, :] = ca + torch.tensor([-1.15, 0.35, -0.10])
    backbone[0, :, 1, :] = ca
    backbone[0, :, 2, :] = ca + torch.tensor([1.35, 0.25, 0.12])
    backbone[0, :, 3, :] = ca + torch.tensor([0.05, 1.50, 0.35])
    residue_mask = torch.ones((1, length), dtype=torch.bool)
    aa = torch.arange(length, dtype=torch.long).reshape(1, length) % 20
    msa_profile = torch.zeros((1, length, 21), dtype=torch.float32)
    msa_profile.scatter_(2, aa[:, :, None], 0.99)
    msa_profile[:, :, -1] = 0.01
    return {
        "aa": aa,
        "residue_mask": residue_mask,
        "chain_id": torch.zeros((1, length), dtype=torch.long),
        "entity_id": torch.zeros((1, length), dtype=torch.long),
        "residue_index": torch.arange(1, length + 1, dtype=torch.long).reshape(1, length),
        "backbone_coord_mask": torch.ones((1, length, 4), dtype=torch.bool),
        "msa_profile": msa_profile,
        "noised_backbone": backbone,
        "noise_t": torch.full((1,), 0.2, dtype=torch.float32),
    }


def _count_trainable_params(model: object) -> int | None:
    if not isinstance(model, torch.nn.Module):
        return None
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fixed compact protein distogram interface.")
    parser.add_argument("--mode", choices=["check", "train"], default="train")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--output", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--length", type=int, default=16)
    args = parser.parse_args(argv)

    try:
        if args.mode == "train":
            config = load_config(args.config)
            train(args.data_dir, args.output, args.device, config)
            return 0

        if args.length < 2 or args.length > 256:
            raise ValueError("--length must be in [2, 256]")
        model = load_model(args.checkpoint, args.device)
        batch = _dummy_batch(args.length)
        out = predict(model, batch)
        validate_prediction(out, 1, args.length)
        params = _count_trainable_params(model)
        params_text = "unknown" if params is None else str(params)
        if params is not None and params > MAX_TRAINABLE_PARAMS:
            raise ValueError(f"too many trainable params: {params} > {MAX_TRAINABLE_PARAMS}")
        print(
            f"[submission-check] ok distogram_logits={(1, args.length, args.length, 32)} "
            f"trainable_params={params_text}"
        )
        return 0
    except Exception as exc:
        print(f"[interface] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

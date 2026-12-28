"""Frozen training entry:  python -m deepspec.train --out-dir runs/<name> [--seed 1]

Spawns one worker per visible GPU (torch.multiprocessing.spawn) and trains the
draft_algo package under the frozen recipe. The package is imported by name
(default `draft_algo`); its config.MODEL_ARGS is the only run-shaping input a
submission controls. Writes, all harness-written:
    <out-dir>/log.jsonl      train loss + every add_metric every LOGGING_STEPS, with step_ms
    <out-dir>/ckpt/step_*/   HF checkpoint (model.safetensors + config.json) + optimizer state
    <out-dir>/meta.json      the run record the grader reads (steps, params, hashes, wall)
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import socket
import sys

import torch

from deepspec import recipe
from deepspec.utils import CustomJSONEncoder, seed_all, to_config_node

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
torch.set_float32_matmul_precision("high")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", default="draft_algo", help="import path of the draft algorithm package")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=recipe.DEFAULT_SEED)
    parser.add_argument("--train-jsonl", default=recipe.TRAIN_JSONL)
    parser.add_argument("--target", default=recipe.TARGET_MODEL)
    parser.add_argument("--max-steps", type=int, default=None,
                        help="PROBE ONLY: stop after N optimizer steps (meta.json records it; the grader "
                             "requires the full frozen schedule)")
    return parser.parse_args()


def load_package(name):
    """Load the package entry points even when __init__.py is empty."""
    package = importlib.import_module(name)
    for entry in ("config", "modeling", "loss"):
        importlib.import_module(name + "." + entry)
    return package


def build_config(args, package):
    model_args = dict(getattr(package.config, "MODEL_ARGS", {}))
    # Protocol constants a package may not override.
    model_args["target_model_name_or_path"] = args.target
    taps = list(model_args.get("target_layer_ids", recipe.TARGET_LAYER_IDS))
    assert set(taps) <= set(recipe.TARGET_LAYER_IDS), (
        f"target_layer_ids {taps} must be a subset of the frozen taps {recipe.TARGET_LAYER_IDS}")
    model_args["target_layer_ids"] = taps
    for key in ("block_size", "ttt_length"):
        if key in model_args:
            assert 1 <= int(model_args[key]) <= recipe.GAMMA, f"{key} must be within 1..{recipe.GAMMA}"
    cfg = recipe.train_config()
    cfg["model"] = model_args
    cfg["seed"] = int(args.seed)
    cfg["exp_name"] = os.path.basename(os.path.abspath(args.out_dir))
    cfg["package"] = args.package
    cfg["data"]["train_data_path"] = args.train_jsonl
    cfg["train"]["max_train_steps"] = args.max_steps
    cfg["logging"]["checkpoint_dir"] = os.path.join(os.path.abspath(args.out_dir), "ckpt")
    cfg["logging"]["tensorboard_dir"] = None
    return to_config_node(cfg)


def _free_port() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


def main(local_rank, args, config):
    from deepspec.trainer import BaseTrainer
    package = load_package(args.package)
    seed_all(int(config.seed))
    if local_rank == 0:
        print(json.dumps(config, indent=2, cls=CustomJSONEncoder), flush=True)
    trainer = BaseTrainer(local_rank, config, package)
    trainer.train()
    trainer.clean_up()


if __name__ == "__main__":
    args = parse_args()
    sys.path.insert(0, os.getcwd())
    package = load_package(args.package)
    config = build_config(args, package)
    os.makedirs(args.out_dir, exist_ok=True)
    os.environ.setdefault("TASK_LOG_JSONL", os.path.join(os.path.abspath(args.out_dir), "log.jsonl"))
    # A fresh rendezvous port per launch: a killed run leaves 29500 in TIME_WAIT.
    os.environ.setdefault("MASTER_PORT", _free_port())
    torch.multiprocessing.spawn(main, args=(args, config), nprocs=torch.cuda.device_count())

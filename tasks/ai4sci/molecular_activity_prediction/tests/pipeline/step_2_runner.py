"""Execute candidate phases via the shared candidate_exec implementation."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import yaml

from common import EvaluationError, capture_tree, json_write
from pipeline.step_1_submission import MAX_MODEL_BYTES, capture_checkpoint


def _executor():
    path = Path(os.environ.get("TASK_INFRA_DIR", "/opt/task_infra")) / "candidate_exec.py"
    spec = importlib.util.spec_from_file_location("task_candidate_exec", path)
    if spec is None or spec.loader is None:
        raise EvaluationError("executor_unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_config(source: Path) -> dict:
    cfg = yaml.safe_load((source / "config.yaml").read_text()) or {}
    if not isinstance(cfg, dict):
        raise EvaluationError("invalid_config")
    return cfg


def run_phase(source: Path, exchange: Path, venv: Path, phase: str,
              run_block: dict, *, wall_sec: float) -> dict:
    exchange.mkdir(parents=True, exist_ok=True)
    cfg = load_config(source)
    cfg["run"] = dict(run_block)
    path = exchange / "config.run.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    env = dict(os.environ)
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "VIRTUAL_ENV"):
        env.pop(key, None)
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false", "XDG_CACHE_HOME": "/tmp/cache",
                "HF_HOME": "/tmp/huggingface", "TMPDIR": "/tmp"})
    argv = [str(venv / "bin/python"), str(source / "interface.py"), phase, "--config", str(path)]
    started = time.monotonic()
    try:
        result = _executor().run(argv, artifact_dir=str(source), output_dir=str(exchange),
                                 venv_dir=str(venv), env=env, timeout=wall_sec)
    except subprocess.TimeoutExpired as exc:
        raise EvaluationError(f"{phase}_timeout") from exc
    except (OSError, RuntimeError) as exc:
        raise EvaluationError(f"{phase}_launch_failed") from exc
    elapsed = time.monotonic() - started
    if elapsed > wall_sec:
        raise EvaluationError(f"{phase}_timeout")
    if result.returncode != 0:
        # Candidate-controlled stdout/stderr never become the backend's JSON.
        raise EvaluationError(f"{phase}_failed")
    return {"phase": phase, "seconds": elapsed}


def training_inputs(source: Path) -> dict:
    return {"train_csv": str(source / "data/train.csv")}


def prepare(source: Path, work: Path, venv: Path, *, seed: int, wall_sec: float) -> dict:
    exchange = work / "prepare"
    receipt = run_phase(source, exchange, venv, "prepare", {
        **training_inputs(source),
        "prepared_dir": "/output/prepared", "seed": seed, "wall_sec": wall_sec,
    }, wall_sec=wall_sec)
    target = work / "prepared"
    receipt["files"] = capture_tree(exchange / "prepared", target,
                                    total_limit=MAX_MODEL_BYTES, file_limit=MAX_MODEL_BYTES)
    return receipt


def train(source: Path, work: Path, venv: Path, *, seed: int, wall_sec: float) -> tuple[Path, dict]:
    exchange = work / "train"
    exchange.mkdir()
    capture_tree(work / "prepared", exchange / "prepared",
                 total_limit=MAX_MODEL_BYTES, file_limit=MAX_MODEL_BYTES)
    # This is a new, empty output location; development checkpoints were never
    # collected into source and prepare's artifacts cannot occupy this path.
    receipt = run_phase(source, exchange, venv, "train", {
        **training_inputs(source),
        "prepared_dir": "/output/prepared", "out_dir": "/output/model",
        "seed": seed, "wall_sec": wall_sec,
    }, wall_sec=wall_sec)
    model = work / "trained_model"
    receipt.update(capture_checkpoint(exchange / "model", model))
    return model, receipt


def predict(source: Path, work: Path, venv: Path, checkpoint: Path, request: dict,
            *, seed: int, wall_sec: float) -> tuple[Path, dict]:
    exchange = work / "predict"
    exchange.mkdir()
    capture_checkpoint(checkpoint, exchange / "model")
    json_write(exchange / "request.json", request)
    receipt = run_phase(source, exchange, venv, "predict", {
        "ckpt_dir": "/output/model", "smiles_file": "/output/request.json",
        "predictions_file": "/output/predictions.json", "seed": seed, "wall_sec": wall_sec,
    }, wall_sec=wall_sec)
    path = exchange / "predictions.json"
    if not path.is_file():
        raise EvaluationError("malformed_output")
    return path, receipt

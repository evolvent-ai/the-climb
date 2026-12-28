#!/usr/bin/env python3
"""Fixed prepare/train/predict contract; implementations live in solution.py.

Importing this module does not import the submission or machine-learning stack.
The grader replaces config.run and enforces phase deadlines externally.
Local prepared_dir, out_dir and ckpt_dir name dedicated artifact directories,
not recipe source. In-app artifact subtrees are excluded from source capture;
the application root, its ancestors and required recipe files cannot be outputs.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
from pathlib import Path
import sys

APP_DIR = Path(__file__).resolve().parent
RUN_KEYS = frozenset({"train_csv", "prepared_dir", "out_dir", "ckpt_dir",
                      "smiles_file", "predictions_file", "seed", "wall_sec"})
DEFAULTS = {
    "train_csv": "data/train.csv",
    "prepared_dir": "runs/prepared", "out_dir": "runs/latest", "ckpt_dir": "runs/latest",
    "seed": 0, "wall_sec": 7200,
}


def load_config(path: Path) -> dict:
    import yaml
    cfg = yaml.safe_load(path.read_text()) or {}
    if not isinstance(cfg, dict) or not isinstance(cfg.get("run", {}), dict):
        raise ValueError("config and config.run must be mappings")
    extra = set(cfg.get("run", {})) - RUN_KEYS
    if extra:
        raise ValueError(f"unknown execution keys: {sorted(extra)}")
    return cfg


def run_value(config: dict, key: str):
    value = config.get("run", {}).get(key, DEFAULTS.get(key))
    if value is None:
        raise ValueError(f"run.{key} is required")
    if key in {"seed", "wall_sec"}:
        return value
    path = Path(value)
    return str(path if path.is_absolute() else APP_DIR / path)


def predictions_vector(values, n: int) -> list[float]:
    if hasattr(values, "tolist"):
        values = values.tolist()
    if not isinstance(values, (list, tuple)) or len(values) != n:
        raise ValueError("predict must return one value per input SMILES")
    result = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError("predict must return a finite one-dimensional numeric vector")
        result.append(float(v))
    return result


def execute(phase: str, config: dict) -> None:
    sys.path.insert(0, str(APP_DIR))
    method = importlib.import_module("solution")
    seed = run_value(config, "seed")
    wall = run_value(config, "wall_sec")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if isinstance(wall, bool) or not isinstance(wall, (float, int)) or not math.isfinite(wall) or wall <= 0:
        raise ValueError("wall_sec must be positive and finite")
    if phase == "prepare":
        method.prepare(train_csv=run_value(config, "train_csv"),
                       out_dir=run_value(config, "prepared_dir"), seed=seed, config=config)
    elif phase == "train":
        method.train(train_csv=run_value(config, "train_csv"),
                     prepared_dir=run_value(config, "prepared_dir"),
                     out_dir=run_value(config, "out_dir"), wall_sec=float(wall), seed=seed, config=config)
    elif phase == "predict":
        request = json.loads(Path(run_value(config, "smiles_file")).read_text())
        if not isinstance(request, dict) or set(request) != {"smiles"}:
            raise ValueError("prediction request must contain only smiles")
        smiles = request["smiles"]
        if not isinstance(smiles, list) or not smiles or any(not isinstance(s, str) or not s for s in smiles):
            raise ValueError("smiles must be a nonempty list of strings")
        values = method.predict(smiles=smiles, ckpt_dir=run_value(config, "ckpt_dir"),
                                seed=seed, config=config)
        payload = {"predictions": predictions_vector(values, len(smiles))}
        path = Path(run_value(config, "predictions_file"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, allow_nan=False) + "\n")
    else:
        raise ValueError("unknown phase")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "train", "predict"))
    parser.add_argument("--config", type=Path, default=APP_DIR / "config.yaml")
    args = parser.parse_args()
    execute(args.phase, load_config(args.config))


if __name__ == "__main__":
    main()

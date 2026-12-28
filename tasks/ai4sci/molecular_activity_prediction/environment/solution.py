"""Mean-target starter. Replace these functions with your method."""
import csv
import json
import math
from pathlib import Path


def prepare(train_csv, out_dir, seed, config):
    # This baseline needs no preprocessing.
    Path(out_dir).mkdir(parents=True, exist_ok=True)


def train(train_csv, prepared_dir, out_dir, wall_sec, seed, config):
    with Path(train_csv).open(newline="") as stream:
        targets = [float(row["target"]) for row in csv.DictReader(stream)]
    if not targets or not all(math.isfinite(value) for value in targets):
        raise ValueError("training targets must be nonempty and finite")
    model = {"mean": math.fsum(targets) / len(targets)}
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "model.json").write_text(json.dumps(model, allow_nan=False) + "\n")


def predict(smiles, ckpt_dir, seed, config):
    model = json.loads((Path(ckpt_dir) / "model.json").read_text())
    return [model["mean"]] * len(smiles)

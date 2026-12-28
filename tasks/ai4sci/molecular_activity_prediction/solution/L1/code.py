"""Train-only molecular regressors with fixed configurations and final artifacts."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import time

import numpy as np

from features import (load_state, prepare_data, raw_features, transform_x,
                      unscale_y, validate_prepared)

PROTOCOL = "blind_train_final_v1"


def prepare(train_csv, out_dir, seed, config) -> None:
    prepare_data(train_csv, out_dir, config)


def _torch_model(input_dim, config):
    from torch import nn
    hidden = config.get("hidden_dims", [200, 300, 500, 500, 300, 200])
    dropout = float(config.get("dropout", 0))
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(input_dim, int(width)), nn.ReLU()))
        if dropout:
            layers.append(nn.Dropout(dropout))
        input_dim = int(width)
    layers.append(nn.Linear(input_dim, 1))
    return nn.Sequential(*layers)


def _device(torch, config):
    name = config.get("train", {}).get("device", "cpu")
    if name not in {"cpu", "cuda", "cuda:0"}:
        raise ValueError("select cpu or one local CUDA device")
    if name != "cpu":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("exactly one visible GPU is required")
        name = "cuda:0"
    return torch.device(name)


def _fit_mlp(arrays, out, config, seed, wall_sec):
    import torch
    started = time.monotonic()
    cfg = config.get("train", {})
    if cfg.get("early_stopping", False) or cfg.get("data_parallel", False):
        raise ValueError("fixed final-checkpoint training uses no early stopping or data parallelism")
    torch.set_num_threads(max(1, int(cfg.get("threads", 4))))
    torch.manual_seed(seed)
    device = _device(torch, config)
    model = _torch_model(arrays["train_x"].shape[1], config.get("model", {})).to(device)
    initial = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    x = torch.tensor(arrays["train_x"], dtype=torch.float32, device=device)
    y = torch.tensor(arrays["train_y"], dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg.get("learning_rate", 0.0002)),
                                 weight_decay=float(cfg.get("weight_decay", 0)))
    epochs, batch = int(cfg.get("epochs", 100)), int(cfg.get("batch_size", 100))
    if epochs < 1 or batch < 1:
        raise ValueError("positive epoch and batch counts required")
    history, steps = [], 0
    allowance = wall_sec - min(10.0, wall_sec * 0.1)
    model.train()
    for epoch in range(epochs):
        order = torch.randperm(len(x), device=device) if cfg.get("shuffle", True) else torch.arange(len(x), device=device)
        loss_sum = 0.0
        for ids in order.split(batch):
            if time.monotonic() - started >= allowance:
                raise TimeoutError("budget ended before the declared final epoch")
            prediction = model(x[ids]).squeeze(1)
            loss = torch.mean((prediction - y[ids]) ** 2)
            if not bool(torch.isfinite(loss)):
                raise ValueError("non-finite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach().cpu()) * len(ids)
            steps += 1
        history.append({"epoch": epoch + 1, "train_mse_scaled": loss_sum / len(x), "steps": steps})
    final = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    if not all(bool(torch.isfinite(value).all()) for value in final.values()):
        raise ValueError("non-finite final weights")
    # Only the final endpoint is exported. Initialization is retained for scratch auditing.
    torch.save(initial, out / "initial_weights.pt")
    torch.save(final, out / "weights.pt")
    torch.save(optimizer.state_dict(), out / "optimizer.pt")
    (out / "history.json").write_text(json.dumps(history, allow_nan=False) + "\n")
    return {"final_epoch": epochs, "epochs_completed": len(history), "steps": steps,
            "device": str(device), "output_heads": 1, "selection": "final_checkpoint",
            "from_scratch": True, "warm_start": False}


def train(train_csv, prepared_dir, out_dir, wall_sec, seed, config) -> None:
    started = time.monotonic()
    manifest = validate_prepared(prepared_dir, train_csv, config)
    arrays = load_state(Path(prepared_dir) / "prepared.npz")
    if set(arrays) != {"train_x", "train_y", "raw_train_y"}:
        raise ValueError("unexpected prepared arrays")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("training requires a fresh empty model directory")
    cfg = config.get("model", {})
    kind = cfg.get("kind", "mean")
    details = {"selection": "fixed_configuration_final_fit", "from_scratch": True,
               "warm_start": False, "training_observations": len(arrays["train_y"])}
    if kind == "mean":
        details["mean"] = float(np.mean(arrays["raw_train_y"]))
    elif kind in {"rf", "extra_trees"}:
        import joblib
        from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
        constructor = RandomForestRegressor if kind == "rf" else ExtraTreesRegressor
        estimator = constructor(n_estimators=int(cfg.get("n_estimators", 100)),
                                max_features=cfg.get("max_features", 1.0),
                                min_samples_leaf=int(cfg.get("min_samples_leaf", 1)),
                                bootstrap=bool(cfg.get("bootstrap", kind == "rf")),
                                random_state=seed,
                                n_jobs=int(config.get("train", {}).get("threads", 4)),
                                warm_start=False)
        estimator.fit(arrays["train_x"], arrays["train_y"])
        joblib.dump(estimator, out / "estimator.joblib")
        details.update(trees_completed=len(estimator.estimators_), fitting_device="cpu")
    elif kind == "mlp":
        details.update(_fit_mlp(arrays, out, config, seed, wall_sec - (time.monotonic() - started)))
    else:
        raise ValueError("unknown model kind")
    for name in ("feature_manifest.json", "preprocessor.npz"):
        shutil.copy2(Path(prepared_dir) / name, out / name)
    elapsed = time.monotonic() - started
    if elapsed > wall_sec:
        raise TimeoutError("training wall exceeded")
    meta = {"schema_version": 2, "protocol": PROTOCOL, "kind": kind, "seed": seed,
            "dimension": manifest["dimension"], "train_sha256": manifest["train_sha256"],
            "model_config": cfg, "train_seconds": elapsed, "details": details,
            "development_observations": 0, "source_features": False}
    (out / "model.json").write_text(json.dumps(meta, sort_keys=True, indent=2, allow_nan=False) + "\n")


def predict(smiles, ckpt_dir, seed, config):
    root = Path(ckpt_dir)
    meta = json.loads((root / "model.json").read_text())
    if meta.get("protocol") != PROTOCOL:
        raise ValueError("checkpoint belongs to another data protocol")
    if meta["kind"] == "mean":
        return [float(meta["details"]["mean"])] * len(smiles)
    state = load_state(root / "preprocessor.npz")
    spec = json.loads((root / "feature_manifest.json").read_text())["recipe"]
    x = transform_x(raw_features(smiles, spec), state, spec)
    if meta["kind"] == "mlp":
        import torch
        torch.set_num_threads(max(1, int(config.get("train", {}).get("threads", 4))))
        # Native CPU inference reads the same final weights; no optimization.
        model = _torch_model(meta["dimension"], meta["model_config"])
        model.load_state_dict(torch.load(root / "weights.pt", map_location="cpu", weights_only=True))
        model.eval()
        batch = max(1, int(config.get("predict", {}).get("batch_size", 256)))
        parts = []
        with torch.no_grad():
            for start in range(0, len(x), batch):
                parts.extend(model(torch.tensor(x[start:start + batch], dtype=torch.float32)).squeeze(1).tolist())
        result = np.asarray(parts)
    else:
        import joblib
        result = joblib.load(root / "estimator.joblib").predict(x)
    return unscale_y(result, state).reshape(-1).tolist()

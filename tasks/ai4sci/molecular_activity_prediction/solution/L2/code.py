"""All issued rows, scratch initialization, fixed final artifacts, no dev inputs."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import features

PROTOCOL = "blind_train_final_v1"
NEURAL = {"mamba", "transma_scratch"}


def validate_config(config):
    if config["model"]["kind"] not in NEURAL | {"kan", "xgb"}:
        raise ValueError("unknown candidate")
    if config["train"]["checkpoint"] != "final" or config["train"]["observation_weighting"] != "uniform":
        raise ValueError("only the final artifact and uniform training rows are allowed")


def prepare(train_csv, out_dir, seed, config):
    validate_config(config)
    features.prepare_data(train_csv, out_dir, config)


def _fit_neural(arrays, prepared, out, seed, config, deadline):
    import torch
    import models
    import geometry
    cfg, kind = config["train"], config["model"]["kind"]
    torch.set_num_threads(int(cfg["threads"]))
    torch.manual_seed(seed)
    device = cfg["device"]
    if device == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("a GPU fit must see exactly one GPU")
        device = "cuda:0"
    elif device != "cpu":
        raise ValueError("invalid training device")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    vocabulary = json.loads((prepared / "vocabulary.json").read_text())
    smiles = json.loads((prepared / "structures.json").read_text())
    geometries = geometry.load_geometries(prepared / "geometry.npz") if kind == "transma_scratch" else None
    model = models.MolecularRegressor(arrays["train_x"].shape[1], config["model"], len(vocabulary))
    initial = models.cpu_state(model)
    model.to(device)
    store = models.make_store(smiles, vocabulary, geometries, device)
    y = torch.as_tensor(arrays["train_y"], device=device, dtype=torch.float32)
    batch_size, epochs = int(cfg["batch_size"]), int(cfg["epochs"])
    # A frozen, label-free memory rule: no dropped/truncated molecules and no
    # out-of-memory retry with a different model. The same full table determines
    # one fixed effective batch size for every seed of this variant.
    batch_size = min(batch_size, max(1, int(cfg["max_batch_token_cells"]) // int(store["lengths_cpu"].max())))
    if kind == "transma_scratch":
        batch_size = min(batch_size, max(1, int(cfg["max_batch_pair_cells"]) // int(store["atoms_cpu"].max()) ** 2))
    effective_lr = cfg["learning_rate"] * batch_size / cfg["batch_size"]
    per_epoch = math.ceil(len(y) / batch_size)
    total_steps, warmup = epochs * per_epoch, int(epochs * per_epoch * cfg["warmup_ratio"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], betas=tuple(cfg["betas"]),
        eps=cfg["epsilon"], weight_decay=cfg["weight_decay"], foreach=False)
    rng = np.random.default_rng(seed ^ 0x46524F4E)
    started = time.monotonic()
    history, steps, completed_epochs = [], 0, 0
    endpoint = "fixed_final_epoch"
    stop = False
    for epoch in range(epochs):
        order = rng.permutation(len(y))
        model.train()
        loss_sum, seen, alignment_sum = 0., 0, 0.
        for begin in range(0, len(y), batch_size):
            if time.monotonic() >= deadline:
                endpoint, stop = "predeclared_wall_time_final_update", True
                break
            indices = order[begin:begin + batch_size]
            batch = models.make_batch(store, indices)
            factor = min((steps + 1) / max(1, warmup), (total_steps - steps) / max(1, total_steps - warmup))
            lr = float(effective_lr) * factor
            for group in optimizer.param_groups:
                group["lr"] = lr
            if kind == "transma_scratch":
                prediction, seq, geo = model(None, batch, auxiliary=True)
                align = models.alignment_loss(seq, geo, batch["identity"], cfg["alignment_margin"])
            else:
                prediction, align = model(None, batch), y.new_tensor(0.)
            target = y[torch.as_tensor(indices, device=device)]
            mse = (prediction - target).square().mean()
            loss = mse + float(cfg.get("alignment_weight", 0.)) * align
            if not bool(torch.isfinite(loss)):
                raise ValueError("nonfinite training objective")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            seen += len(indices)
            loss_sum += float(mse.detach()) * len(indices)
            alignment_sum += float(align.detach()) * len(indices)
            if steps % int(cfg["log_every_steps"]) == 0:
                print(json.dumps({"phase": "train", "epoch": epoch + 1, "epochs": epochs, "steps": steps,
                    "training_seconds": time.monotonic() - started, "train_mse_scaled": loss_sum / seen,
                    "gradient_norm": float(norm), "learning_rate": lr}), flush=True)
        if seen:
            history.append({"epoch": epoch + 1, "complete": seen == len(y), "observations": seen, "steps": steps,
                "train_mse_scaled": loss_sum / seen, "alignment_loss": alignment_sum / seen,
                "learning_rate": lr, "training_seconds": time.monotonic() - started})
            if seen == len(y):
                completed_epochs += 1
        if stop:
            break
    if completed_epochs < 1:
        raise TimeoutError("budget did not permit even one complete pass over the public training rows")
    optimization_seconds = time.monotonic() - started
    final = models.cpu_state(model)
    if not all(bool(torch.isfinite(v).all()) for v in final.values()):
        raise ValueError("nonfinite final tensor")
    model.eval()
    indices = np.linspace(0, len(y) - 1, min(32, len(y)), dtype=int)
    with torch.no_grad():
        probe = []
        for begin in range(0, len(indices), batch_size):
            probe.extend(model(None, models.make_batch(store, indices[begin:begin + batch_size])).cpu().tolist())
    torch.save(initial, out / "initial_weights.pt")
    torch.save(final, out / "weights.pt")
    torch.save(optimizer.state_dict(), out / "optimizer.pt")
    (out / "history.json").write_text(json.dumps(history, allow_nan=False) + "\n")
    (out / "final_probe.json").write_text(json.dumps({"indices": indices.tolist(), "scaled_predictions": probe}) + "\n")
    return {"final_epoch": len(history), "epochs_completed": completed_epochs, "steps": steps,
        "maximum_steps": total_steps, "endpoint": endpoint, "training_seconds": time.monotonic() - started,
        "optimization_seconds": optimization_seconds, "optimization_time_limit_seconds": deadline - started,
        "parameters": sum(p.numel() for p in model.parameters()), "vocabulary_size": len(vocabulary),
        "effective_batch_size": batch_size, "effective_maximum_learning_rate": effective_lr,
        "initial_parameters_sha256": models.state_digest(initial), "final_parameters_sha256": models.state_digest(final),
        "device": device, "output_heads": 1, "selection": "final_checkpoint"}


def _fit_kan(arrays, out, seed, config, deadline):
    import torch
    import models
    cfg = config["train"]
    torch.set_num_threads(int(cfg["threads"]))
    torch.manual_seed(seed)
    model = models.MolecularRegressor(arrays["train_x"].shape[1], config["model"])
    initial = models.cpu_state(model)
    x, y = torch.tensor(arrays["train_x"], dtype=torch.float64), torch.tensor(arrays["train_y"], dtype=torch.float64)
    history, closures, steps = [], 0, 0
    started = time.monotonic()
    for stage, count in enumerate(cfg["stage_steps"]):
        optimizer = torch.optim.LBFGS(model.parameters(), lr=cfg["learning_rate"], max_iter=cfg["lbfgs_max_iter"],
            history_size=cfg["lbfgs_history_size"], tolerance_grad=cfg["tolerance_grad"],
            tolerance_change=cfg["tolerance_change"], line_search_fn="strong_wolfe")
        penalty = cfg["regularization"] if stage == 0 else 0.
        for local_step in range(count):
            def closure():
                nonlocal closures
                if time.monotonic() >= deadline:
                    raise TimeoutError("KAN fixed 20+15 stages did not finish in the fit budget")
                optimizer.zero_grad(set_to_none=True)
                objective = (model(x) - y).square().mean() + penalty * model.regularization(cfg["entropy_weight"])
                if not bool(torch.isfinite(objective)):
                    raise ValueError("nonfinite KAN objective")
                objective.backward()
                closures += 1
                return objective
            optimizer.step(closure)
            steps += 1
            with torch.no_grad():
                mse = float((model(x) - y).square().mean())
            opt_state = next(iter(optimizer.state.values()))
            item = {"phase": "train", "stage": stage + 1, "local_step": local_step + 1, "steps": steps,
                "train_mse_scaled": mse, "closure_evaluations": closures, "lbfgs_iterations": opt_state["n_iter"],
                "lbfgs_function_evaluations": opt_state["func_evals"], "training_seconds": time.monotonic() - started}
            history.append(item)
            print(json.dumps(item), flush=True)
        torch.save(optimizer.state_dict(), out / ("optimizer_stage1.pt" if stage == 0 else "optimizer.pt"))
    final = models.cpu_state(model)
    model.eval()
    indices = np.linspace(0, len(y) - 1, min(32, len(y)), dtype=int)
    with torch.no_grad():
        probe = model(x[indices]).tolist()
    torch.save(initial, out / "initial_weights.pt")
    torch.save(final, out / "weights.pt")
    (out / "history.json").write_text(json.dumps(history, allow_nan=False) + "\n")
    (out / "final_probe.json").write_text(json.dumps({"indices": indices.tolist(), "scaled_predictions": probe}) + "\n")
    return {"steps": steps, "stage_steps": cfg["stage_steps"], "closure_evaluations": closures,
        "endpoint": "fixed_final_lbfgs_stage", "training_seconds": time.monotonic() - started,
        "parameters": sum(p.numel() for p in model.parameters()), "device": "cpu", "dtype": "float64",
        "initial_parameters_sha256": models.state_digest(initial), "final_parameters_sha256": models.state_digest(final),
        "output_heads": 1, "selection": "final_checkpoint", "pruning": False, "symbolic_search": False}


def train(train_csv, prepared_dir, out_dir, wall_sec, seed, config):
    started = time.monotonic()
    validate_config(config)
    prepared = Path(prepared_dir)
    manifest = features.validate_prepared(prepared, train_csv, config)
    arrays = features.load_state(prepared / "prepared.npz")
    if set(arrays) != {"train_x", "train_y", "raw_train_y"}:
        raise ValueError("unexpected prepared inputs")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    kind = config["model"]["kind"]
    deadline = started + wall_sec - float(config["train"]["export_reserve_seconds"])
    details = {"from_scratch": True, "warm_start": False, "training_observations": len(arrays["train_y"])}
    if kind in NEURAL:
        details.update(_fit_neural(arrays, prepared, out, seed, config, deadline))
    elif kind == "kan":
        details.update(_fit_kan(arrays, out, seed, config, deadline))
    else:
        import xgboost as xgb
        params = {k: v for k, v in config["model"].items() if k != "kind"}
        estimator = xgb.XGBRegressor(**params, random_state=seed, n_jobs=config["train"]["threads"],
                                    device="cpu", tree_method="hist")
        estimator.fit(arrays["train_x"], arrays["train_y"])
        estimator.save_model(out / "booster.ubj")
        (out / "booster_config.json").write_text(estimator.get_booster().save_config() + "\n")
        indices = np.linspace(0, len(arrays["train_y"]) - 1, min(32, len(arrays["train_y"])), dtype=int)
        probe = estimator.predict(arrays["train_x"][indices]).tolist()
        (out / "final_probe.json").write_text(json.dumps({"indices": indices.tolist(), "scaled_predictions": probe}) + "\n")
        details.update(trees=estimator.get_booster().num_boosted_rounds(), endpoint="fixed_500th_booster",
                       xgboost=xgb.__version__, device="cpu", selection="final_booster", output_heads=1)
    for name in ["preprocessor.npz", "feature_manifest.json"] + (["vocabulary.json"] if kind in NEURAL else []):
        shutil.copyfile(prepared / name, out / name)
    meta = {"protocol": PROTOCOL, "kind": kind, "seed": seed, "dimension": arrays["train_x"].shape[1],
        "model_config": config["model"], "train_config": config["train"], "train_sha256": manifest["train_sha256"],
        "source_features": False, "development_observations": 0, "training_observations": len(arrays["train_y"]),
        "details": details, "geometry_summary": manifest.get("geometry_summary"), "seconds": time.monotonic() - started}
    (out / "model.json").write_text(json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n")


def predict(smiles, ckpt_dir, seed, config):
    validate_config(config)
    root = Path(ckpt_dir)
    meta = json.loads((root / "model.json").read_text())
    manifest = json.loads((root / "feature_manifest.json").read_text())
    # The caller's seed controls prediction randomness, not checkpoint identity.
    # loop_test deliberately uses a seed distinct from the saved training seed.
    if type(meta.get("seed")) is not int or meta["model_config"] != config["model"] or manifest["recipe"] != features.recipe(config):
        raise ValueError("prediction configuration differs from the final fitted artifact")
    state = features.load_state(root / "preprocessor.npz")
    canonical = [features.canonicalize(s) for s in smiles]
    x = features.transform_x(features.raw_features(canonical, manifest["recipe"]), state, manifest["recipe"])
    kind = meta["kind"]
    if kind == "xgb":
        import xgboost as xgb
        estimator = xgb.XGBRegressor(n_jobs=config["train"]["threads"], device="cpu")
        estimator.load_model(root / "booster.ubj")
        prediction = estimator.predict(x)
    else:
        import torch
        import models
        import geometry
        torch.set_num_threads(int(config["train"]["threads"]))
        vocab = json.loads((root / "vocabulary.json").read_text()) if kind in NEURAL else []
        model = models.MolecularRegressor(meta["dimension"], meta["model_config"], len(vocab))
        model.load_state_dict(torch.load(root / "weights.pt", map_location="cpu", weights_only=True))
        model.eval()
        parts, cache = [], {}
        size = int(config["predict"]["batch_size"])
        with torch.no_grad():
            for begin in range(0, len(smiles), size):
                current = canonical[begin:begin + size]
                geometries = None
                if kind == "transma_scratch":
                    for s in current:
                        if s not in cache:
                            cache[s] = geometry.molecule_geometry(s, config["geometry"])
                    geometries = [cache[s] for s in current]
                store = models.make_store(current, vocab, geometries, "cpu") if kind in NEURAL else None
                batch = models.make_batch(store, np.arange(len(current)))
                values = torch.tensor(x[begin:begin + size], dtype=torch.float64 if kind == "kan" else torch.float32)
                parts.extend(model(values, batch).tolist())
        prediction = np.asarray(parts)
    return features.unscale_y(prediction, state).reshape(-1).tolist()

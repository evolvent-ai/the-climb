"""Molecular features and preprocessing fitted only on the issued training table."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors


def file_hash(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path) -> list[dict]:
    with Path(path).open() as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or []) != {"sample_id", "smiles", "target"}:
            raise ValueError("expected sample_id, smiles and target only")
        rows = list(reader)
    if not rows or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("empty data or duplicate identifiers")
    if any(not row["sample_id"] or not row["smiles"] for row in rows):
        raise ValueError("empty sample identifier or molecule")
    if not np.isfinite([float(row["target"]) for row in rows]).all():
        raise ValueError("non-finite training target")
    return rows


def recipe(config: dict) -> dict:
    cfg = config.get("features", {})
    representation = cfg.get("representation", "morgan_expert")
    if representation not in {"morgan", "expert", "morgan_expert"}:
        raise ValueError("unknown representation")
    available = json.loads((Path(__file__).parent / "descriptor_names.json").read_text())
    names = cfg.get("descriptor_names", available)
    if not isinstance(names, list) or len(names) != len(set(names)):
        raise ValueError("descriptor names must be a unique list")
    if set(names) - dict(Descriptors.descList).keys():
        raise ValueError("descriptor unavailable in this RDKit version")
    radius, size = int(cfg.get("radius", 2)), int(cfg.get("size", 2048))
    if not 0 <= radius <= 2048 or not 1 <= size <= 65536:
        raise ValueError("invalid fingerprint parameters")
    scale = cfg.get("scale", "minmax")
    if scale not in {"minmax", "none"}:
        raise ValueError("unknown feature scaling")
    flags = {name: cfg.get(name, False) for name in ("drop_constant", "clip_to_train_range", "netlsd")}
    if any(not isinstance(value, bool) for value in flags.values()):
        raise ValueError("feature flags must be booleans")
    atom_order = cfg.get("atom_order", "input")
    if atom_order not in {"input", "deepchem"}:
        raise ValueError("unknown atom ordering")
    return {"version": 6, "data_protocol": "blind_train_final_v1", "rdkit": rdBase.rdkitVersion,
            "representation": representation, "radius": radius, "size": size,
            "chiral": bool(cfg.get("chiral", True)), "counts": bool(cfg.get("counts", True)),
            "descriptor_names": names if "expert" in representation else [],
            "ipc_avg": True, "imputation": "train_median_zero_if_all_missing",
            "scale": scale, "atom_order": atom_order, "target_scale": "train_zscore",
            "netlsd_descriptor": "cosine", "netlsd_topology": "original", **flags}


def raw_features(smiles: list[str], spec: dict, *, spectral_device="cpu", verify_spectral=False) -> np.ndarray:
    if rdBase.rdkitVersion != spec["rdkit"]:
        raise ValueError("RDKit differs from checkpoint feature recipe")
    functions = dict(Descriptors.descList)
    morgan = rdFingerprintGenerator.GetMorganGenerator(
        radius=spec["radius"], fpSize=spec["size"], includeChirality=spec["chiral"])
    output = []
    for smiles_value in smiles:
        molecule = Chem.MolFromSmiles(smiles_value)
        if molecule is None:
            raise ValueError("invalid molecule")
        if spec["atom_order"] == "deepchem":
            molecule = Chem.RenumberAtoms(molecule, Chem.CanonicalRankAtoms(molecule))
        parts = []
        if "morgan" in spec["representation"]:
            if spec["atom_order"] == "deepchem":
                factory = rdMolDescriptors.GetHashedMorganFingerprint if spec["counts"] else rdMolDescriptors.GetMorganFingerprintAsBitVect
                fingerprint = factory(molecule, spec["radius"], nBits=spec["size"], useChirality=spec["chiral"])
                values = np.zeros(spec["size"], dtype=np.float64)
                DataStructs.ConvertToNumpyArray(fingerprint, values)
            else:
                values = morgan.GetCountFingerprintAsNumPy(molecule) if spec["counts"] else morgan.GetFingerprintAsNumPy(molecule)
            parts.append(values.astype(np.float64))
        if "expert" in spec["representation"]:
            values = []
            for name in spec["descriptor_names"]:
                try:
                    value = functions[name](molecule, avg=True) if name == "Ipc" else functions[name](molecule)
                    values.append(float(value) if np.isfinite(value) else np.nan)
                except (ValueError, RuntimeError, OverflowError, ZeroDivisionError):
                    values.append(np.nan)
            parts.append(np.asarray(values, dtype=np.float64))
        output.append(np.concatenate(parts))
    dimension = (spec["size"] if "morgan" in spec["representation"] else 0) + len(spec["descriptor_names"])
    numeric = np.stack(output) if output else np.empty((0, dimension), dtype=np.float64)
    if spec["netlsd"]:
        import netlsd_features as spectral
        graphs = spectral.graphs_from_smiles(smiles, "original")
        if spectral_device == "cuda:0":
            import torch
            if torch.cuda.device_count() != 1:
                raise ValueError("spectral preparation requires exactly one visible GPU")
            added = spectral.torch_descriptors(graphs, "cosine", device="cuda:0")
            if verify_spectral and not np.array_equal(added, spectral.numpy_descriptors(graphs, "cosine")):
                raise ValueError("GPU and CPU rounded spectral features differ")
        elif spectral_device == "cpu":
            added = spectral.numpy_descriptors(graphs, "cosine")
        else:
            raise ValueError("unsupported spectral device")
        numeric = np.column_stack((numeric, added))
    return numeric


def fit_preprocessor(x: np.ndarray, y: np.ndarray, spec: dict) -> dict:
    median = np.array([np.median(column[np.isfinite(column)]) if np.isfinite(column).any() else 0.0 for column in x.T])
    clean = np.where(np.isfinite(x), x, median)
    minimum, maximum = clean.min(axis=0), clean.max(axis=0)
    span = maximum - minimum
    variable = span > 0
    if spec["drop_constant"] and not variable.any():
        raise ValueError("all training features are constant")
    span[~variable] = 1.0
    state = {"median": median, "minimum": minimum, "maximum": maximum, "span": span,
             "variable": variable, "y_mean": np.asarray(y.mean()), "y_std": np.asarray(y.std(ddof=0) or 1.0)}
    if spec["atom_order"] == "deepchem":
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler(feature_range=(-1, 1)).fit(clean)
        state.update(x_scale=scaler.scale_, x_offset=scaler.min_)
    return state


def transform_x(x: np.ndarray, state: dict, spec: dict) -> np.ndarray:
    clean = np.where(np.isfinite(x), x, state["median"])
    if spec["clip_to_train_range"]:
        clean = np.clip(clean, state["minimum"], state["maximum"])
    if spec["scale"] == "minmax":
        clean = clean * state["x_scale"] + state["x_offset"] if "x_scale" in state else 2 * (clean - state["minimum"]) / state["span"] - 1
        if spec["clip_to_train_range"]:
            clean = np.clip(clean, -1, 1)
    if spec["drop_constant"]:
        clean = clean[:, state["variable"]]
    if not np.isfinite(clean).all():
        raise ValueError("non-finite transformed features")
    return clean


def scale_y(y, state: dict):
    return (np.asarray(y) - state["y_mean"]) / state["y_std"]


def unscale_y(y, state: dict):
    return np.asarray(y) * state["y_std"] + state["y_mean"]


def load_state(path) -> dict:
    with np.load(path, allow_pickle=False) as contents:
        return {key: contents[key].copy() for key in contents.files}


def prepare_data(train_csv, out_dir, config) -> None:
    started = time.monotonic()
    spec = recipe(config)
    wanted = {"recipe": spec, "train_sha256": file_hash(train_csv)}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("prepare requires a fresh output directory")
    rows = read_rows(train_csv)
    device = str(config.get("train", {}).get("device", "cpu"))
    spectral_device = "cuda:0" if device in {"cuda", "cuda:0"} else "cpu"
    raw = raw_features([row["smiles"] for row in rows], spec,
                       spectral_device=spectral_device, verify_spectral=True)
    targets = np.asarray([float(row["target"]) for row in rows])
    state = fit_preprocessor(raw, targets, spec)
    features = transform_x(raw, state, spec)
    np.savez_compressed(out / "preprocessor.npz", **state)
    np.savez_compressed(out / "prepared.npz", train_x=features, train_y=scale_y(targets, state), raw_train_y=targets)
    wanted.update(files={name: file_hash(out / name) for name in ("preprocessor.npz", "prepared.npz")},
                  dimension=features.shape[1], training_observations=len(rows),
                  prepare_seconds=time.monotonic() - started, source_features=False, development_observations=0)
    (out / "feature_manifest.json").write_text(json.dumps(wanted, sort_keys=True, indent=2, allow_nan=False) + "\n")


def validate_prepared(prepared_dir, train_csv, config) -> dict:
    root = Path(prepared_dir)
    manifest = json.loads((root / "feature_manifest.json").read_text())
    if manifest.get("recipe") != recipe(config) or manifest.get("train_sha256") != file_hash(train_csv):
        raise ValueError("stale feature cache")
    for name in ("prepared.npz", "preprocessor.npz"):
        if file_hash(root / name) != manifest["files"][name]:
            raise ValueError("feature cache checksum mismatch")
    return manifest

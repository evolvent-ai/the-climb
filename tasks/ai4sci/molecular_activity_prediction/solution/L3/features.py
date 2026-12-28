"""Structure-only feature fusions; population statistics use training rows only."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from threadpoolctl import threadpool_limits

import base_features
import netlsd_features as spectral

read_rows = base_features.read_rows
file_hash = base_features.file_hash
load_state = base_features.load_state
unscale_y = base_features.unscale_y
FOUR = ["MolWt", "NumRotatableBonds", "TPSA", "MolLogP"]
EXPERT = json.loads((Path(__file__).parent / "descriptor_names.json").read_text())
VIEWS = {
    "compact": ["local", "four", "cosine"],
    "l3": ["global", "expert", "cosine"],
    "dual": ["local", "global", "expert", "cosine"],
    "multiradius": ["radius1", "radius2", "radius3", "expert", "cosine"],
    "paths": ["local", "atom_pair", "torsion", "expert", "cosine"],
    "weighted": ["local", "global", "expert", "cosine", "weighted_spectrum"],
    "typed": ["local", "expert", "cosine", "typed_diffusion"],
    "dual_typed": ["local", "global", "expert", "cosine", "typed_diffusion"],
}
DIMS = {"local": 2048, "global": 2048, "four": 4, "expert": len(EXPERT),
        "cosine": 250, "weighted_spectrum": 256, "typed_diffusion": 288,
        "radius1": 1024, "radius2": 1024, "radius3": 1024,
        "atom_pair": 1024, "torsion": 1024}


def recipe(config):
    cfg = config["features"]
    if cfg["view"] not in VIEWS or cfg["scale"] not in {"none", "signed_log_standard"}:
        raise ValueError("unknown frozen feature recipe")
    return {"version": 1, "view": cfg["view"], "scale": cfg["scale"], "rdkit": rdBase.rdkitVersion,
            "blocks": VIEWS[cfg["view"]], "expert_names": EXPERT, "imputation": "train_median",
            "local": "Morgan_radius2_2048_binary_nonchiral", "global": "L3_Morgan_radius1024_2048_counts_chiral",
            "multiradius": "Morgan_radius1_2_3_each1024_counts_chiral", "paths": "hashed_atom_pair_and_topological_torsion_each1024_counts_chiral",
            "cosine": spectral.RECIPE, "weighted": "bond_order_normalized_Laplacian_128_heat_128_cosine_normalized_trace",
            "typed": "unweighted_heat_diagonal_32_log_times_-2_to_2_times_C_N_O_S_P_halogen_aromatic_positive_negative_masks_divided_by_all_atoms",
            "rounding": "spectral_nearest_even_6_decimals", "source_features": False,
            "neural_scaling": "sign_log1p_train_mean_std_floor1e-3_clip8", "target_scale": "train_zscore"}


def layout(spec):
    blocks, offset = [], 0
    for name in spec["blocks"]:
        blocks.append({"name": name, "start": offset, "stop": offset + DIMS[name]})
        offset += DIMS[name]
    return blocks


def laplacian(adjacency):
    degree = adjacency.sum(axis=1)
    inverse = np.divide(1., np.sqrt(degree), out=np.zeros_like(degree), where=degree > 0)
    return inverse[:, None] * (np.diag(degree) - adjacency) * inverse[None, :]


def chemical_spectrum(mol, weighted=False):
    n = mol.GetNumAtoms()
    adjacency = np.zeros((n, n), dtype=np.float64)
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        value = bond.GetBondTypeAsDouble() if weighted else 1.
        if value <= 0:
            raise ValueError("positive molecular bond weights required")
        adjacency[i, j] = adjacency[j, i] = value
    values, vectors = np.linalg.eigh(laplacian(adjacency))
    if values.min() < -1e-9 or values.max() > 2 + 1e-9:
        raise ValueError("invalid normalized molecular spectrum")
    return np.clip(values, 0., 2.), vectors


def spectral_extras(mol, name):
    values, vectors = chemical_spectrum(mol, weighted=name == "weighted_spectrum")
    if name == "weighted_spectrum":
        heat = np.exp(-np.logspace(-2, 2, 128)[:, None] * values).mean(axis=1)
        cosine = np.cos(np.linspace(0, 2*np.pi, 128)[:, None] * values).mean(axis=1)
        answer = np.r_[heat, cosine]
    else:
        masks = np.array([[a.GetAtomicNum() == 6, a.GetAtomicNum() == 7, a.GetAtomicNum() == 8,
                           a.GetAtomicNum() == 16, a.GetAtomicNum() == 15,
                           a.GetAtomicNum() in {9, 17, 35, 53}, a.GetIsAromatic(),
                           a.GetFormalCharge() > 0, a.GetFormalCharge() < 0] for a in mol.GetAtoms()], dtype=float)
        weights = masks.T @ (vectors * vectors) / mol.GetNumAtoms()
        answer = (weights @ np.exp(-values[:, None] * np.logspace(-2, 2, 32))).reshape(-1)
    return np.rint(answer * 1e6) / 1e6


def raw_features(smiles, spec, *, device="cpu", threads=4):
    if rdBase.rdkitVersion != spec["rdkit"]:
        raise ValueError("RDKit differs from frozen recipe")
    names = spec["blocks"]
    unique = list(dict.fromkeys(smiles))
    generators = {
        "local": rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False),
        "global": rdFingerprintGenerator.GetMorganGenerator(radius=1024, fpSize=2048, includeChirality=True),
        "atom_pair": rdFingerprintGenerator.GetAtomPairGenerator(fpSize=1024, includeChirality=True),
        "torsion": rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=1024, includeChirality=True),
        **{f"radius{r}": rdFingerprintGenerator.GetMorganGenerator(radius=r, fpSize=1024, includeChirality=True) for r in [1,2,3]},
    }
    functions = dict(Descriptors.descList)

    def one(text):
        mol = Chem.MolFromSmiles(text)
        if mol is None or not mol.GetNumAtoms():
            raise ValueError("invalid molecular structure")
        parts = {}
        for name in names:
            if name == "cosine":
                continue
            if name in generators:
                gen = generators[name]
                parts[name] = (gen.GetFingerprintAsNumPy(mol) if name == "local" else gen.GetCountFingerprintAsNumPy(mol)).astype(np.float64)
            elif name in {"four", "expert"}:
                values = []
                for desc in FOUR if name == "four" else EXPERT:
                    try:
                        v = functions[desc](mol, avg=True) if desc == "Ipc" else functions[desc](mol)
                        values.append(float(v) if np.isfinite(v) else np.nan)
                    except (ValueError, RuntimeError, OverflowError, ZeroDivisionError):
                        values.append(np.nan)
                parts[name] = np.asarray(values)
            else:
                parts[name] = spectral_extras(mol, name)
        return parts

    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=threads) as pool:
        records = list(pool.map(one, unique))
        if "cosine" in names:
            graphs = list(pool.map(lambda s: spectral.graph_from_molecule(Chem.MolFromSmiles(s), "original"), unique))
            if device == "cuda":
                import torch
                if torch.cuda.device_count() != 1:
                    raise ValueError("exactly one visible GPU required")
                cosine = spectral.torch_descriptors(graphs, "cosine", device="cuda:0")
            elif device == "cpu":
                cosine = spectral.numpy_descriptors(graphs, "cosine")
            else:
                raise ValueError("unknown feature device")
            for record, values in zip(records, cosine):
                record["cosine"] = values
    mapping = {s: np.concatenate([record[name] for name in names]) for s, record in zip(unique, records)}
    dimension = sum(DIMS[name] for name in names)
    return np.stack([mapping[s] for s in smiles]) if smiles else np.empty((0, dimension))


def fit_preprocessor(x, y, spec):
    median = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0. for c in x.T])
    clean = np.where(np.isfinite(x), x, median)
    numerical = np.sign(clean) * np.log1p(np.abs(clean))
    return {"median": median, "mean": numerical.mean(axis=0), "scale": np.maximum(numerical.std(axis=0), 1e-3),
            "y_mean": np.asarray(y.mean()), "y_std": np.asarray(y.std() or 1.)}


def transform_x(x, state, spec):
    answer = np.where(np.isfinite(x), x, state["median"])
    if spec["scale"] == "signed_log_standard":
        answer = np.clip((np.sign(answer)*np.log1p(np.abs(answer))-state["mean"])/state["scale"], -8., 8.)
    if not np.isfinite(answer).all():
        raise ValueError("nonfinite model features")
    return answer.astype(np.float32)


def prepare_data(train_csv, out_dir, config):
    started = time.monotonic()
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("fresh feature directory required")
    rows = read_rows(train_csv); spec = recipe(config)
    raw = raw_features([r["smiles"] for r in rows], spec, device=config["train"]["device"], threads=config["train"]["threads"])
    y = np.asarray([float(r["target"]) for r in rows])
    state = fit_preprocessor(raw, y, spec)
    x = transform_x(raw, state, spec)
    np.savez_compressed(out/"prepared.npz", train_x=x, train_y=(y-state["y_mean"])/state["y_std"], raw_train_y=y)
    np.savez_compressed(out/"preprocessor.npz", **state)
    meta = {"recipe": spec, "blocks": layout(spec), "train_sha256": file_hash(train_csv), "training_observations": len(y),
            "dimension": x.shape[1], "source_features": False, "development_observations": 0,
            "prepare_seconds": time.monotonic()-started, "files": {n:file_hash(out/n) for n in ["prepared.npz","preprocessor.npz"]}}
    (out/"feature_manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True, allow_nan=False)+'\n')


def validate_prepared(prepared_dir, train_csv, config):
    root = Path(prepared_dir); meta = json.loads((root/"feature_manifest.json").read_text())
    if meta["recipe"] != recipe(config) or meta["train_sha256"] != file_hash(train_csv):
        raise ValueError("stale feature recipe or training table")
    if any(file_hash(root/n) != h for n,h in meta["files"].items()):
        raise ValueError("prepared feature artifact changed")
    return meta

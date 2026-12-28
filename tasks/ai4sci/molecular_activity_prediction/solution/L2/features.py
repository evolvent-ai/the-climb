"""Blind, train-only chemistry preprocessing for the frozen frontier panel."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdFingerprintGenerator

TOKEN = re.compile(r"\[[^\]]+\]|Br|Cl|[A-Zbcnops]|%[0-9]{2}|.")
ATOM = re.compile(r"(?:\[[^\]]+\]|Br|Cl|[A-Zbcnops]|\*)\Z")
SPECIAL = ["<pad>", "<unk>", "<bos>", "<eos>"]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    with Path(path).open() as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["sample_id", "smiles", "target"]:
            raise ValueError("training accepts exactly sample_id,smiles,target, in that order")
        rows = list(reader)
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("empty table or duplicate identifiers")
    if any(not r["sample_id"] or not r["smiles"] for r in rows):
        raise ValueError("empty identifier or structure")
    if not np.isfinite([float(r["target"]) for r in rows]).all():
        raise ValueError("nonfinite target")
    return rows


def canonicalize(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("invalid or empty molecule")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def tokenize(canonical):
    tokens = TOKEN.findall(canonical)
    if "".join(tokens) != canonical:
        raise ValueError("SMILES tokenizer lost characters")
    atom_tokens = [i + 1 for i, token in enumerate(tokens) if ATOM.fullmatch(token)]
    mol = Chem.MolFromSmiles(canonical)
    if len(atom_tokens) != mol.GetNumAtoms():
        raise ValueError("atom/token alignment differs from RDKit parsing order")
    return tokens, atom_tokens


def recipe(config):
    kind = config["model"]["kind"]
    return {"schema_version": 1, "kind": kind, "rdkit": rdBase.rdkitVersion,
        "descriptor_names": json.loads((Path(__file__).parent / "descriptor_names.json").read_text()) if kind == "kan" else
            (["MolWt", "NumRotatableBonds", "TPSA", "MolLogP"] if kind == "xgb" else []),
        "canonical_isomeric_smiles": True, "atom_maps_removed": True,
        "target_scale": "train_zscore", "imputation": "train_median_zero_if_all_missing",
        "feature_scale": "train_quantile_uniform" if kind == "kan" else "none",
        "morgan_radius": 2, "morgan_bits": 2048, "morgan_chirality": False, "morgan_counts": False,
        "geometry": config.get("geometry"), "tokenizer": "train_only_lexeme_vocabulary_no_truncation"}


def raw_features(smiles, spec):
    if spec["rdkit"] != rdBase.rdkitVersion:
        raise ValueError("RDKit version differs from frozen recipe")
    functions = dict(Descriptors.descList)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    result, cache = [], {}
    for s in smiles:
        if s not in cache:
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                raise ValueError("invalid molecule")
            desc = []
            for name in spec["descriptor_names"]:
                try:
                    v = functions[name](mol, avg=True) if name == "Ipc" else functions[name](mol)
                    desc.append(float(v) if np.isfinite(v) else np.nan)
                except (ValueError, RuntimeError, OverflowError, ZeroDivisionError):
                    desc.append(np.nan)
            cache[s] = np.concatenate((generator.GetFingerprintAsNumPy(mol), desc)) if spec["kind"] == "xgb" else np.asarray(desc)
        result.append(cache[s])
    dim = len(spec["descriptor_names"]) + (2048 if spec["kind"] == "xgb" else 0)
    return np.stack(result).astype(np.float64) if result else np.empty((0, dim))


def fit_preprocessor(x, y, spec):
    from sklearn.preprocessing import QuantileTransformer
    median = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0. for c in x.T])
    clean = np.where(np.isfinite(x), x, median)
    state = {"median": median, "y_mean": np.asarray(y.mean()), "y_std": np.asarray(y.std(ddof=0) or 1.)}
    if spec["kind"] == "kan":
        qt = QuantileTransformer(n_quantiles=min(1000, len(y)), output_distribution="uniform", random_state=42,
                                 subsample=None).fit(clean)
        state.update(quantiles=qt.quantiles_, references=qt.references_)
    return state


def transform_x(x, state, spec):
    clean = np.where(np.isfinite(x), x, state["median"])
    if spec["kind"] == "kan":
        from sklearn.preprocessing import QuantileTransformer
        qt = QuantileTransformer(n_quantiles=len(state["references"]), output_distribution="uniform", subsample=None)
        qt.quantiles_, qt.references_ = state["quantiles"], state["references"]
        qt.n_quantiles_, qt.n_features_in_ = len(state["references"]), len(state["median"])
        clean = qt.transform(clean)
    if not np.isfinite(clean).all():
        raise ValueError("nonfinite processed features")
    return clean


def scale_y(y, state):
    return (np.asarray(y) - state["y_mean"]) / state["y_std"]


def unscale_y(y, state):
    return np.asarray(y) * state["y_std"] + state["y_mean"]


def load_state(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k].copy() for k in data.files}


def prepare_data(train_csv, out_dir, config):
    started = time.monotonic()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    spec = recipe(config)
    rows = read_rows(train_csv)
    smiles = [canonicalize(row["smiles"]) for row in rows]
    raw = raw_features(smiles, spec)
    y = np.asarray([float(row["target"]) for row in rows])
    state = fit_preprocessor(raw, y, spec)
    x = transform_x(raw, state, spec)
    np.savez_compressed(out / "preprocessor.npz", **state)
    np.savez_compressed(out / "prepared.npz", train_x=x, train_y=scale_y(y, state), raw_train_y=y)
    files = ["preprocessor.npz", "prepared.npz"]
    extra = {}
    if spec["kind"] in {"mamba", "transma_scratch"}:
        tokens = sorted({t for s in smiles for t in tokenize(s)[0]})
        vocab = SPECIAL + tokens
        (out / "vocabulary.json").write_text(json.dumps(vocab) + "\n")
        (out / "structures.json").write_text(json.dumps(smiles) + "\n")
        files += ["vocabulary.json", "structures.json"]
        extra.update(vocabulary_size=len(vocab), max_tokens=max(len(tokenize(s)[0]) + 2 for s in smiles))
        if spec["kind"] == "transma_scratch":
            import geometry
            extra["geometry_summary"] = geometry.prepare_geometries(smiles, out / "geometry.npz", config["geometry"])
            files.append("geometry.npz")
    manifest = {"recipe": spec, "train_sha256": file_hash(train_csv), "files": {n: file_hash(out / n) for n in files},
        "dimension": x.shape[1], "training_observations": len(rows), "prepare_seconds": time.monotonic() - started,
        "source_features": False, "development_observations": 0, **extra}
    (out / "feature_manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n")


def validate_prepared(prepared_dir, train_csv, config):
    root = Path(prepared_dir)
    manifest = json.loads((root / "feature_manifest.json").read_text())
    if manifest["recipe"] != recipe(config) or manifest["train_sha256"] != file_hash(train_csv):
        raise ValueError("stale or mismatched preprocessing")
    if any(file_hash(root / n) != h for n, h in manifest["files"].items()):
        raise ValueError("preparation artifact changed")
    return manifest

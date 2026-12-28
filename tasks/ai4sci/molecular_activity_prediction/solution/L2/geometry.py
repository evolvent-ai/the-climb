"""Deterministic, per-fragment RDKit geometry; never uses supplied coordinates."""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdDepictor


def molecule_geometry(canonical, config):
    # Explicit-H generation is temporary: encoder atoms follow the parsed SMILES.
    mol = Chem.MolFromSmiles(canonical)
    mapping = []
    fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True, fragsMolAtomMapping=mapping)
    coords = np.zeros((mol.GetNumAtoms(), 3), dtype=np.float32)
    component = np.empty(mol.GetNumAtoms(), dtype=np.int64)
    fallbacks = 0
    for fid, (fragment, indices) in enumerate(zip(fragments, mapping)):
        key = Chem.MolToSmiles(fragment, canonical=True, isomericSmiles=True)
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little") % 2147483647
        expanded = Chem.AddHs(fragment)
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.numThreads = 1
        params.maxIterations = int(config["embedding_iterations"])
        params.timeout = int(config["embedding_timeout_seconds"])
        params.useRandomCoords = False
        embedded = AllChem.EmbedMolecule(expanded, params)
        if embedded >= 0:
            if AllChem.UFFHasAllMoleculeParams(expanded):
                AllChem.UFFOptimizeMolecule(expanded, maxIters=int(config["uff_iterations"]))
            positions = expanded.GetConformer().GetPositions()[:len(indices)]
        else:
            fallbacks += 1
            rdDepictor.Compute2DCoords(fragment, canonOrient=True, clearConfs=True)
            positions = fragment.GetConformer().GetPositions()
        positions = positions - positions.mean(axis=0, keepdims=True)
        coords[list(indices)] = positions
        component[list(indices)] = fid
    if not np.isfinite(coords).all():
        raise ValueError("nonfinite generated geometry")
    return {"coordinates": coords, "component": component,
        "atomic_number": np.array([a.GetAtomicNum() + 1 for a in mol.GetAtoms()], dtype=np.int64),
        "charge": np.array([min(4, max(-4, a.GetFormalCharge())) + 4 for a in mol.GetAtoms()], dtype=np.int64),
        "aromatic": np.array([int(a.GetIsAromatic()) for a in mol.GetAtoms()], dtype=np.int64),
        "fallback_fragments": fallbacks, "fragments": len(fragments)}


def prepare_geometries(smiles, path, config):
    started = time.monotonic()
    RDLogger.DisableLog("rdApp.warning")
    unique = list(dict.fromkeys(smiles))
    mapping = {s: i for i, s in enumerate(unique)}
    graphs = []
    for i, s in enumerate(unique):
        graphs.append(molecule_geometry(s, config))
        if (i + 1) % 100 == 0:
            print(json.dumps({"phase": "geometry", "molecules": i + 1, "unique_molecules": len(unique),
                              "seconds": time.monotonic() - started}), flush=True)
    offsets = np.cumsum([0] + [len(g["component"]) for g in graphs])
    arrays = {name: np.concatenate([g[name] for g in graphs]) for name in
              ["coordinates", "component", "atomic_number", "charge", "aromatic"]}
    np.savez_compressed(path, **arrays, offsets=offsets, row_graph=np.array([mapping[s] for s in smiles]))
    return {"unique_molecules": len(unique), "max_atoms": int(np.diff(offsets).max()),
        "fragments": sum(g["fragments"] for g in graphs), "fallback_2d_fragments": sum(g["fallback_fragments"] for g in graphs),
        "method": "ETKDGv3_then_UFF_or_recorded_2D_fallback", "coordinates_from": "SMILES_only",
        "seconds": time.monotonic() - started}


def load_geometries(path):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {k: archive[k].copy() for k in archive.files}
    graphs = []
    for i, j in zip(arrays["offsets"][:-1], arrays["offsets"][1:]):
        graphs.append({k: arrays[k][i:j] for k in ["coordinates", "component", "atomic_number", "charge", "aromatic"]})
    return [graphs[index] for index in arrays["row_graph"]]

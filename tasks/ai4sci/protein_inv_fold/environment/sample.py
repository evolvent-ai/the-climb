"""EDITABLE - decoding and sampling.

Contract (called by the FIXED interface.py):

    design(backbones, ckpt_dir, num_seqs, seed, config) -> {chain_id: [seq, ...]}

``backbones`` is a list of dicts with ``chain_id``, ``seq`` (the masked NATIVE
sequence - given so you know the required length; it is NOT given at final
verification for the hidden pool, where only ``chain_id``/``length``/``coords``
are populated) and ``coords`` (L x 4 x 3, ordered N/CA/C/O).

You must return exactly ``num_seqs`` sequences per chain, each of the chain's
masked length, over the 20 standard amino acids. The interface shape-gates the
result before it is written.

The metric rewards two things that pull in opposite directions: mean NSR over
the submitted set (maximised near argmax) and best-of-N scTM (which needs
diversity). The starter just samples independently at a low temperature and
submits the first ``num_seqs`` - it does no selection at all. ESMFold is
installed locally, so you can fold candidates yourself and choose.
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build_model                    # noqa: E402

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def _load_model(ckpt_dir: str, config: dict, device: str):
    path = os.path.join(ckpt_dir, "model.pt")
    if not os.path.isfile(path):
        cands = [p for p in os.listdir(ckpt_dir) if p.endswith((".pt", ".bin", ".safetensors"))]
        if not cands:
            raise FileNotFoundError(f"no checkpoint in {ckpt_dir}")
        path = os.path.join(ckpt_dir, sorted(cands)[0])
    blob = torch.load(path, map_location=device, weights_only=False)
    model = build_model(blob.get("config", config) or config).to(device)
    model.load_state_dict(blob["state_dict"])
    return model.eval()


def design(backbones: list[dict], ckpt_dir: str, num_seqs: int, seed: int,
           config: dict) -> dict[str, list[str]]:
    scfg = (config or {}).get("sample", {})
    temperature = float(scfg.get("temperature", 0.1))
    n_cand = max(int(scfg.get("num_candidates", num_seqs)), num_seqs)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)

    model = _load_model(ckpt_dir, config, device)
    out: dict[str, list[str]] = {}

    with torch.no_grad():
        for bb in backbones:
            cid = bb["chain_id"]
            coords = torch.tensor(bb["coords"], dtype=torch.float32, device=device).unsqueeze(0)
            L = coords.shape[1]
            mask = torch.ones(1, L, device=device)
            logits = model(coords, mask)[0]                       # (L, 20)

            seqs: list[str] = []
            for _ in range(n_cand):
                if temperature <= 1e-6:
                    idx = logits.argmax(dim=-1)
                else:
                    idx = torch.multinomial(
                        torch.softmax(logits / temperature, dim=-1), num_samples=1).squeeze(-1)
                seqs.append("".join(ALPHABET[i] for i in idx.tolist()))

            # No selection: the starter simply submits the first num_seqs.
            # This is the obvious place to fold candidates and rank them.
            out[cid] = seqs[:num_seqs]

    return out

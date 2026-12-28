"""L1 reference rung - ProteinMPNN autoregressive sampling.

``design(backbones, ckpt_dir, num_seqs, seed, config) -> {chain_id: [seq, ...]}``

Decoding is upstream's ``ProteinMPNN.sample``: one random decoding permutation
per sequence, positions emitted one at a time along that permutation, each
conditioned on the encoder graph plus the residues already placed in its k-NN
neighbourhood, sampled from ``softmax(logits / T)``.

Batching: all ``num_candidates`` sequences for ONE chain are decoded as one
batch of identical-length rows. That is deliberately per-chain rather than
packing several chains together - with no padding there is no chance for a
padded neighbour to enter a real residue's decoder neighbourhood, so design-time
conditioning is exactly what training saw for a full-length example. The cost is
small: decoding is sequential in L either way, and the measured full pool
(1,882 chains, 8 sequences each) lands far inside the 5 h design wall.

L1 is plain ProteinMPNN, so ``select: first`` is the default: the submitted 8
are the 8 sampled, with no verifier in the loop. Rejection sampling against
ESMFold is an L3 direction (see solution/reference.md), not part of this rung.
The ``logprob`` selection mode is present because it is free - it costs no extra
folding - but it is off by default.
"""
from __future__ import annotations

import os
import sys
import time
import zlib

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build_model, ALPHABET       # noqa: E402


def _load_model(ckpt_dir: str, config: dict, device: str):
    path = os.path.join(ckpt_dir, "model.pt")
    if not os.path.isfile(path):
        cands = [p for p in os.listdir(ckpt_dir)
                 if p.endswith((".pt", ".bin", ".safetensors"))]
        if not cands:
            raise FileNotFoundError(f"no checkpoint in {ckpt_dir}")
        path = os.path.join(ckpt_dir, sorted(cands)[0])
    blob = torch.load(path, map_location=device, weights_only=False)
    model = build_model(blob.get("config", config) or config).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, blob


def design(backbones: list[dict], ckpt_dir: str, num_seqs: int, seed: int,
           config: dict) -> dict[str, list[str]]:
    t0 = time.time()
    scfg = (config or {}).get("sample", {}) or {}
    temperature = float(scfg.get("temperature", 0.1))
    n_cand = max(int(scfg.get("num_candidates", num_seqs)), num_seqs)
    select = str(scfg.get("select", "first")).lower()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(seed)
    model, blob = _load_model(ckpt_dir, config, device)
    print(f"[design] checkpoint epoch {blob.get('epoch')} "
          f"val_nll {blob.get('val_nll')} val_acc {blob.get('val_acc')}; "
          f"{len(backbones)} chains x {n_cand} candidates @ T={temperature}", flush=True)

    out: dict[str, list[str]] = {}
    # Longest first: any wall pressure then bites the cheap tail, not the head.
    order = sorted(range(len(backbones)),
                   key=lambda i: -len(backbones[i]["coords"]))
    for n, i in enumerate(order):
        bb = backbones[i]
        cid = bb["chain_id"]
        X = torch.tensor(bb["coords"], dtype=torch.float32, device=device)
        L = X.shape[0]
        X = X.unsqueeze(0).expand(n_cand, L, 4, 3).contiguous()
        mask = torch.ones(n_cand, L, device=device)

        # Per-chain seeding: the result depends on (seed, chain_id) only, not
        # on how the pool happened to be ordered or sharded. Both sources of
        # randomness have to be pinned - the decoding permutation below AND the
        # per-position multinomial draws inside model.sample, which run off the
        # global (CUDA) generator - or a sharded design run reproduces neither.
        chain_seed = (seed * 1000003 + zlib.crc32(cid.encode())) & 0x7FFFFFFF
        torch.manual_seed(chain_seed)
        g = torch.Generator(device="cpu").manual_seed(chain_seed)
        randn = torch.randn(n_cand, L, generator=g).to(device)

        S, lp = model.sample(X, mask, temperature=temperature, randn=randn)
        seqs = ["".join(ALPHABET[j] for j in row) for row in S.tolist()]

        if select == "logprob" and n_cand > num_seqs:
            scores = lp.mean(dim=-1).tolist()
            keep = sorted(range(n_cand), key=lambda j: -scores[j])[:num_seqs]
            out[cid] = [seqs[j] for j in keep]
        else:
            out[cid] = seqs[:num_seqs]

        if (n + 1) % 200 == 0:
            print(f"[design] {n+1}/{len(backbones)} chains "
                  f"({time.time()-t0:.0f}s)", flush=True)

    print(f"[design] {len(out)} chains in {time.time()-t0:.0f}s", flush=True)
    return out

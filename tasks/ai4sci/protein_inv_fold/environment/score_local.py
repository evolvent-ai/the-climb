#!/usr/bin/env python3
"""Editable local evaluator - your unmetered self-check.

Same metrics and fixed folding protocol as the grader (lib/scoring.py); the only
thing it lacks is the hidden test membership. Run it on any chains you like - the
validation split is right there, and you can carve your own held-out set out of
train.

    python score_local.py --split val --limit 100 --ckpt runs/latest
    python score_local.py --chains 12as.A,1abc.B --ckpt runs/latest

Unmetered: this does not consume loop_test calls. Folding is the only real cost -
budget roughly (chains x 8) ESMFold passes, and note that lib/scoring.py buckets
by length before batching because mixed-length batches gain nothing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

APP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP)

from lib import cath, manifest as manifest_lib, scoring  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Local self-check for protein_inv_fold.")
    ap.add_argument("--ckpt", default="runs/latest", help="checkpoint directory")
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--chains", default=None, help="comma-separated chain ids (overrides --split)")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--num-seqs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true", help="print machine-readable output")
    a = ap.parse_args()

    mf = manifest_lib.ChainManifest.load(a.split)
    ids = ([c.strip() for c in a.chains.split(",") if c.strip()]
           if a.chains else mf.chains[:a.limit])

    work = tempfile.mkdtemp(prefix="pif_local_")
    native_pdb_dir = os.path.join(work, "native")
    os.makedirs(native_pdb_dir, exist_ok=True)

    bundle, natives = [], {}
    for cid in ids:
        try:
            path = mf.structure_path(cid)
            _, ch_name = cath.split_entry(cid)
            chain = cath.parse_chain(path, ch_name)
        except (manifest_lib.ManifestError, cath.CathError) as exc:
            print(f"[skip] {cid}: {exc}", file=sys.stderr)
            continue
        if not chain.passes_length_filter():
            continue
        chain.write_backbone_pdb(os.path.join(native_pdb_dir, f"{cid}.pdb"))
        natives[cid] = chain.seq
        bundle.append({"chain_id": cid, "length": len(chain), "seq": chain.seq,
                       "coords": [[list(c[at]) for at in cath.BACKBONE] for c in chain.coords]})
    if not bundle:
        print("no usable chains", file=sys.stderr)
        return 1

    sys.path.insert(0, APP)
    from sample import design
    import yaml
    with open(os.path.join(APP, "config.yaml")) as f:
        cfg = yaml.safe_load(f) or {}

    designs = design(backbones=bundle, ckpt_dir=a.ckpt,
                     num_seqs=a.num_seqs, seed=a.seed, config=cfg)
    pool = scoring.score_pool(designs, natives, native_pdb_dir,
                              n_seqs=a.num_seqs, scratch=os.path.join(work, "folds"))
    if a.json:
        print(json.dumps(pool.as_dict()))
    else:
        print(f"chains     {pool.n}")
        print(f"NSR        {pool.nsr:.4f}")
        print(f"scTM       {pool.sctm:.4f}   (best-of-{a.num_seqs})")
        print(f"composite  {pool.composite:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

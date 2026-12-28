"""One GPU's share of a scoring pass.

The contract grants two GPUs for the whole verify, but scoring folded on one and
left the other idle - measured 2026-09-01: folding both scored pools costs 6.63 h
on one card, which does not fit the 8 h wall once the secondary pool became
reward-bearing, and 3.43 h on two, which does.

Sharding is exact by construction: PoolScore is a list of independent per-chain
ChainScore records and every aggregate is a property over that list. The parent
assigns chains by estimated folding work rather than by alphabetical position.
With the contract's eight designs and max_batch=8, each chain remains its own
batch; balancing changes neither batch-mates nor padding. If batch size or the
number of designs changes, that equivalence must be checked again.

argv: <tests_dir> <payload_json> <shard> <nshards> <out_json>
"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("PYTORCH_JIT", "0")


def main() -> None:
    tests_dir, payload_path, shard, nshards, out_path = (
        sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    sys.path.insert(0, tests_dir)
    from pipeline import step_3_scorer as s3

    with open(payload_path) as f:
        payload = json.load(f)
    designs, natives = payload["designs"], payload["natives"]
    native_pdb_dir, num_seqs = payload["native_pdb_dir"], int(payload["num_seqs"])
    scratch = payload["scratch"]

    mine = payload["shards"][shard]
    scoring = s3.load_scoring(tests_dir)
    pool = scoring.score_pool({c: designs[c] for c in mine},
                              {c: natives[c] for c in mine},
                              native_pdb_dir, n_seqs=num_seqs, device="cuda",
                              scratch=os.path.join(scratch, f"shard{shard}"))
    rows = [{"chain_id": c.chain_id, "nsr": c.nsr, "sctm": c.sctm,
             "scrmsd": c.scrmsd} for c in pool.chains]
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"shard": shard, "nshards": nshards, "rows": rows}, f)
    os.replace(tmp, out_path)


if __name__ == "__main__":
    main()

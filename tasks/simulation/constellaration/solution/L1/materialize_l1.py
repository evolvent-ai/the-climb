#!/usr/bin/env python3
"""Materialize the signed L1 artifact (official ALM-NGOpt 1+4 boundaries).

Fetches the two official result rows from the frozen public HF revision
recorded in tests/ladder/l1/meta.yaml#provenance, verifies their raw sha256,
and writes the canonical submission JSON. Stdlib-only; no scoring here — the
verifier scores the installed artifact. Expected in-image final score:
0.5398516755436917 (signed L1, %.9f caliber 0.539851676).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request

REV = "adc1dd08bc10739a4cc2176d884f46b23aad04eb"
BASE = ("https://huggingface.co/datasets/proxima-fusion/"
        f"constellaration-bench-results/resolve/{REV}/")
FILES = {
    "p2": (
        "simple_to_build/2025-07-01T19-59-48.038381_simple_to_build_results.json",
        "c0d5c151af8e9da214bfeea7b44bb7abf26ecfae9115c0ad95fa28453da192aa",
    ),
    "p3": (
        "mhd_stable/2025-07-02T07-38-21.817193_mhd_stable_results.json",
        "39a7f5052e640c01eee4a38e60bb667e155b607418b573acaffa49f8ca67bcbd",
    ),
}


def _fetch(path: str, sha256: str) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=120) as resp:
        raw = resp.read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != sha256:
        raise SystemExit(f"sha256 mismatch for {path}: {digest} != {sha256}")
    return json.loads(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="output submission.json path")
    args = parser.parse_args()

    p2_row = _fetch(*FILES["p2"])
    p3_row = _fetch(*FILES["p3"])
    # bench-results rows carry `boundary_json` as a JSON STRING; the P2 payload
    # decodes to one boundary object, the P3 payload to a list whose items may
    # themselves be JSON strings.
    p2_boundary = json.loads(p2_row["boundary_json"])
    p3_decoded = json.loads(p3_row["boundary_json"])
    p3_boundaries = [json.loads(b) if isinstance(b, str) else b for b in p3_decoded]

    with open(args.out, "w") as f:
        json.dump({"p2_boundary": p2_boundary, "p3_boundaries": p3_boundaries}, f)
    print(f"materialize_l1: wrote 1 P2 + {len(p3_boundaries)} P3 boundaries to {args.out}")


if __name__ == "__main__":
    main()

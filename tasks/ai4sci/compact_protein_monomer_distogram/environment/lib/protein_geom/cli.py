"""Small command-line helpers for inspecting public training data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import NpzProteinDistogramDataset


def _inspect(path: Path) -> dict[str, object]:
    dataset = NpzProteinDistogramDataset(path)
    lengths = np.asarray(dataset.arrays["residue_mask"], dtype=bool).sum(axis=1)
    return {
        "path": str(path),
        "rows": len(dataset),
        "length_min": int(lengths.min()) if lengths.size else 0,
        "length_max": int(lengths.max()) if lengths.size else 0,
        "length_mean": float(lengths.mean()) if lengths.size else 0.0,
        "keys": sorted(dataset.arrays.keys()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect compact protein distogram train shards.")
    parser.add_argument("path", nargs="?", default="/app/data/train/train.npz")
    args = parser.parse_args()
    print(json.dumps(_inspect(Path(args.path)), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()

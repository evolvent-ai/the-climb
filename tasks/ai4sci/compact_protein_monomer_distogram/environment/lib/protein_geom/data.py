"""Dataset helpers for the public monomer distogram shard."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np


class NpzProteinDistogramDataset:
    """Read the public train shard as row-level protein crop dictionaries."""

    def __init__(self, path: str | Path, *, monomer_only: bool = True) -> None:
        self.path = Path(path)
        raw = np.load(self.path, allow_pickle=False)
        try:
            self.arrays = {name: np.asarray(raw[name]) for name in raw.files}
        finally:
            raw.close()
        if "aa" not in self.arrays:
            raise ValueError(f"{self.path} does not contain aa")
        self.indices = np.arange(int(self.arrays["aa"].shape[0]), dtype=np.int64)
        if monomer_only and "is_complex" in self.arrays:
            self.indices = self.indices[~self.arrays["is_complex"].astype(bool)]

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        row = int(self.indices[index])
        return {
            name: np.asarray(value[row]).copy()
            for name, value in self.arrays.items()
            if value.shape[:1] == self.arrays["aa"].shape[:1]
        }


def collate_crops(rows: Iterable[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Stack crop dictionaries along a new batch dimension."""
    items = list(rows)
    if not items:
        raise ValueError("cannot collate an empty batch")
    keys = items[0].keys()
    return {key: np.stack([np.asarray(item[key]) for item in items], axis=0) for key in keys}


def make_split_indices(
    num_items: int,
    *,
    val_fraction: float = 0.1,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Create deterministic public-train train/holdout indices."""
    if num_items <= 1:
        raise ValueError("need at least two examples to split")
    if not 0.0 < float(val_fraction) < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(int(num_items))
    val_size = max(1, int(round(num_items * float(val_fraction))))
    val_size = min(val_size, num_items - 1)
    return np.sort(order[val_size:]).astype(np.int64), np.sort(order[:val_size]).astype(np.int64)

#!/usr/bin/env python3
"""Optional MP-20 train/validation structure-cache helper.

The visible registry exposes the fixed eleven-column upstream MP-20 schema.
This helper validates that full schema, then projects the CIF field into plain
property-free extxyz files for structure-only models.  The labels remain in the
source CSV for agents that choose to use them; this convenience cache does not
silently inject them into a structure model.

Examples::

    # Prepare both official visible splits.
    python3 /app/data_prep.py --data-dir /app/data/mp20 \
        --cache-dir /app/data/cache

    # Or prepare one explicitly selected CSV.
    python3 /app/data_prep.py \
        --csv /app/data/mp20/train/structures.csv \
        --cache /app/data/cache/train.extxyz

This file is editable scaffolding and is not itself scored.
"""
from __future__ import annotations

import argparse
import csv
import os


VISIBLE_COLUMNS = (
    "material_id",
    "formation_energy_per_atom",
    "dft_band_gap",
    "pretty_formula",
    "e_above_hull",
    "elements",
    "cif",
    "spacegroup_number",
    "dft_bulk_modulus",
    "dft_poisson_ratio",
    "dft_mag_density",
)
VISIBLE_SPLITS = ("train", "val")


def _validate_header(fieldnames: list[str] | None, csv_path: str) -> None:
    fields = list(fieldnames or [])
    if fields != list(VISIBLE_COLUMNS):
        raise ValueError(
            f"{csv_path}: expected the canonical visible columns "
            f"{list(VISIBLE_COLUMNS)}, got {fields}"
        )


def load_structures_from_csv(csv_path: str):
    """Read a strict eleven-column visible CSV into pymatgen Structures.

    Corrupt or unparseable rows fail explicitly instead of being silently
    dropped, because a cache with fewer structures than its signed source would
    no longer represent the prescribed split.
    """
    from pymatgen.core import Structure

    out = []
    seen: set[str] = set()
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        _validate_header(reader.fieldnames, csv_path)
        for line_no, row in enumerate(reader, start=2):
            material_id = str(row.get("material_id") or "").strip()
            cif = row.get("cif")
            if not material_id:
                raise ValueError(f"{csv_path}:{line_no}: empty material_id")
            if material_id in seen:
                raise ValueError(
                    f"{csv_path}:{line_no}: duplicate material_id {material_id!r}"
                )
            if cif is None or not str(cif).strip():
                raise ValueError(
                    f"{csv_path}:{line_no}: empty cif for {material_id!r}"
                )
            seen.add(material_id)
            try:
                out.append(Structure.from_str(str(cif), fmt="cif"))
            except Exception as exc:  # noqa: BLE001 - attach the source row identity
                raise ValueError(
                    f"{csv_path}:{line_no}: cannot parse cif for {material_id!r}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
    if not out:
        raise ValueError(f"{csv_path}: no structures")
    return out


def load_training_structures(data_dir: str):
    """Load the sole split from which a submitted model may fit priors.

    Keeping this path helper separate makes the baseline's data boundary easy
    to audit and test: validation data is available for diagnostics/model
    selection, but it is never folded into the empirical training prior.
    """
    csv_path = os.path.join(data_dir, "train", "structures.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"missing official visible train split: {csv_path}")
    return load_structures_from_csv(csv_path)


def build_cached_dataset(csv_path: str, cache_path: str) -> tuple[str, int]:
    """Write a property-free extxyz cache and return ``(path, row_count)``."""
    from ase.io import write as ase_write
    from pymatgen.io.ase import AseAtomsAdaptor

    structures = load_structures_from_csv(csv_path)
    out = cache_path if cache_path.endswith(".extxyz") else cache_path + ".extxyz"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    atoms = [AseAtomsAdaptor.get_atoms(structure) for structure in structures]
    # Do not propagate arbitrary per-structure metadata into the cache.
    for item in atoms:
        item.info.clear()
        for array_name in list(item.arrays):
            if array_name not in {"numbers", "positions"}:
                del item.arrays[array_name]
    ase_write(out, atoms, format="extxyz")
    return out, len(structures)


def _prepare_visible_splits(data_dir: str, cache_dir: str) -> list[tuple[str, str, int]]:
    prepared = []
    for split in VISIBLE_SPLITS:
        csv_path = os.path.join(data_dir, split, "structures.csv")
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"missing official visible {split} split: {csv_path}")
        out, count = build_cached_dataset(
            csv_path, os.path.join(cache_dir, f"{split}.extxyz")
        )
        prepared.append((split, out, count))
    return prepared


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare structure caches from visible MP-20.")
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--csv", help="prepare one strict canonical visible CSV")
    source.add_argument(
        "--data-dir",
        default="/app/data/mp20",
        help="registry root containing train/ and val/",
    )
    ap.add_argument("--cache", help="output path for --csv mode")
    ap.add_argument("--cache-dir", default="/app/data/cache")
    args = ap.parse_args()

    if args.csv:
        if not os.path.isfile(args.csv):
            raise FileNotFoundError(f"training CSV not found: {args.csv}")
        cache = args.cache or os.path.join(args.cache_dir, "structures.extxyz")
        written, count = build_cached_dataset(args.csv, cache)
        print(f"[data_prep] {count} structures from {args.csv} -> {written}")
        return 0

    prepared = _prepare_visible_splits(args.data_dir, args.cache_dir)
    for split, written, count in prepared:
        print(f"[data_prep] {split}: {count} structures -> {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

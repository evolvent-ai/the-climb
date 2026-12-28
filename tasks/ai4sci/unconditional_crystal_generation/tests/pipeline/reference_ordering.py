"""Prime MatterGen's orderedness cache by scanning its canonical LMDB entries.

The upstream property constructs 845,997 complete pymatgen entries just to
inspect site occupancies. For the hash-verified reference, ordinary serialized
single-species, unit-occupancy sites prove the same positive result directly.
Every other representation uses the original Monty decoder. The downstream
matcher choice, structures, energies and scientific metrics are untouched.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import time
from typing import Any


CANONICAL_REFERENCE_SHA256 = "c722f72c7d0cd398fc382870f0b731425b54bd4492b089ca36e3119e49f469b5"
CANONICAL_REFERENCE_ENTRIES = 845997


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _certifies_ordered(entry: Any, elements: frozenset[str]) -> bool:
    """A positive certificate for ordinary entries in the verified asset.

    False means decode the entry, not classify it as disordered. In particular,
    mixed/duplicate species and occupancies close to one retain pymatgen's
    exact construction and comparison semantics.
    """
    if not (
        type(entry) is dict
        and entry.get("@module") == "pymatgen.entries.computed_entries"
        and entry.get("@class") == "ComputedStructureEntry"
    ):
        return False
    structure = entry.get("structure")
    if not (
        type(structure) is dict
        and structure.get("@module") == "pymatgen.core.structure"
        and structure.get("@class") == "Structure"
        and type(structure.get("sites")) is list
    ):
        return False
    for site in structure["sites"]:
        species = site.get("species") if type(site) is dict else None
        if not (
            type(species) is list
            and len(species) == 1
            and type(species[0]) is dict
            and type(species[0].get("element")) is str
            and species[0].get("element") in elements
            and type(species[0].get("occu")) in (int, float)
            and species[0]["occu"] == 1
        ):
            return False
    return True


def _scan_ordering(reference: Any) -> dict[str, Any]:
    from mattergen.evaluation.utils.lmdb_utils import lmdb_get
    from monty.json import MontyDecoder
    from pymatgen.core.periodic_table import Element

    elements = frozenset(element.symbol for element in Element)
    result = {"checked_entries": 0, "certified_entries": 0,
              "decoded_entries": 0, "is_ordered": True}
    impl = reference.impl
    with impl.env.begin() as transaction:
        for chemsys, formulas in impl.num_entries_by_chemsys_reduced_formulas.items():
            for formula, count in formulas.items():
                for index in range(count):
                    entry = lmdb_get(transaction, f"{chemsys}.{formula}.{index}")
                    result["checked_entries"] += 1
                    if _certifies_ordered(entry, elements):
                        result["certified_entries"] += 1
                        continue
                    result["decoded_entries"] += 1
                    if not MontyDecoder().process_decoded(entry).structure.is_ordered:
                        # Match the upstream all(...) short circuit exactly.
                        result["is_ordered"] = False
                        return result
    if result["checked_entries"] != len(reference):
        raise RuntimeError("reference orderedness scan did not cover every entry")
    return result


def prime_reference_ordering_cache(reference: Any, reference_path: str) -> dict[str, Any] | None:
    """Populate only the existing cached_property; unsupported inputs use upstream.

    The wire certificate is deliberately restricted to the pinned asset and
    implementation. It is not a replacement for generic structure validation.
    """
    if (
        type(reference).__module__ != "mattergen.evaluation.reference.reference_dataset"
        or type(reference).__name__ != "ReferenceDataset"
        or "is_ordered" in vars(reference)
    ):
        return None
    from mattergen.evaluation.reference.reference_dataset import ReferenceDataset
    from mattergen.evaluation.reference.reference_dataset_serializer import LMDBBackedReferenceDatasetImpl

    if type(reference) is not ReferenceDataset or type(reference.impl) is not LMDBBackedReferenceDatasetImpl:
        return None
    if len(reference) != CANONICAL_REFERENCE_ENTRIES:
        return None
    started = time.monotonic()
    if _sha256(reference_path) != CANONICAL_REFERENCE_SHA256:
        return None
    result = _scan_ordering(reference)
    reference.__dict__["is_ordered"] = result["is_ordered"]
    return {
        "schema": "crystalgen_sun.reference_ordering.v1",
        "reference_sha256": CANONICAL_REFERENCE_SHA256,
        "reference_entries": len(reference),
        **result,
        "wall_sec": time.monotonic() - started,
    }

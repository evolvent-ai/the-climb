"""Train the deliberately weak public empirical-prior baseline.

This is intentionally not a learned energy model.  It fits only three
structure-derived priors from the official *training* split: atom count,
composition, and lattice parameters conditional on atom count.  The resulting
JSON artifact is everything the random-coordinate generator needs at final
evaluation.  Validation is never read while fitting these priors.
"""
from __future__ import annotations

from collections import Counter
import json
import math
import os

from interface import Trainer as _TrainerABC


PRIOR_FILENAME = "baseline_prior.json"
PRIOR_SCHEMA = "task.crystalgen_sun.baseline_prior.v1"
MAX_ATOMS_PER_CELL = 20
SUPPORTED_ATOMIC_NUMBERS = frozenset(
    set(range(1, 85)) - {2, 10, 18, 36, 43, 54, 61}
)


def _ordered_site_element(site):
    """Return ``(symbol, Z)`` for one full-occupancy elemental site."""
    if not bool(getattr(site, "is_ordered", False)):
        raise ValueError("disordered site")
    species_map = getattr(site, "species", None)
    items = list(species_map.items()) if species_map is not None else []
    if len(items) != 1:
        raise ValueError("site must contain exactly one species")
    species, occupancy = items[0]
    occupancy = float(occupancy)
    if not math.isfinite(occupancy) or not math.isclose(
        occupancy, 1.0, rel_tol=0.0, abs_tol=1e-8
    ):
        raise ValueError("site occupancy must equal one")
    species = getattr(site, "specie", species)
    element = getattr(species, "element", species)
    symbol = getattr(element, "symbol", None)
    atomic_number = getattr(element, "Z", None)
    if not isinstance(symbol, str) or not symbol:
        raise ValueError("site is not an elemental species")
    if isinstance(atomic_number, bool):
        raise ValueError("invalid atomic number")
    try:
        atomic_number = int(atomic_number)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("site has no supported atomic number") from exc
    if atomic_number not in SUPPORTED_ATOMIC_NUMBERS:
        raise ValueError("species is outside the task's supported element set")
    return symbol, atomic_number


def _structure_prior_record(structure):
    """Extract one safe empirical-prior observation, or raise ``ValueError``."""
    if not bool(getattr(structure, "is_ordered", False)):
        raise ValueError("structure is not ordered")
    n_atoms = int(len(structure))
    if not 1 <= n_atoms <= MAX_ATOMS_PER_CELL:
        raise ValueError("atom count is outside the task boundary")

    counts: Counter[tuple[int, str]] = Counter()
    for site in structure:
        symbol, atomic_number = _ordered_site_element(site)
        counts[(atomic_number, symbol)] += 1
    if sum(counts.values()) != n_atoms:
        raise ValueError("site count does not match structure length")

    ordered = sorted(counts.items())
    elements = [key[1] for key, _count in ordered]
    composition_counts = [int(count) for _key, count in ordered]
    lattice = structure.lattice
    lengths = [float(value) for value in lattice.abc]
    angles = [float(value) for value in lattice.angles]
    volume = float(lattice.volume)
    if (len(lengths) != 3 or len(angles) != 3
            or not all(math.isfinite(value) and value > 0 for value in lengths)
            or not all(math.isfinite(value) and 0 < value < 180 for value in angles)
            or not math.isfinite(volume) or volume <= 0):
        raise ValueError("invalid lattice parameters")
    return {
        "natoms": n_atoms,
        "elements": elements,
        "counts": composition_counts,
        "lengths": lengths,
        "angles": angles,
    }


def fit_empirical_prior(structures, seed: int) -> dict:
    """Fit compact train-only atom/composition/lattice empirical priors."""
    atom_counts: Counter[int] = Counter()
    composition_counts: Counter[tuple] = Counter()
    lattice_templates: list[dict] = []
    n_source = n_skipped = 0

    for structure in structures:
        n_source += 1
        try:
            record = _structure_prior_record(structure)
        except (AttributeError, TypeError, ValueError):
            n_skipped += 1
            continue
        n_atoms = int(record["natoms"])
        atom_counts[n_atoms] += 1
        comp_key = (
            n_atoms,
            tuple(record["elements"]),
            tuple(record["counts"]),
        )
        composition_counts[comp_key] += 1
        lattice_templates.append({
            "natoms": n_atoms,
            "lengths": [round(value, 10) for value in record["lengths"]],
            "angles": [round(value, 10) for value in record["angles"]],
        })

    n_fit = sum(atom_counts.values())
    if n_fit <= 0:
        raise ValueError("training split yielded no supported ordered structures")
    return {
        "schema": PRIOR_SCHEMA,
        "fit_split": "train",
        "train_seed": int(seed),
        "n_source_structures": n_source,
        "n_fit_structures": n_fit,
        "n_skipped_structures": n_skipped,
        "atom_count_prior": [
            {"natoms": int(n_atoms), "frequency": int(frequency)}
            for n_atoms, frequency in sorted(atom_counts.items())
        ],
        "composition_prior": [
            {
                "natoms": int(key[0]),
                "elements": list(key[1]),
                "counts": list(key[2]),
                "frequency": int(frequency),
            }
            for key, frequency in sorted(composition_counts.items())
        ],
        # One bootstrap template per accepted training structure preserves the
        # empirical lattice distribution without fitting property labels.
        "lattice_prior": lattice_templates,
    }


class Trainer(_TrainerABC):
    def train(self, data_dir: str, out_dir: str, seed: int) -> None:
        from data_prep import load_training_structures

        prior = fit_empirical_prior(load_training_structures(data_dir), seed)
        os.makedirs(out_dir, exist_ok=True)
        target = os.path.join(out_dir, PRIOR_FILENAME)
        temporary = target + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(prior, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, target)

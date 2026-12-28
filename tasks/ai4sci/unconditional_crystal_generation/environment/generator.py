"""PUBLIC BASELINE generator — deliberately weak and deterministically zero.

It bootstraps atom count, composition and lattice parameters from priors fitted
by ``train.py``, then deliberately co-locates at least two atoms. Every returned
record therefore exercises the checkpoint and structure-output path but fails
the public minimum-distance gate before the grader's evaluator ever sees it.
This makes the starter's score exactly 0.

Replace it and the weak prior trainer with your own legal direct-sample method.
You design the crystal representation, model, training objective and sampler
using standard scientific Python. No generative framework or pretrained weights
are provided.
External structure corpora and independent property, energy, stability, hull or reference
oracles are forbidden, as is post-hoc property-driven oversample-and-select. The
deliverable is the method; both `train(data_dir, out_dir, seed)` and
`generate(n, seed)` have fixed interfaces.

NOTE: this module does NOT import the evaluation pipeline,
and yours must not either — see the source check under "Deliverable" in
instruction.md.
"""
from __future__ import annotations

import json
import os
from typing import List

import numpy as np
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure

from interface import Generator as _GeneratorABC
from interface import MAX_ATOMS_PER_CELL

_HERE = os.path.dirname(os.path.abspath(__file__))
_PRIOR_FILENAME = "baseline_prior.json"
_PRIOR_SCHEMA = "task.crystalgen_sun.baseline_prior.v1"


def _positive_int(value, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a positive integer")
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a positive integer") from exc
    if result <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return result


def _load_prior(model_dir: str) -> dict:
    path = os.path.join(model_dir, _PRIOR_FILENAME)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"fresh baseline prior missing at {path}; run train.py before generation"
        )
    with open(path, encoding="utf-8") as handle:
        prior = json.load(handle)
    if not isinstance(prior, dict) or prior.get("schema") != _PRIOR_SCHEMA:
        raise ValueError(f"unsupported baseline prior schema in {path}")
    if prior.get("fit_split") != "train":
        raise ValueError("baseline prior must be fitted from the train split only")

    atom_prior = prior.get("atom_count_prior")
    composition_prior = prior.get("composition_prior")
    lattice_prior = prior.get("lattice_prior")
    if not all(isinstance(value, list) and value for value in (
        atom_prior, composition_prior, lattice_prior
    )):
        raise ValueError("baseline prior is incomplete")

    atom_counts: list[int] = []
    atom_weights: list[int] = []
    for item in atom_prior:
        n_atoms = _positive_int(item.get("natoms"), "natoms")
        if n_atoms > MAX_ATOMS_PER_CELL:
            raise ValueError("atom-count prior exceeds the task cell limit")
        atom_counts.append(n_atoms)
        atom_weights.append(_positive_int(item.get("frequency"), "frequency"))

    compositions: dict[int, list[tuple[list[str], list[int], int]]] = {}
    for item in composition_prior:
        n_atoms = _positive_int(item.get("natoms"), "composition natoms")
        elements = item.get("elements")
        counts = item.get("counts")
        if (not isinstance(elements, list) or not isinstance(counts, list)
                or not elements or len(elements) != len(counts)
                or any(not isinstance(symbol, str) or not symbol for symbol in elements)):
            raise ValueError("invalid composition prior record")
        parsed_counts = [_positive_int(count, "composition count") for count in counts]
        if sum(parsed_counts) != n_atoms or n_atoms > MAX_ATOMS_PER_CELL:
            raise ValueError("composition prior atom count mismatch")
        frequency = _positive_int(item.get("frequency"), "composition frequency")
        compositions.setdefault(n_atoms, []).append((elements, parsed_counts, frequency))

    lattices: dict[int, list[tuple[list[float], list[float]]]] = {}
    for item in lattice_prior:
        n_atoms = _positive_int(item.get("natoms"), "lattice natoms")
        lengths = [float(value) for value in item.get("lengths", [])]
        angles = [float(value) for value in item.get("angles", [])]
        if (len(lengths) != 3 or len(angles) != 3
                or not np.isfinite(lengths).all() or not np.isfinite(angles).all()
                or any(value <= 0 for value in lengths)
                or any(not 0 < value < 180 for value in angles)):
            raise ValueError("invalid lattice prior record")
        lattices.setdefault(n_atoms, []).append((lengths, angles))

    for n_atoms in atom_counts:
        if n_atoms not in compositions or n_atoms not in lattices:
            raise ValueError(f"baseline prior has no conditional records for natoms={n_atoms}")
    return {
        "atom_counts": atom_counts,
        "atom_weights": atom_weights,
        "compositions": compositions,
        "lattices": lattices,
    }


def _weighted_choice(rng: np.random.Generator, records: list, weights: list[int]):
    probabilities = np.asarray(weights, dtype=float)
    probabilities /= probabilities.sum()
    return records[int(rng.choice(len(records), p=probabilities))]


class Generator(_GeneratorABC):
    """Schema-correct overlapping-placement baseline."""

    def __init__(self, model_dir: "str | None" = None, config: "dict | None" = None):
        super().__init__(model_dir=model_dir)
        self.config = config or {}
        # Final evaluation always supplies the fresh retrain directory.  The
        # artifact-local fallback supports ordinary inference-only interface use,
        # but there is deliberately no fixed composition/lattice fallback.
        self._prior = _load_prior(model_dir or _HERE)

    def generate(self, n: int, seed: int) -> List[Structure]:
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 0:
            raise ValueError(f"n must be a non-negative integer, got {n!r}")
        n = int(n)
        rng = np.random.default_rng(seed)
        out: List[Structure] = []
        for slot in range(n):
            n_atoms = int(_weighted_choice(
                rng, self._prior["atom_counts"], self._prior["atom_weights"]
            ))
            comp_records = self._prior["compositions"][n_atoms]
            elements, counts, _frequency = _weighted_choice(
                rng, comp_records, [record[2] for record in comp_records]
            )
            species: List[str] = []
            try:
                for el, c in zip(elements, counts):
                    species.extend([str(el)] * int(c))
            except Exception as exc:  # noqa: BLE001 - fail the call, never shorten it
                raise RuntimeError(
                    f"starter failed to decode composition for output slot {slot}: {exc}"
                ) from exc
            if len(species) != n_atoms:
                raise RuntimeError(f"starter composition for slot {slot} changed atom count")
            rng.shuffle(species)
            if len(species) == 1:
                species.append(species[0])
            lengths, angles = self._prior["lattices"][n_atoms][
                int(rng.integers(0, len(self._prior["lattices"][n_atoms])))
            ]
            lattice = Lattice.from_parameters(
                lengths[0], lengths[1], lengths[2],
                angles[0], angles[1], angles[2],
            )
            # The overlap is intentional: the fixed public validity gate rejects
            # every starter record, giving a deterministic measured baseline of
            # S.U.N. = 0. Agents are expected to replace this method.
            frac = np.zeros((len(species), 3), dtype=float)
            try:
                out.append(Structure(lattice, species, frac, coords_are_cartesian=False))
            except Exception as exc:  # noqa: BLE001 - explicit failure preserves cardinality
                raise RuntimeError(
                    f"starter could not construct output slot {slot}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
        if len(out) != n:  # defensive invariant; every loop path appends or raises.
            raise RuntimeError(f"starter returned {len(out)} structures for n={n}")
        return out

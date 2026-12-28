"""Killable adapter for MatterGen's public MLFF evaluation.

The scientific path uses MatterGen's pinned metrics and the same MatterSim
objects/defaults as its thin ``relax_structures`` helper. High-dimensional
reference hull queries use certified linear programming over the same entries.
The Climb Bench additionally isolates a structure-local relaxation exception by
deterministic bisection and supplies fixed requested-slot accounting through
``n_failed_jobs``.  It does not replace failed candidates, cap convergence,
change matching, the stability threshold, or metric aggregation.

argv: ``<payload_pickle> <reference_gz> <relaxer_path> <out_json>``
"""
from __future__ import annotations

import ctypes
import gc
import importlib.util
import json
import math
import os
import pickle
import shutil
import signal
import sys
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from typing import Any

import numpy as np


# The worker starts under ``python -I`` so mutable outer PYTHONPATH entries and
# sitecustomize hooks cannot execute as root. Add only the explicit root-owned,
# digest-checked MatterGen source tree needed by trusted evaluation. The local
# hull backend below is loaded by its explicit path inside this trusted grader.
_FRAMEWORK_ROOT = os.environ.get("TASK_FRAMEWORK_ROOT", "/opt/task_grader/mattergen")
if os.path.isdir(_FRAMEWORK_ROOT) and _FRAMEWORK_ROOT not in sys.path:
    sys.path.insert(0, _FRAMEWORK_ROOT)


# torch_sparse's TorchScript JIT can segfault while importing MatterGen in the
# pinned CUDA image.  This must be set before importing any of that stack.
os.environ.setdefault("PYTORCH_JIT", "0")


_DEFAULT_PROFILE: dict[str, Any] = {
    "max_relax_steps": 200,
    "fmax_ev_per_angstrom": 0.05,
    "max_natoms_per_batch": 512,
    "device": "cuda",
    "optimizer": "FIRE",
    "cell_filter": "EXPCELLFILTER",
    "matcher_ltol": 0.2,
    "matcher_stol": 0.3,
    "matcher_angle_tol": 5.0,
    "stability_threshold_ev_per_atom": 0.1,
    "energy_correction_scheme": "MP2020",
    "expected_reference_entries": 845997,
}

_SUPPORTED_ATOMIC_NUMBERS = frozenset(
    set(range(1, 85)) - {2, 10, 18, 36, 43, 54, 61}
)
_HEALTH_PROBE_SCHEMA = (
    "task.crystalgen_sun.evaluator_health_probe.v3"
)
_OFFICIAL_HEADLINE_METRIC = "frac_novel_unique_stable_structures"
# The MatterGen metrics the worker requests (by upstream metric name): the
# headline, the three rates the parent reads, MatterGen's job-success rate,
# and the two per-structure aggregates the RMSD gate and diagnostics use.
_OFFICIAL_METRIC_NAMES = frozenset({
    _OFFICIAL_HEADLINE_METRIC,
    "frac_stable_structures",
    "frac_unique_structures",
    "frac_novel_structures",
    "frac_successful_jobs",
    "avg_rmsd_from_relaxation",
    "avg_energy_above_hull_per_atom",
})
_OFFICIAL_RELAXER_KWARGS: dict[str, Any] = {
    "optimizer": "FIRE",
    "filter": "EXPCELLFILTER",
    "fmax": 0.05,
    "max_natoms_per_batch": 512,
}


class _ScorerInfrastructureError(RuntimeError):
    """A trusted evaluator failure that must not become a scientific zero."""


def _looks_systemic_error(exc: BaseException) -> bool:
    """Recognize failures whose scope is the trusted runtime, not one crystal."""
    if isinstance(
        exc,
        (
            FileNotFoundError,
            ImportError,
            MemoryError,
            ModuleNotFoundError,
            OSError,
            PermissionError,
            SystemError,
        ),
    ):
        return True
    name = type(exc).__qualname__.lower()
    message = str(exc).lower()
    signals = (
        "backend",
        "checkpoint",
        "cublas",
        "cuda",
        "cudnn",
        "cusparse",
        "device-side",
        "driver",
        "failed to allocate",
        "illegal memory access",
        "invalid device ordinal",
        "lmdb",
        "nccl",
        "no kernel image",
        "out of memory",
        "reference unavailable",
        "serializer",
        "tensors to be on the same device",
    )
    return "outofmemory" in name or any(signal in message for signal in signals)

def _normalise_profile(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and materialize the evaluator protocol sent by the parent."""
    profile = dict(_DEFAULT_PROFILE)
    if raw:
        profile.update(raw)
    profile["max_relax_steps"] = int(profile["max_relax_steps"])
    profile["max_natoms_per_batch"] = int(profile["max_natoms_per_batch"])
    profile["expected_reference_entries"] = int(profile["expected_reference_entries"])
    for key in (
        "fmax_ev_per_angstrom",
        "matcher_ltol",
        "matcher_stol",
        "matcher_angle_tol",
        "stability_threshold_ev_per_atom",
    ):
        profile[key] = float(profile[key])

    if profile["max_relax_steps"] <= 0:
        raise ValueError("max_relax_steps must be positive")
    if profile["max_natoms_per_batch"] <= 0:
        raise ValueError("max_natoms_per_batch must be positive")
    if profile["expected_reference_entries"] <= 0:
        raise ValueError("expected_reference_entries must be positive")
    if not (math.isfinite(profile["fmax_ev_per_angstrom"])
            and profile["fmax_ev_per_angstrom"] > 0):
        raise ValueError("fmax_ev_per_angstrom must be finite and positive")
    for key in ("matcher_ltol", "matcher_stol", "matcher_angle_tol"):
        if not (math.isfinite(profile[key]) and profile[key] >= 0):
            raise ValueError(f"{key} must be finite and non-negative")
    if str(profile["optimizer"]).upper() != "FIRE":
        raise ValueError("the frozen optimizer is FIRE")
    if str(profile["cell_filter"]).upper() != "EXPCELLFILTER":
        raise ValueError("the frozen cell filter is EXPCELLFILTER")
    if not math.isclose(profile["stability_threshold_ev_per_atom"], 0.1,
                        rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("the frozen stability threshold is 0.1 eV/atom")
    if str(profile["energy_correction_scheme"]).upper() != "MP2020":
        raise ValueError("the frozen energy correction scheme is MP2020")
    return profile


def _normalise_official_profile(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Keep only settings exposed by MatterGen's public evaluation call.

    The larger legacy profile is still used by the non-scientific health
    probe.  In particular, the official scoring path has no task step cap or
    custom matcher tolerances.
    """
    raw = raw or {}
    profile = {
        "device": str(raw.get("device", "cuda")),
        "stability_threshold_ev_per_atom": float(
            raw.get("stability_threshold_ev_per_atom", 0.1)
        ),
        "energy_correction_scheme": str(
            raw.get("energy_correction_scheme", "MP2020")
        ),
        "expected_reference_entries": int(
            raw.get("expected_reference_entries", 845997)
        ),
    }
    if not profile["device"]:
        raise ValueError("device must be non-empty")
    if not math.isclose(
        profile["stability_threshold_ev_per_atom"],
        0.1,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError("MatterGen's public stability threshold is 0.1 eV/atom")
    if profile["energy_correction_scheme"].upper() != "MP2020":
        raise ValueError("MatterGen's public MP benchmark uses MP2020 correction")
    if profile["expected_reference_entries"] <= 0:
        raise ValueError("expected_reference_entries must be positive")
    return profile


def _batch_relaxer_kwargs(profile: dict[str, Any]) -> dict[str, Any]:
    """Translate the public protocol to MatterSim 1.1.0 constructor names.

    MatterSim 1.1.0 has no ``max_n_steps`` constructor argument.  The step cap
    is therefore enforced by :func:`_run_bounded_relaxer`, not passed as a
    silently unsupported keyword.
    """
    profile = _normalise_profile(profile)
    return {
        "optimizer": "FIRE",
        "filter": "EXPCELLFILTER",
        "fmax": profile["fmax_ev_per_angstrom"],
        "max_natoms_per_batch": profile["max_natoms_per_batch"],
    }


def _make_matcher(profile: dict[str, Any]):
    """Build the exact matcher used for every uniqueness/novelty/RMSD call."""
    from mattergen.evaluation.utils.structure_matcher import (
        DisorderedStructureMatcher,
    )

    profile = _normalise_profile(profile)
    # Construct rather than mutating DefaultDisorderedStructureMatcher after
    # initialization: its ordered fallback matcher captures the tolerances in
    # __init__, so post-hoc outer-attribute assignment would not fully apply the
    # public protocol.
    return DisorderedStructureMatcher(
        ltol=profile["matcher_ltol"],
        stol=profile["matcher_stol"],
        angle_tol=profile["matcher_angle_tol"],
    )


def _chemistry_key(structure: Any) -> str | None:
    try:
        return str(structure.composition.chemical_system)
    except Exception:
        return None


def _equivalence_class_sizes(structures: list[Any], matcher: Any) -> list[int]:
    """Return global matcher-equivalence class sizes using union-find.

    The helper is intentionally dependency-free so protocol tests can exercise
    the strict-singleton definition without importing pymatgen or a GPU stack.
    """
    n_structures = len(structures)
    parent = list(range(n_structures))
    sizes = [1] * n_structures
    chemistry_keys = [_chemistry_key(structure) for structure in structures]

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            return
        if sizes[left_root] < sizes[right_root]:
            left_root, right_root = right_root, left_root
        parent[right_root] = left_root
        sizes[left_root] += sizes[right_root]

    for left in range(n_structures):
        for right in range(left + 1, n_structures):
            # MatterGen's disordered uniqueness path groups by chemical system.
            # If either object lacks that cheap key (as in tests), compare it.
            if (chemistry_keys[left] is not None and chemistry_keys[right] is not None
                    and chemistry_keys[left] != chemistry_keys[right]):
                continue
            try:
                if bool(matcher.fit(structures[left], structures[right])):
                    union(left, right)
            except Exception:
                continue

    counts = Counter(find(index) for index in range(n_structures))
    return sorted(counts.values())


def _isolated_structure_masks(
    structures: list[Any], reference: Any, matcher: Any
) -> tuple[np.ndarray, np.ndarray, list[int], int]:
    """Compute MatterGen-style uniqueness/novelty without batch poisoning.

    MatterGen groups the disordered matcher by chemical system, marks the first
    member of each generated duplicate class unique, and declares a structure
    novel only when it has no match in the corresponding reference group.  Its
    stock batch helper lets one matcher exception abort the whole batch.  This
    implementation preserves the same ordering/grouping semantics while
    quarantining a non-systemic matcher failure to the candidate that caused
    it.  Trusted-runtime/reference access failures still raise infrastructure.
    """
    n_structures = len(structures)
    unique = np.zeros(n_structures, dtype=bool)
    novel = np.zeros(n_structures, dtype=bool)
    failed = np.zeros(n_structures, dtype=bool)

    try:
        reference_groups = reference.entries_by_chemsys
    except Exception as exc:  # noqa: BLE001 - fixed reference is infrastructure
        raise _ScorerInfrastructureError(
            "reference chemical-system index is unavailable: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    # Each item is ``[representative_index, class_size]``.  A candidate is
    # appended only after both its reference matching and all required batch
    # comparisons complete without exception, so a poison slot can never
    # become a representative that contaminates later slots.
    representatives: dict[str, list[list[int]]] = {}

    for index, structure in enumerate(structures):
        chemical_system = _chemistry_key(structure)
        if chemical_system is None:
            failed[index] = True
            continue

        # A cheap self-match exercises the candidate-only copy/composition/
        # oxidation-state path before the structure is allowed into a class.
        try:
            if not bool(matcher.fit(structure, structure)):
                failed[index] = True
                continue
        except Exception as exc:  # noqa: BLE001 - classify trusted failures
            if _looks_systemic_error(exc):
                raise _ScorerInfrastructureError(
                    "structure matcher failed in the trusted runtime: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            failed[index] = True
            continue

        try:
            reference_entries = reference_groups.get(chemical_system, [])
        except Exception as exc:  # noqa: BLE001 - fixed reference is infrastructure
            raise _ScorerInfrastructureError(
                "reference chemical-system group is unreadable: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        in_reference = False
        reference_match_failed = False
        for entry in reference_entries:
            try:
                reference_structure = entry.structure
            except Exception as exc:  # noqa: BLE001 - corrupt fixed reference
                raise _ScorerInfrastructureError(
                    "reference structure is unreadable: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            try:
                if bool(matcher.fit(structure, reference_structure)):
                    in_reference = True
                    break
            except Exception as exc:  # noqa: BLE001 - one candidate is zero
                if _looks_systemic_error(exc):
                    raise _ScorerInfrastructureError(
                        "structure matcher failed in the trusted runtime: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                reference_match_failed = True
                break
        if reference_match_failed:
            failed[index] = True
            continue

        candidate_unique = True
        matched_representative: list[int] | None = None
        candidate_match_failed = False
        group_representatives = representatives.setdefault(chemical_system, [])
        for representative in group_representatives:
            try:
                if bool(matcher.fit(structure, structures[representative[0]])):
                    candidate_unique = False
                    matched_representative = representative
                    break
            except Exception as exc:  # noqa: BLE001 - one candidate is zero
                if _looks_systemic_error(exc):
                    raise _ScorerInfrastructureError(
                        "structure matcher failed in the trusted runtime: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                candidate_match_failed = True
                break
        if candidate_match_failed:
            failed[index] = True
            continue

        novel[index] = not in_reference
        unique[index] = candidate_unique
        if candidate_unique:
            group_representatives.append([index, 1])
        else:
            assert matched_representative is not None
            matched_representative[1] += 1

    class_sizes = sorted(
        representative[1]
        for group in representatives.values()
        for representative in group
    )
    return unique, novel, class_sizes, int(np.sum(failed))


def _trajectory_at(trajectories: Any, index: int, n_items: int) -> Any:
    """Retrieve one trajectory across MatterSim's int/string-key variants."""
    if isinstance(trajectories, dict):
        for key in (index, str(index)):
            if key in trajectories:
                return trajectories[key]
        if len(trajectories) == n_items:
            return list(trajectories.values())[index]
    if isinstance(trajectories, (list, tuple)) and len(trajectories) == n_items:
        return trajectories[index]
    raise KeyError(f"relaxation trajectory {index} is absent")


def _matter_sim_structure_error(structure: Any) -> str:
    """Return why ``structure`` is outside the task/MLFF boundary."""
    try:
        from pymatgen.core.periodic_table import Element

        if not bool(structure.is_ordered):
            return "structure is disordered"
        if len(structure) <= 0:
            return "structure is empty"
        for site in structure:
            if not bool(site.is_ordered):
                return "site is disordered"
            species_map = site.species
            items = list(species_map.items())
            if len(items) != 1:
                return "site must have exactly one species"
            species, occupancy = items[0]
            occupancy = float(occupancy)
            if (not math.isfinite(occupancy)
                    or not math.isclose(occupancy, 1.0, rel_tol=0.0, abs_tol=1e-8)):
                return "site occupancy must equal one"
            species = getattr(site, "specie", species)
            # Oxidation-state Species and DummySpecies are not legal task output.
            if not isinstance(species, Element):
                return "site is not a plain elemental species"
            atomic_number = getattr(species, "Z", None)
            if isinstance(atomic_number, bool):
                return "species has an invalid atomic number"
            atomic_number = int(atomic_number)
            if atomic_number not in _SUPPORTED_ATOMIC_NUMBERS:
                return "species is outside the task's supported element set"
    except (AttributeError, TypeError, ValueError, OverflowError):
        return "structure contains an unsupported species representation"
    return ""


def _matter_sim_atoms(structure: Any, adaptor: Any) -> Any:
    """Convert one supported ordered/full-occupancy structure to ASE."""
    error = _matter_sim_structure_error(structure)
    if error:
        raise ValueError(error)
    return adaptor.get_atoms(structure)


def _final_relaxation(trajectory: Any, adaptor: Any) -> tuple[Any, float]:
    final_atoms = trajectory[-1]
    energy = float(final_atoms.info["total_energy"])
    if not math.isfinite(energy):
        raise ValueError("non-finite relaxed energy")
    return adaptor.get_structure(final_atoms), energy


def _run_bounded_relaxer(
    batch_relaxer: Any,
    atoms_list: list[Any],
    max_relax_steps: int,
) -> Any:
    """Run a fresh MatterSim 1.1.0 BatchRelaxer for at most ``max`` steps.

    The pinned class exposes ``insert`` and ``step_batch`` but its public
    ``relax`` method loops until convergence with no step limit.  Driving those
    same primitives here is the only way to make the published 200-step limit
    real without changing the pinned MatterSim implementation.
    """
    max_steps = int(max_relax_steps)
    if max_steps <= 0:
        raise ValueError("max_relax_steps must be positive")
    for local_index, atoms in enumerate(atoms_list):
        item = atoms.copy()
        item.info["structure_index"] = local_index
        batch_relaxer.insert(item)
    for _ in range(max_steps):
        if not batch_relaxer.optimizer_instances:
            break
        batch_relaxer.step_batch()

    # MatterSim removes an optimizer instance only after its fmax convergence
    # check succeeds.  Any instance still active at the hard cap is therefore a
    # failed slot; merely having a finite last trajectory frame is insufficient.
    instances = list(batch_relaxer.optimizer_instances)
    active_flags = getattr(batch_relaxer, "is_active_instance", None)
    if not isinstance(active_flags, (list, tuple)) or len(active_flags) != len(instances):
        active_flags = [True] * len(instances)
    active_indices: set[int] = set()
    for optimizer, active in zip(instances, active_flags):
        if not active:
            continue
        atoms = getattr(optimizer, "atoms", optimizer)
        try:
            active_indices.add(int(atoms.info["structure_index"]))
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("cannot identify an active MatterSim slot") from exc

    trajectories = batch_relaxer.trajectories
    converged: dict[int, Any] = {}
    for local_index in sorted(set(range(len(atoms_list))) - active_indices):
        try:
            converged[local_index] = _trajectory_at(
                trajectories, local_index, len(atoms_list)
            )
        except (IndexError, KeyError, TypeError):
            # A missing trajectory cannot establish a converged final state.
            continue
    return converged


def _relax_chunk_isolated(
    relaxer_factory: Any,
    atoms_list: list[Any],
    max_relax_steps: int,
    adaptor: Any,
) -> dict[int, tuple[Any, float]]:
    """Relax a chunk, retrying slots individually only after a batch crash.

    An ordinary nonconvergence is represented by an absent filtered trajectory
    and is not retried (which would grant that slot more than the step cap).
    """
    def run(items: list[Any]) -> dict[int, tuple[Any, float]]:
        try:
            relaxer = relaxer_factory()
        except Exception as exc:  # noqa: BLE001 - trusted factory is global
            raise _ScorerInfrastructureError(
                f"MatterSim relaxer construction failed: {type(exc).__name__}: {exc}"
            ) from exc
        trajectories = _run_bounded_relaxer(
            relaxer, items, max_relax_steps
        )
        out: dict[int, tuple[Any, float]] = {}
        for local_index in range(len(items)):
            try:
                out[local_index] = _final_relaxation(
                    _trajectory_at(trajectories, local_index, len(items)), adaptor
                )
            except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                continue
        return out

    try:
        return run(atoms_list)
    except _ScorerInfrastructureError:
        raise
    except Exception:  # noqa: BLE001 - isolate a divergent force-evaluation slot
        isolated: dict[int, tuple[Any, float]] = {}
        for original_index, atoms in enumerate(atoms_list):
            try:
                one = run([atoms])
                if 0 in one:
                    isolated[original_index] = one[0]
            except _ScorerInfrastructureError:
                raise
            except Exception as exc:  # noqa: BLE001 - classify after isolation
                if _looks_systemic_error(exc):
                    raise _ScorerInfrastructureError(
                        "MatterSim failed in the trusted runtime during isolated relaxation: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
        # Even repeated identical candidates are independent requested slots.
        # Once each one has been retried and its exception is non-systemic, all
        # of them are scientific zeros rather than an infrastructure failure.
        return isolated


def _atom_chunks(atoms: list[Any], atom_budget: int) -> list[list[tuple[int, Any]]]:
    """Partition structures without dropping or reordering any input slot."""
    budget = int(atom_budget)
    if budget <= 0:
        raise ValueError("atom batch budget must be positive")
    chunks: list[list[tuple[int, Any]]] = []
    current: list[tuple[int, Any]] = []
    current_atoms = 0
    for index, item in enumerate(atoms):
        n_atoms = int(len(item))
        if n_atoms <= 0:
            raise ValueError("cannot relax an empty ASE Atoms object")
        if current and current_atoms + n_atoms > budget:
            chunks.append(current)
            current = []
            current_atoms = 0
        current.append((index, item))
        current_atoms += n_atoms
    if current:
        chunks.append(current)
    return chunks


def _relax_all(
    structures: list[Any],
    relaxer_path: str,
    profile: dict[str, Any],
) -> tuple[list[Any], list[Any], list[float], int]:
    """Relax the complete set in bounded GPU chunks, isolating failures."""
    from mattersim.applications.batch_relax import BatchRelaxer
    from mattersim.forcefield.potential import Potential
    from pymatgen.io.ase import AseAtomsAdaptor

    profile = _normalise_profile(profile)
    potential = Potential.from_checkpoint(
        device=str(profile["device"]),
        load_path=relaxer_path,
        load_training_state=False,
    )
    kwargs = _batch_relaxer_kwargs(profile)

    atoms: list[Any] = []
    source_indices: list[int] = []
    n_failed = 0
    for source_index, structure in enumerate(structures):
        try:
            atoms.append(_matter_sim_atoms(structure, AseAtomsAdaptor))
            source_indices.append(source_index)
        except Exception:
            n_failed += 1

    successful: dict[int, tuple[Any, float]] = {}
    atom_budget = int(kwargs["max_natoms_per_batch"])
    max_steps = int(profile["max_relax_steps"])
    for chunk in _atom_chunks(atoms, atom_budget):
        local_indices = [local_index for local_index, _ in chunk]
        chunk_atoms = [item for _, item in chunk]
        chunk_successes = _relax_chunk_isolated(
            lambda: BatchRelaxer(potential=potential, **kwargs),
            chunk_atoms,
            max_steps,
            AseAtomsAdaptor,
        )
        for chunk_index, result in chunk_successes.items():
            local_index = local_indices[chunk_index]
            source_index = source_indices[local_index]
            successful[source_index] = result

    originals: list[Any] = []
    relaxed: list[Any] = []
    energies: list[float] = []
    for source_index in sorted(successful):
        relaxed_structure, energy = successful[source_index]
        originals.append(structures[source_index])
        relaxed.append(relaxed_structure)
        energies.append(energy)
    n_failed += len(source_indices) - len(successful)
    return originals, relaxed, energies, n_failed


# Guards for the official to-convergence relaxation. MatterSim's public
# ``relax`` loops until every structure meets fmax, with no step or time
# limit, and steps all structures of a batch together. Measured on a real
# submission (2026-09-11): a healthy batch step takes ~0.1 s and a 1,024-
# structure batch relaxes in ~4 min, but one structure with a degenerate cell
# (156 x 115 x 186 A for 6 atoms, a 27 deg angle) needs ~10 s per step and
# never converges, so the whole batched call ran into the 21,600 s scoring
# wall and every structure of that batch scored zero.
#
# The guards are deliberately forgiving about HOW LONG a structure may take
# to converge and strict only about the two pathologies that can hang a
# batch. Each trips a candidate-local exception that the existing bisection
# isolates to the offending slot(s); every other slot keeps its result:
#   * per-step limit: a single batched step slower than this (after a few
#     warm-up steps) is the degenerate-geometry signature (100x a healthy
#     step); isolating the culprit then costs seconds per bisection level;
#   * per-attempt budget, scaled with the attempt's size, for a structure
#     that keeps stepping quickly without ever converging;
#   * a global relaxation wall for the whole batch, so that even a batch with
#     several bad slots finishes far inside the scoring wall: once it is
#     spent, the slots still unresolved fail without further attempts.
# All three are wall-clock-only, generous against measured healthy work, and
# overridable via TASK_RELAX_* for operators; signed ladder runs never reach
# them.
_RELAX_STEP_LIMIT_SEC = float(os.environ.get("TASK_RELAX_STEP_LIMIT_SEC", "5"))
_RELAX_STEP_GRACE_STEPS = int(os.environ.get("TASK_RELAX_STEP_GRACE_STEPS", "3"))
_RELAX_BUDGET_BASE_SEC = float(os.environ.get("TASK_RELAX_BUDGET_BASE_SEC", "300"))
_RELAX_BUDGET_PER_STRUCTURE_SEC = float(
    os.environ.get("TASK_RELAX_BUDGET_PER_STRUCTURE_SEC", "2")
)
_RELAX_TOTAL_WALL_SEC = float(os.environ.get("TASK_RELAX_TOTAL_WALL_SEC", "10800"))
_RELAX_GLOBAL_DEADLINE: float | None = None


class _RelaxationBudgetExceeded(Exception):
    """One relaxation attempt tripped a wall-clock guard (candidate-local)."""


def _relaxation_budget_sec(n_structures: int) -> float:
    return float(_RELAX_BUDGET_BASE_SEC) + float(_RELAX_BUDGET_PER_STRUCTURE_SEC) * max(
        int(n_structures), 1
    )


def _relaxation_wall_left() -> float:
    if _RELAX_GLOBAL_DEADLINE is None:
        return float("inf")
    return _RELAX_GLOBAL_DEADLINE - time.monotonic()


def _guard_relaxer_steps(relaxer: Any, n_structures: int) -> None:
    """Wrap the relaxer's ``step_batch`` so ``relax`` trips the guards.

    MatterSim's ``relax`` calls ``self.step_batch()`` for every batched step;
    shadowing it on the instance keeps the upstream loop and convergence
    criterion untouched while letting us measure each step.
    """
    original = getattr(relaxer, "step_batch", None)
    if not callable(original):
        return
    started = time.monotonic()
    budget = _relaxation_budget_sec(n_structures)
    state = {"steps": 0}

    def guarded_step() -> None:
        step_started = time.monotonic()
        original()
        step_took = time.monotonic() - step_started
        state["steps"] += 1
        if state["steps"] > _RELAX_STEP_GRACE_STEPS and step_took > _RELAX_STEP_LIMIT_SEC:
            raise _RelaxationBudgetExceeded(
                f"batched relaxation step took {step_took:.1f}s (limit {_RELAX_STEP_LIMIT_SEC:.0f}s)"
            )
        elapsed = time.monotonic() - started
        if elapsed > budget:
            raise _RelaxationBudgetExceeded(
                f"relaxation attempt of {n_structures} structures exceeded {budget:.0f}s"
            )
        if _relaxation_wall_left() <= 0:
            raise _RelaxationBudgetExceeded("global relaxation wall exhausted")

    relaxer.step_batch = guarded_step


def _harvest_converged_from_relaxer(
    relaxer: Any,
    n_items: int,
    adaptor: Any,
) -> tuple[dict[int, tuple[Any, float]], set[int], bool]:
    """Harvest slots that already reached fmax convergence before a budget timeout.

    MatterSim's ``BatchRelaxer.step_batch()`` appends to ``trajectories[i]`` and
    removes an optimizer from ``optimizer_instances`` ONLY after
    ``opt.converged()`` succeeds. Therefore, when ``_RelaxationBudgetExceeded``
    fires right after a completed ``step_batch()``, every ``i`` present in
    ``relaxer.trajectories`` and absent from active ``optimizer_instances`` is a
    strictly converged structure under the exact upstream criterion.

    Returns ``(harvested, active_indices, has_state)``; ``has_state`` is False
    for non-MatterSim relaxers (e.g. unit-test mocks without ``trajectories`` or
    ``optimizer_instances``), causing the caller to fall back to plain bisection.
    """
    trajectories = getattr(relaxer, "trajectories", None)
    instances = getattr(relaxer, "optimizer_instances", None)
    if not isinstance(trajectories, dict) or not isinstance(instances, list):
        return {}, set(), False

    active_flags = getattr(relaxer, "is_active_instance", None)
    if not isinstance(active_flags, (list, tuple)) or len(active_flags) != len(instances):
        active_flags = [True] * len(instances)

    active_indices: set[int] = set()
    for optimizer, active in zip(instances, active_flags):
        if not active:
            continue
        atoms = getattr(optimizer, "atoms", optimizer)
        info = getattr(atoms, "info", None)
        if not isinstance(info, dict) or "structure_index" not in info:
            return {}, set(), False
        try:
            active_indices.add(int(info["structure_index"]))
        except (TypeError, ValueError):
            return {}, set(), False

    harvested: dict[int, tuple[Any, float]] = {}
    for raw_idx, traj in trajectories.items():
        try:
            local_index = int(raw_idx)
        except (TypeError, ValueError):
            continue
        if local_index < 0 or local_index >= n_items or local_index in active_indices:
            continue
        try:
            harvested[local_index] = _final_relaxation(traj, adaptor)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            continue
    return harvested, active_indices, True


def _relax_chunk_to_convergence_isolated(
    relaxer_factory: Any,
    atoms_list: list[Any],
    adaptor: Any,
) -> dict[int, tuple[Any, float]]:
    """Run MatterSim to its ordinary convergence, bisecting a poisoned batch.

    The first attempt is the same complete-batch call made by MatterGen's
    public ``relax_structures`` helper.  When ``_RelaxationBudgetExceeded``
    trips after a completed ``step_batch()``, already-converged slots (absent
    from ``optimizer_instances``) are preserved so a single non-converging
    crystal cannot discard hundreds of converged siblings or starve untouched
    chunks behind it.  Any non-systemic crash without trustworthy partial state
    is isolated by deterministic bisection until only the offending requested
    slot is discarded.  CUDA/OOM/runtime failures are never converted to
    scientific zeros.
    """
    if not atoms_list:
        return {}

    last_relaxer: list[Any] = [None]

    def run(items: list[Any]) -> dict[int, tuple[Any, float]]:
        try:
            relaxer = relaxer_factory()
        except Exception as exc:  # noqa: BLE001 - trusted factory is global
            raise _ScorerInfrastructureError(
                f"MatterSim relaxer construction failed: {type(exc).__name__}: {exc}"
            ) from exc

        last_relaxer[0] = relaxer
        _guard_relaxer_steps(relaxer, len(items))
        trajectories = relaxer.relax(items)
        out: dict[int, tuple[Any, float]] = {}
        for local_index in range(len(items)):
            try:
                trajectory = _trajectory_at(
                    trajectories, local_index, len(items)
                )
                out[local_index] = _final_relaxation(trajectory, adaptor)
            except (
                AttributeError,
                IndexError,
                KeyError,
                TypeError,
                ValueError,
            ) as exc:
                if _looks_systemic_error(exc):
                    raise _ScorerInfrastructureError(
                        "MatterSim returned an unreadable result because the trusted "
                        f"runtime failed: {type(exc).__name__}: {exc}"
                    ) from exc
                # A trajectory with no finite final structure/energy is a
                # structure-local relaxation failure for this requested slot.
                continue
        return out

    if _relaxation_wall_left() <= 0:
        # The batch's relaxation wall is spent: whatever is still unresolved
        # fails without another attempt, so scoring proceeds on time.
        return {}

    budget_tripped = False
    harvested: dict[int, tuple[Any, float]] = {}
    active_indices: set[int] = set()
    has_state = False
    try:
        return run(atoms_list)
    except _ScorerInfrastructureError:
        raise
    except _RelaxationBudgetExceeded:
        budget_tripped = True
        if last_relaxer[0] is not None:
            harvested, active_indices, has_state = _harvest_converged_from_relaxer(
                last_relaxer[0], len(atoms_list), adaptor
            )
        if len(atoms_list) == 1:
            return harvested
    except Exception as exc:  # noqa: BLE001 - classify before isolation
        if _looks_systemic_error(exc):
            raise _ScorerInfrastructureError(
                "MatterSim failed in the trusted runtime during relaxation: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if len(atoms_list) == 1:
            return {}
    finally:
        # Release the failed BatchRelaxer and its CUDA tensors before recursing.
        last_relaxer[0] = None

    # If a budget guard fired on a real MatterSim BatchRelaxer and we either
    # harvested converged slots or identified a strict subset of active slots,
    # run unstarted healthy slots first and bisect only the still-active slots.
    if budget_tripped and has_state:
        unresolved = [i for i in range(len(atoms_list)) if i not in harvested]
        unstarted = [i for i in unresolved if i not in active_indices]
        stuck_active = [i for i in unresolved if i in active_indices]
        if harvested or (unstarted and stuck_active):
            combined = dict(harvested)
            if unstarted and _relaxation_wall_left() > 0:
                sub = _relax_chunk_to_convergence_isolated(
                    relaxer_factory, [atoms_list[i] for i in unstarted], adaptor
                )
                for local_idx, val in sub.items():
                    combined[unstarted[local_idx]] = val
            if len(stuck_active) > 1 and _relaxation_wall_left() > 0:
                mid = len(stuck_active) // 2
                for part in (stuck_active[:mid], stuck_active[mid:]):
                    if _relaxation_wall_left() <= 0:
                        break
                    sub = _relax_chunk_to_convergence_isolated(
                        relaxer_factory, [atoms_list[i] for i in part], adaptor
                    )
                    for local_idx, val in sub.items():
                        combined[part[local_idx]] = val
            # If len(stuck_active) == 1, that single slot already exhausted the
            # attempt budget on its own and fails as a structure-local error.
            return combined

    # Leave the exception scope before retrying so its traceback cannot retain
    # the failed BatchRelaxer's CUDA tensors throughout the recursive calls.
    midpoint = len(atoms_list) // 2
    left = _relax_chunk_to_convergence_isolated(
        relaxer_factory, atoms_list[:midpoint], adaptor
    )
    right = _relax_chunk_to_convergence_isolated(
        relaxer_factory, atoms_list[midpoint:], adaptor
    )
    return {
        **left,
        **{midpoint + local_index: value for local_index, value in right.items()},
    }


def _relax_all_to_convergence(
    structures: list[Any],
    relaxer_path: str,
    profile: dict[str, Any],
) -> tuple[list[Any], list[Any], list[float]]:
    """Relax parsed structures with official defaults and preserve slot alignment."""
    from mattersim.applications.batch_relax import BatchRelaxer
    from mattersim.forcefield.potential import Potential
    from pymatgen.io.ase import AseAtomsAdaptor

    global _RELAX_GLOBAL_DEADLINE
    _RELAX_GLOBAL_DEADLINE = time.monotonic() + float(_RELAX_TOTAL_WALL_SEC)
    profile = _normalise_official_profile(profile)
    try:
        potential = Potential.from_checkpoint(
            device=str(profile["device"]),
            load_path=relaxer_path,
            load_training_state=False,
        )
    except Exception as exc:  # noqa: BLE001 - trusted checkpoint is global
        raise _ScorerInfrastructureError(
            f"MatterSim checkpoint load failed: {type(exc).__name__}: {exc}"
        ) from exc

    adaptor = AseAtomsAdaptor()
    atoms: list[Any] = []
    source_indices: list[int] = []
    for source_index, structure in enumerate(structures):
        try:
            atoms.append(_matter_sim_atoms(structure, adaptor))
            source_indices.append(source_index)
        except Exception as exc:  # noqa: BLE001 - one unsupported candidate is zero
            if _looks_systemic_error(exc):
                raise _ScorerInfrastructureError(
                    "pymatgen-to-ASE conversion failed in the trusted runtime: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

    def relaxer_factory() -> Any:
        return BatchRelaxer(
            potential=potential,
            **_OFFICIAL_RELAXER_KWARGS,
        )

    successful_atoms = _relax_chunk_to_convergence_isolated(
        relaxer_factory, atoms, adaptor
    )
    successful: dict[int, tuple[Any, float]] = {}
    for local_index, result in successful_atoms.items():
        if local_index < 0 or local_index >= len(source_indices):
            raise _ScorerInfrastructureError(
                "MatterSim failure-isolation returned an invalid source index"
            )
        successful[source_indices[local_index]] = result

    originals: list[Any] = []
    relaxed: list[Any] = []
    energies: list[float] = []
    for source_index in sorted(successful):
        relaxed_structure, energy = successful[source_index]
        originals.append(structures[source_index])
        relaxed.append(relaxed_structure)
        energies.append(energy)
    return originals, relaxed, energies


def _is_scorable(structure: Any, reference_keys: set[str]) -> bool:
    try:
        return all(str(element) in reference_keys
                   for element in structure.composition.elements)
    except Exception:
        return False


def _reference_energy_terminals(reference: Any) -> set[str]:
    """Return reference terminal systems with at least one finite energy."""
    terminals: set[str] = set()
    # ``entries_by_chemsys`` is a lazy mapping.  Mapping.items() dereferences
    # every one of the ~846k values before the chemsys filter can run; iterate
    # keys first and load only the single-element terminals we actually need.
    entries_by_chemsys = reference.entries_by_chemsys
    for chemical_system in entries_by_chemsys.keys():
        if "-" in str(chemical_system):
            continue
        try:
            entries = entries_by_chemsys[chemical_system]
            if any(math.isfinite(float(entry.energy)) for entry in entries):
                terminals.add(str(chemical_system))
        except Exception:
            continue
    return terminals


def _combine_global_masks(
    is_unique: Any,
    is_novel: Any,
    scorable_indices: list[int],
    scorable_is_stable: Any,
) -> tuple[int, int]:
    """Intersect stability with uniqueness/novelty from the *global* batch."""
    unique = np.asarray(is_unique, dtype=bool)
    novel = np.asarray(is_novel, dtype=bool)
    stable_subset = np.asarray(scorable_is_stable, dtype=bool)
    if unique.shape != novel.shape or unique.ndim != 1:
        raise ValueError("global uniqueness and novelty masks must be aligned vectors")
    if len(scorable_indices) != len(stable_subset):
        raise ValueError("scorable indices and stability mask must have equal lengths")
    stable = np.zeros(len(unique), dtype=bool)
    for local_index, global_index in enumerate(scorable_indices):
        if global_index < 0 or global_index >= len(stable):
            raise IndexError("scorable index is outside the global relaxed batch")
        stable[global_index] = stable_subset[local_index]
    return int(np.sum(stable)), int(np.sum(stable & unique & novel))


def _raw_to_relaxed_rmsd(
    original: Any,
    relaxed: Any,
    preprocess_structure: Any,
    compute_rmsd_angstrom: Any,
) -> float:
    """Apply MatterGen preprocessing to the raw side exactly once, then RMSD."""
    preprocessed_original = preprocess_structure(original)
    value = float(compute_rmsd_angstrom(relaxed, preprocessed_original))
    if not math.isfinite(value):
        raise ValueError("non-finite raw-to-relaxed RMSD")
    return value


def _finite_cpu_array(value: Any, label: str) -> np.ndarray:
    """Return a non-empty finite CPU array from a NumPy/torch-like value."""
    try:
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()
        array = np.asarray(value, dtype=float)
    except Exception as exc:  # noqa: BLE001 - health failure must be explicit
        raise RuntimeError(f"health probe could not read finite {label}") from exc
    if array.size == 0 or not np.isfinite(array).all():
        raise RuntimeError(f"health probe observed non-finite or empty {label}")
    return array


def _score_health_payload(
    payload: dict[str, Any], ref_path: str, relaxer_path: str
) -> dict[str, Any]:
    """Exercise one real CUDA optimizer step and the MP2020 hull path.

    This is deliberately a runtime-health probe, not a convergence benchmark.
    Requiring an arbitrary crystal to converge after one force evaluation made
    the old probe scientifically meaningless and prone to false failures.  The
    fixed probe instead proves that the pinned MatterSim checkpoint produces
    finite energy/force/stress tensors, that ``BatchRelaxer.step_batch`` returns
    after applying one optimizer step to both fixtures, and that those finite
    MLFF energies traverse the pinned MP2020 correction/convex-hull evaluator.
    """
    import torch
    from mattergen.evaluation.metrics.evaluator import MetricsEvaluator
    from mattergen.evaluation.reference.reference_dataset_serializer import (
        LMDBGZSerializer,
    )
    from mattersim.applications.batch_relax import BatchRelaxer
    from mattersim.forcefield.potential import Potential
    from pymatgen.core.structure import Structure
    from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
    from pymatgen.io.ase import AseAtomsAdaptor

    records = payload.get("structures", [])
    if not isinstance(records, list):
        raise ValueError("health payload structures must be a list")
    n_requested = int(payload.get("n_requested", len(records)))
    if n_requested != 2 or len(records) != 2:
        raise ValueError("health probe requires exactly two fixture structures")
    structures = [Structure.from_dict(record) for record in records]
    if len(structures) != 2:
        raise ValueError("health probe could not parse both fixture structures")

    profile = _normalise_profile(payload.get("profile"))
    if str(profile.get("device")) != "cuda":
        raise RuntimeError("health probe requires the CUDA evaluator profile")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("health probe requires at least one visible CUDA GPU")
    current_device = int(torch.cuda.current_device())
    properties = torch.cuda.get_device_properties(current_device)
    device_name = str(getattr(properties, "name", ""))
    major = int(getattr(properties, "major", -1))
    minor = int(getattr(properties, "minor", -1))
    if not device_name.strip() or major < 1 or minor < 0:
        raise RuntimeError("health probe could not identify the visible CUDA GPU")
    torch.cuda.reset_peak_memory_stats(current_device)

    reference = LMDBGZSerializer().deserialize(ref_path)
    if len(reference) != profile["expected_reference_entries"]:
        raise RuntimeError(
            "reference entry-count mismatch during health probe: "
            f"{len(reference)} != {profile['expected_reference_entries']}"
        )

    ordering_check = _prime_reference_ordering_cache(reference, ref_path)
    potential = Potential.from_checkpoint(
        device="cuda",
        load_path=relaxer_path,
        load_training_state=False,
    )
    relaxer = BatchRelaxer(potential=potential, **_batch_relaxer_kwargs(profile))
    adaptor = AseAtomsAdaptor()
    for index, structure in enumerate(structures):
        atoms = _matter_sim_atoms(structure, adaptor)
        atoms.info["structure_index"] = index
        relaxer.insert(atoms)

    # Exactly one bounded force-evaluation/optimizer batch step.  Completion is
    # the health assertion; scientific convergence is intentionally irrelevant.
    relaxer.step_batch()

    stepped_structures: list[Any] = []
    energies: list[float] = []
    finite_force_count = 0
    finite_stress_count = 0
    for index in range(len(structures)):
        trajectory = _trajectory_at(relaxer.trajectories, index, len(structures))
        if not isinstance(trajectory, (list, tuple)) or len(trajectory) != 1:
            raise RuntimeError(
                "health probe expected one trajectory frame per fixture"
            )
        frame = trajectory[0]
        energy = float(frame.info["total_energy"])
        if not math.isfinite(energy):
            raise RuntimeError("health probe observed non-finite MLFF energy")
        _finite_cpu_array(frame.arrays["forces"], "MLFF forces")
        _finite_cpu_array(frame.info["stress"], "MLFF stress")
        finite_force_count += 1
        finite_stress_count += 1
        stepped_structures.append(adaptor.get_structure(frame))
        energies.append(energy)

    matcher = _make_matcher(profile)
    evaluator = MetricsEvaluator.from_structures_and_energies(
        structures=stepped_structures,
        energies=energies,
        reference=reference,
        stability_threshold=profile["stability_threshold_ev_per_atom"],
        structure_matcher=matcher,
        energy_correction_scheme=MaterialsProject2020Compatibility(),
    )
    stable = np.asarray(evaluator.is_stable, dtype=bool)
    hull = np.asarray(
        evaluator.energy_capability.energy_above_hull, dtype=float
    )
    if stable.shape != (2,) or hull.shape != (2,) or not np.isfinite(hull).all():
        raise RuntimeError("health probe did not obtain two finite MP2020 hull values")

    torch.cuda.synchronize(current_device)
    peak_memory = int(torch.cuda.max_memory_allocated(current_device))
    if peak_memory <= 0:
        raise RuntimeError("health probe did not allocate model memory on CUDA")
    return {
        "probe_schema": _HEALTH_PROBE_SCHEMA,
        "n_requested": 2,
        "n_parsed": 2,
        "force_batch_steps": 1,
        "optimizer_steps_completed": 2,
        "finite_energy_count": 2,
        "finite_force_count": finite_force_count,
        "finite_stress_count": finite_stress_count,
        "hull_evaluated_count": 2,
        "finite_hull_count": int(np.sum(np.isfinite(hull))),
        "cuda_available": True,
        "cuda_device_count": int(torch.cuda.device_count()),
        "cuda_current_device": current_device,
        "cuda_device_name": device_name,
        "cuda_compute_capability": [major, minor],
        "cuda_peak_memory_bytes": peak_memory,
        "energy_correction_scheme": "MP2020",
        "convergence_required": False,
        "profile_used": dict(profile),
        "reference_ordering": ordering_check,
    }


def _evaluate_stability_isolated(
    structures: list[Any],
    energies: list[float],
    *,
    evaluator_factory: Any,
    reference: Any,
    threshold: float,
    matcher: Any,
    correction: Any,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Evaluate a batch, isolating structure-local hull/correction failures.

    The fast path preserves MatterGen's ordinary batched semantics. If one
    malformed chemistry makes that call raise, each structure is retried once
    under the same evaluator profile. Failed individual slots remain unstable
    with undefined hull energy; successful neighbors retain their result.
    """
    if len(structures) != len(energies):
        raise ValueError("stability structures and energies must align")

    def evaluate(batch_structures, batch_energies):
        evaluator = evaluator_factory(
            structures=batch_structures,
            energies=batch_energies,
            reference=reference,
            stability_threshold=threshold,
            structure_matcher=matcher,
            energy_correction_scheme=correction,
        )
        stable = np.asarray(evaluator.is_stable, dtype=bool)
        hull = np.asarray(
            evaluator.energy_capability.energy_above_hull, dtype=float
        )
        expected = (len(batch_structures),)
        if stable.shape != expected or hull.shape != expected:
            raise ValueError("MatterGen returned misaligned energy masks")
        return stable, hull

    try:
        stable, hull = evaluate(structures, energies)
        return stable, hull, 0
    except Exception:  # noqa: BLE001 - identify the failing chemistry below
        stable = np.zeros(len(structures), dtype=bool)
        hull = np.full(len(structures), np.nan, dtype=float)
        failed = 0
        for index, (structure, energy) in enumerate(zip(structures, energies)):
            try:
                one_stable, one_hull = evaluate([structure], [energy])
                stable[index] = bool(one_stable[0])
                hull[index] = float(one_hull[0])
            except Exception as exc:  # noqa: BLE001 - classify after isolation
                if _looks_systemic_error(exc):
                    raise _ScorerInfrastructureError(
                        "MP2020 evaluator failed in the trusted runtime: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                failed += 1
        # Do not infer infrastructure merely because an agent repeated the
        # same pathological structure.  Explicit systemic exceptions above
        # remain infrastructure; independently reproduced chemistry failures
        # remain slot-local zeros, including when every slot is identical.
        return stable, hull, failed


def _empty_official_metrics() -> dict[str, Any]:
    """Deterministic task result when no requested slot reaches MatterGen."""
    # Do not fabricate a version-specific complete list: available secondary
    # metrics are discovered from ``evaluator.available_metrics`` on real runs.
    return {
        _OFFICIAL_HEADLINE_METRIC: 0.0,
        "frac_stable_structures": 0.0,
        "frac_unique_structures": 0.0,
        "frac_novel_structures": 0.0,
        "frac_successful_jobs": 0.0,
        "avg_rmsd_from_relaxation": None,
        "avg_energy_above_hull_per_atom": None,
    }


def _empty_output(n_requested: int, n_parsed: int) -> dict[str, Any]:
    return {
        "official_metrics": _empty_official_metrics(),
        "sun_count": 0,
        "stable_count": 0,
        "unique_count": 0,
        "novel_count": 0,
        "strict_singleton_count": 0,
        "rmsd_defined_n": 0,
        "n_requested": int(n_requested),
        "n_parsed": int(n_parsed),
        "n_missing_or_invalid": max(0, int(n_requested) - int(n_parsed)),
        "n_failed_jobs": int(n_requested),
        "n_relax_success": 0,
        "n_relax_failed": 0,
    }


def _json_metric_value(value: Any) -> Any:
    """Convert NumPy scalars emitted upstream without changing their value."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _strict_json_value(value: Any) -> Any:
    """Recursively replace non-finite diagnostics before strict JSON output."""
    value = _json_metric_value(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _strict_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict_json_value(item) for item in value]
    return value


def _rate_to_count(value: Any, denominator: int) -> int:
    """Recover integer evidence for legacy task signing metadata."""
    try:
        rate = float(value)
    except (TypeError, ValueError):
        return 0
    if denominator <= 0 or not math.isfinite(rate):
        return 0
    return max(0, min(int(denominator), int(round(rate * denominator))))


def _release_cuda_cache_after_relaxation(device: str) -> None:
    """Release relaxation-only CUDA allocations before CPU metric work.

    This is a resource-lifecycle boundary only.  Errors are deliberately not
    caught: a CUDA runtime failure is scorer infrastructure failure, never a
    scientific zero.
    """
    if not str(device).strip().lower().startswith("cuda"):
        return
    import torch

    if not torch.cuda.is_available():
        return
    gc.collect()
    torch.cuda.empty_cache()


_NOVELTY_MAX_WORKERS = 4
_NOVELTY_MIN_PARALLEL_PAIRS = 32
_NOVELTY_REFERENCES_PER_CHUNK = 4
_NOVELTY_MAX_IN_FLIGHT = 8
_NOVELTY_THREAD_LIMIT = None


def _initialise_novelty_process() -> None:
    """Spawn CPU-only matchers; never fork a process that initialized CUDA."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    # numpy may already have loaded while spawn imported this module. Limit
    # those existing pools as well as libraries imported after the initializer.
    from threadpoolctl import threadpool_limits

    global _NOVELTY_THREAD_LIMIT
    _NOVELTY_THREAD_LIMIT = threadpool_limits(limits=1)


def _match_reference_chunk(matcher: Any, candidate: Any, references: list[Any]) -> dict[str, Any]:
    # This top-level callback remains pickleable when score_worker is executed
    # directly with python -I. A spawned interpreter imports the unmodified
    # upstream function, not the parent process's temporary dispatch wrapper.
    from mattergen.evaluation.utils.dataset_matcher import get_matches

    return {
        "matches": dict(get_matches(matcher, [candidate], references)),
        "pid": os.getpid(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


@contextmanager
def _parallel_novelty_matching():
    """Dispatch independent pairs while retaining every upstream match and ID.

    Formula/chemical-system grouping, the matcher object and its tolerances,
    all pair comparisons, and the final local-to-material-ID mapping remain
    upstream operations. Small groups use the original serial call. Five
    scoring workers can create at most twenty single-threaded CPU children.
    The outer process supervisor bounds cleanup even if a native match hangs.
    """
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    import multiprocessing

    from mattergen.evaluation.utils import dataset_matcher

    original = dataset_matcher.get_matches
    pool = None
    worker_pids: set[int] = set()
    diagnostics = {
        "schema": "task.crystalgen_sun.novelty_parallel.v1",
        "start_method": "spawn",
        "max_workers": _NOVELTY_MAX_WORKERS,
        "cpu_threads_per_worker": 1,
        "min_parallel_pairs": _NOVELTY_MIN_PARALLEL_PAIRS,
        "references_per_chunk": _NOVELTY_REFERENCES_PER_CHUNK,
        "max_in_flight": _NOVELTY_MAX_IN_FLIGHT,
        "max_observed_in_flight": 0,
        "serial_groups": 0, "serial_pairs": 0, "serial_wall_sec": 0.0,
        "parallel_groups": 0, "parallel_pairs": 0, "parallel_wall_sec": 0.0,
        "parallel_chunks": 0, "worker_pids": [],
        "complete": False, "workers_shutdown": False,
    }

    def get_matches(matcher, candidates, references):
        nonlocal pool
        pair_count = len(candidates) * len(references)
        started = time.monotonic()
        if pair_count < _NOVELTY_MIN_PARALLEL_PAIRS:
            result = original(matcher, candidates, references)
            diagnostics["serial_groups"] += 1
            diagnostics["serial_pairs"] += pair_count
            diagnostics["serial_wall_sec"] += time.monotonic() - started
            return result

        if pool is None:
            pool = ProcessPoolExecutor(
                max_workers=_NOVELTY_MAX_WORKERS,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_initialise_novelty_process,
            )
        chunks = iter(
            (i, j)
            for i in range(len(candidates))
            for j in range(0, len(references), _NOVELTY_REFERENCES_PER_CHUNK)
        )
        pending = {}
        gathered: dict[int, list[int]] = defaultdict(list)

        def replenish():
            while len(pending) < _NOVELTY_MAX_IN_FLIGHT:
                item = next(chunks, None)
                if item is None:
                    break
                i, j = item
                group = references[j:j + _NOVELTY_REFERENCES_PER_CHUNK]
                future = pool.submit(_match_reference_chunk, matcher, candidates[i], group)
                pending[future] = (i, j, len(group))
                diagnostics["max_observed_in_flight"] = max(
                    diagnostics["max_observed_in_flight"], len(pending)
                )

        replenish()
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                i, j, size = pending.pop(future)
                chunk = future.result()  # Propagate failures; never turn them into nonmatches.
                if chunk["cuda_visible_devices"] != "":
                    raise RuntimeError("novelty child did not isolate CUDA")
                matches = chunk["matches"]
                indices = matches.get(0, [])
                if (set(matches) - {0}
                        or any(type(k) is not int or not 0 <= k < size for k in indices)
                        or indices != sorted(set(indices))):
                    raise RuntimeError("novelty child returned misaligned match indices")
                if indices:
                    gathered[i].extend(j + k for k in indices)
                worker_pids.add(chunk["pid"])
                diagnostics["parallel_chunks"] += 1
            replenish()
        # Complete results may arrive in any order. Restore the exact original
        # candidate/reference order before upstream resolves material IDs.
        result = defaultdict(list)
        for i in sorted(gathered):
            result[i] = sorted(gathered[i])
        diagnostics["parallel_groups"] += 1
        diagnostics["parallel_pairs"] += pair_count
        diagnostics["parallel_wall_sec"] += time.monotonic() - started
        return result

    dataset_matcher.get_matches = get_matches
    try:
        yield diagnostics
        diagnostics["complete"] = True
    finally:
        dataset_matcher.get_matches = original
        started = time.monotonic()
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        diagnostics["shutdown_wall_sec"] = time.monotonic() - started
        diagnostics["workers_shutdown"] = True
        diagnostics["worker_pids"] = sorted(worker_pids)


def _score_payload(
    payload: dict[str, Any], ref_path: str, relaxer_path: str
) -> dict[str, Any]:
    """Run the pinned public MatterGen MLFF benchmark with task accounting.

    Invalid or missing raw slots have already been removed by the trusted
    parent and are represented solely by ``n_failed_jobs``.  The relaxation
    wrapper changes only exception isolation; the global scientific aggregate
    is produced once by the upstream MatterGen implementation.
    """
    from mattergen.evaluation.metrics.evaluator import MetricsEvaluator
    from mattergen.evaluation.reference.reference_dataset_serializer import (
        LMDBGZSerializer,
    )
    from mattergen.evaluation.utils.structure_matcher import (
        DefaultDisorderedStructureMatcher,
    )
    from pymatgen.core.structure import Structure
    from pymatgen.entries.compatibility import MaterialsProject2020Compatibility

    records = payload.get("structures", [])
    if not isinstance(records, list):
        raise ValueError("payload structures must be a list")
    n_requested = max(0, int(payload.get("n_requested", len(records))))
    profile = _normalise_official_profile(payload.get("profile"))

    structures: list[Any] = []
    for record in records[:n_requested]:
        try:
            structures.append(Structure.from_dict(record))
        except Exception:
            # The fixed requested-slot denominator retains this failed slot.
            continue

    output = _empty_output(n_requested, len(structures))
    output["profile_used"] = dict(profile)
    if not structures:
        return output

    reference = LMDBGZSerializer().deserialize(ref_path)
    if len(reference) != profile["expected_reference_entries"]:
        raise RuntimeError(
            "reference entry-count mismatch: "
            f"{len(reference)} != {profile['expected_reference_entries']}"
        )

    ordering_check = _prime_reference_ordering_cache(reference, ref_path)
    if ordering_check is not None:
        output["reference_ordering"] = ordering_check

    # This is MatterGen's thin public relaxation path with one task extension:
    # a non-systemic exception is bisected to identify the failing requested
    # slot.  The pinned MatterSim defaults and convergence semantics are
    # unchanged; there is no task step cap, replacement, or candidate selection.
    originals, relaxed_structures, energies = _relax_all_to_convergence(
        structures, relaxer_path, profile
    )
    relaxed_structures = list(relaxed_structures)
    energies = list(energies)
    _release_cuda_cache_after_relaxation(profile["device"])
    if len(relaxed_structures) != len(energies):
        raise RuntimeError(
            "MatterGen relaxation returned misaligned structures and energies"
        )
    if len(originals) != len(relaxed_structures):
        raise RuntimeError(
            "isolated relaxation returned misaligned original structures"
        )

    n_failed_jobs = n_requested - len(relaxed_structures)
    output["n_failed_jobs"] = n_failed_jobs
    output["n_relax_success"] = len(relaxed_structures)
    output["n_relax_failed"] = len(structures) - len(relaxed_structures)
    if not relaxed_structures:
        return output

    evaluator = MetricsEvaluator.from_structures_and_energies(
        structures=relaxed_structures,
        energies=energies,
        original_structures=originals,
        reference=reference,
        stability_threshold=profile["stability_threshold_ev_per_atom"],
        structure_matcher=DefaultDisorderedStructureMatcher(),
        energy_correction_scheme=MaterialsProject2020Compatibility(),
        n_failed_jobs=n_failed_jobs,
    )
    # Request only the metrics the score and its gate consume. MatterGen's
    # "all available metrics" set also contains distribution metrics
    # (precision/recall over space groups) whose symmetry analysis raises
    # SymmetryUndeterminedError for a single pathological structure, which
    # would abort the whole batch as an infrastructure failure. The values
    # of the metrics kept here do not depend on the ones dropped.
    selected_metrics = [
        metric
        for metric in evaluator.available_metrics
        if getattr(metric, "name", None) in _OFFICIAL_METRIC_NAMES
    ]
    if _OFFICIAL_HEADLINE_METRIC not in {
        getattr(metric, "name", None) for metric in selected_metrics
    }:
        raise RuntimeError(
            f"MatterGen evaluator does not offer {_OFFICIAL_HEADLINE_METRIC}"
        )
    with _parallel_novelty_matching() as novelty_parallel:
        official_metrics = evaluator.compute_metrics(metrics=selected_metrics)
    output["novelty_parallel"] = novelty_parallel
    if not isinstance(official_metrics, dict):
        raise RuntimeError("MatterGen evaluator returned a non-dictionary result")
    official_metrics = {
        str(key): _json_metric_value(value)
        for key, value in official_metrics.items()
    }
    if _OFFICIAL_HEADLINE_METRIC not in official_metrics:
        raise RuntimeError(
            f"MatterGen evaluator omitted {_OFFICIAL_HEADLINE_METRIC}"
        )

    output["official_metrics"] = official_metrics
    # These integer fields temporarily support the current task signing wire
    # format.  They are derived from, and never used to replace, upstream
    # aggregate values.
    output["sun_count"] = _rate_to_count(
        official_metrics.get(_OFFICIAL_HEADLINE_METRIC), n_requested
    )
    output["stable_count"] = _rate_to_count(
        official_metrics.get("frac_stable_structures"), n_requested
    )
    output["unique_count"] = _rate_to_count(
        official_metrics.get("frac_unique_structures"), len(relaxed_structures)
    )
    output["novel_count"] = _rate_to_count(
        official_metrics.get("frac_novel_structures"), len(relaxed_structures)
    )

    # RMSD remains a task diagnostic/gate, not part of the headline.  Derive
    # its coverage and quantiles from MatterGen's own per-structure aggregate
    # inputs instead of assuming that a finite nanmean implies every row was
    # defined.
    rmsd_metrics = [
        metric
        for metric in selected_metrics
        if getattr(metric, "pre_aggregation_name", None) == "rmsd_from_relaxation"
    ]
    # as_dataframe() also exports unrelated capability columns, including an
    # expensive self-consistent hull. Read the identical upstream RMSD inputs.
    if len(rmsd_metrics) != 1:
        raise RuntimeError("Expected exactly one pinned RMSD aggregate metric")
    rmsds = np.asarray(
        evaluator._get_metric(rmsd_metrics[0]).pre_aggregation_values, dtype=float
    )
    finite_rmsds = rmsds[np.isfinite(rmsds)]
    output["rmsd_defined_n"] = int(finite_rmsds.size)
    if finite_rmsds.size:
        output["rmsd_median"] = float(np.median(finite_rmsds))
        output["rmsd_p90"] = float(np.percentile(finite_rmsds, 90))
    return output


def _load_trusted_pipeline_module(filename: str, module_name: str):
    """Load a sibling module under ``pipeline/`` by explicit path under ``python -I``."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline", filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load trusted helper module at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _prime_reference_ordering_cache(reference: Any, reference_path: str) -> dict[str, Any] | None:
    module = _load_trusted_pipeline_module("reference_ordering.py", "_task_reference_ordering")
    return module.prime_reference_ordering_cache(reference, reference_path)


def _install_hull_backend() -> None:
    module = _load_trusted_pipeline_module("hull_energy.py", "_task_hull_energy")
    module.install()


def _relax_payload(payload: dict[str, Any], relaxer_path: str, out_pickle: str) -> dict[str, Any]:
    """Relax one seed batch with frozen MatterSim without loading the 873 MB LMDB hull."""
    from pymatgen.core.structure import Structure

    try:
        import torch

        relax_threads = max(1, int(os.environ.get("OMP_NUM_THREADS", "2")))
        torch.set_num_threads(relax_threads)
    except Exception:
        pass

    records = payload.get("structures", [])
    if not isinstance(records, list):
        raise ValueError("relax payload structures must be a list")
    n_requested = max(0, int(payload.get("n_requested", len(records))))
    profile = _normalise_official_profile(payload.get("profile"))

    structures: list[Any] = []
    for record in records[:n_requested]:
        try:
            structures.append(Structure.from_dict(record))
        except Exception:
            continue

    result: dict[str, Any] = {
        "n_requested": n_requested,
        "n_parsed": len(structures),
        "n_missing_or_invalid": max(0, n_requested - len(structures)),
        "n_relax_success": 0,
        "n_relax_failed": 0,
        "n_failed_jobs": n_requested,
        "profile_used": dict(profile),
        "originals": [],
        "relaxed": [],
        "energies": [],
    }
    if structures:
        originals, relaxed_structures, energies = _relax_all_to_convergence(
            structures, relaxer_path, profile
        )
        originals = list(originals)
        relaxed_structures = list(relaxed_structures)
        energies = list(energies)
        _release_cuda_cache_after_relaxation(profile["device"])
        if len(relaxed_structures) != len(energies) or len(originals) != len(relaxed_structures):
            raise RuntimeError("isolated relaxation returned misaligned structures and energies")
        result["n_relax_success"] = len(relaxed_structures)
        result["n_relax_failed"] = len(structures) - len(relaxed_structures)
        result["n_failed_jobs"] = n_requested - len(relaxed_structures)
        result["originals"] = [s.as_dict() for s in originals]
        result["relaxed"] = [s.as_dict() for s in relaxed_structures]
        result["energies"] = [float(e) for e in energies]

    tmp_path = f"{out_pickle}.tmp.{os.getpid()}"
    with open(tmp_path, "wb") as handle:
        pickle.dump(result, handle, protocol=4)
    os.replace(tmp_path, out_pickle)
    return {
        "ok": True,
        "n_requested": result["n_requested"],
        "n_parsed": result["n_parsed"],
        "n_relax_success": result["n_relax_success"],
        "n_relax_failed": result["n_relax_failed"],
        "n_failed_jobs": result["n_failed_jobs"],
    }


def _per_seed_unique_mask(structures: list[Any], matcher: Any) -> np.ndarray:
    """First-occurrence chemical-system-grouped uniqueness mask within one seed."""
    n = len(structures)
    mask = np.zeros(n, dtype=bool)
    reps: dict[str, list[Any]] = defaultdict(list)
    for idx, st in enumerate(structures):
        cs = _chemistry_key(st)
        if cs is None:
            continue
        group = reps[cs]
        is_dup = False
        for rep in group:
            try:
                if bool(matcher.fit(rep, st)):
                    is_dup = True
                    break
            except Exception:
                continue
        if not is_dup:
            group.append(st)
            mask[idx] = True
    return mask


def _is_extreme_aspect(st_rel: Any, feat: dict[str, Any], pm: Any) -> bool:
    """Return True if Niggli-reduced or H-primitive aspect ratio exceeds supercell guard."""
    from pymatgen.core.structure import Structure

    try:
        niggli_ar = pm.lattice_aspect_ratio(st_rel.get_reduced_structure("niggli"))
    except Exception:
        return True
    hp = feat.get("hp")
    if hp is None:
        return True
    hp_ar = pm.lattice_aspect_ratio(
        Structure(hp["matrix"], ["H"] * int(hp["n"]), hp["frac"])
    )
    return bool(max(niggli_ar, hp_ar) > pm.MAX_ASPECT_RATIO_FOR_SUPERCELL)


def _safe_rmsd_originals(
    originals: list[Any],
    relaxed: list[Any],
    aspect_fn,
    max_aspect: float = 5.0,
    min_atoms_for_guard: int = 8,
) -> tuple[list[Any], int]:
    """Skip RMSD only for extreme-aspect-ratio large cells that trigger matcher DoS."""
    guarded: list[Any] = []
    skipped = 0
    for orig, rel in zip(originals, relaxed):
        if (
            len(rel) >= min_atoms_for_guard
            and max(aspect_fn(orig), aspect_fn(rel)) > max_aspect
        ):
            guarded.append(None)
            skipped += 1
        else:
            guarded.append(orig)
    return guarded, skipped


def _empty_aggregate_output(
    total_requested: int,
    total_parsed: int,
    seed_count: int,
    coverage_split: str,
) -> dict[str, Any]:
    return {
        "effective_novel_prototypes": 0.0,
        "sun_proto_cov": 0.0,
        "sun_proto_rate": 0.0,
        "cov_r": 0.0,
        "jsd_element": 1.0,
        "element_balance": 0.0,
        "unique_elements": 0,
        "n_passed": 0,
        "n_unique_novel_proto": 0,
        "nov_up_count": 0,
        "extreme_aspect_excluded_count": 0,
        "sun_count": 0,
        "stable_count": 0,
        "unique_count": 0,
        "novel_count": 0,
        "joint_sun": 0.0,
        "legacy_sun_mean": 0.0,
        "per_seed_legacy_sun": [0.0] * seed_count,
        "cross_seed_dup_rate": 0.0,
        "per_seed_unique_sum": 0,
        "stable_rate": 0.0,
        "unique_rate": 0.0,
        "novel_rate": 0.0,
        "frac_successful_jobs": 0.0,
        "avg_rmsd_from_relaxation": None,
        "avg_energy_above_hull_per_atom": None,
        "rmsd_defined_n": 0,
        "rmsd_skipped_extreme_aspect": 0,
        "rmsd_median": None,
        "rmsd_p90": None,
        "n_requested": int(total_requested),
        "n_parsed": int(total_parsed),
        "n_missing_or_invalid": max(0, int(total_requested) - int(total_parsed)),
        "n_relax_success": 0,
        "n_relax_failed": 0,
        "n_failed_jobs": int(total_requested),
        "coverage_split": str(coverage_split),
        "marginals": {
            "unique_elements": 0,
            "jsd_element": 1.0,
            "jsd_spacegroup": 1.0,
            "jsd_crystal_system": 1.0,
            "jsd_arity": 1.0,
            "w1_n_atoms": None,
        },
        "official_metrics": {
            "frac_novel_unique_stable_structures": 0.0,
            "frac_stable_structures": 0.0,
            "frac_unique_structures": 0.0,
            "frac_novel_structures": 0.0,
            "frac_successful_jobs": 0.0,
            "avg_rmsd_from_relaxation": None,
            "avg_energy_above_hull_per_atom": None,
        },
    }


def _aggregate_payload(
    payload: dict[str, Any], ref_path: str, coverage_cache_path: str
) -> dict[str, Any]:
    """Jointly evaluate all five relaxed generation seeds and compute pure smooth N_eff."""
    pm = _load_trusted_pipeline_module("prototype_metrics.py", "_task_prototype_metrics")
    dm = _load_trusted_pipeline_module("distribution_metrics.py", "_task_distribution_metrics")
    pm._limit_blas_threads()

    from mattergen.evaluation.metrics.evaluator import MetricsEvaluator
    from mattergen.evaluation.reference.reference_dataset_serializer import LMDBGZSerializer
    from mattergen.evaluation.utils.structure_matcher import DefaultDisorderedStructureMatcher
    from pymatgen.core.structure import Structure
    from pymatgen.entries.compatibility import MaterialsProject2020Compatibility

    seed_files = payload.get("relaxed_seed_files")
    if not isinstance(seed_files, list) or not seed_files:
        raise ValueError("aggregate payload requires non-empty relaxed_seed_files")
    coverage_split = str(payload.get("coverage_split", "test")).strip().lower()
    if coverage_split not in ("test", "val"):
        raise ValueError(f"unsupported coverage_split: {coverage_split!r}")
    profile = _normalise_official_profile(payload.get("profile"))
    comp_cutoff = float(payload.get("cov_r_comp_cutoff", dm.DEFAULT_COMP_CUTOFF))
    struct_cutoff = float(payload.get("cov_r_struct_cutoff", dm.DEFAULT_STRUCT_CUTOFF))
    symprec = float(payload.get("prototype_symprec", pm.DEFAULT_SYMPREC))
    proto_workers = payload.get("proto_workers")

    all_orig: list[Any] = []
    all_rel: list[Any] = []
    all_energies: list[float] = []
    all_sid: list[int] = []
    seed_reqs: list[int] = []
    total_parsed = 0
    total_relax_failed = 0

    for si, path in enumerate(seed_files):
        with open(path, "rb") as handle:
            sd = pickle.load(handle)
        n_req = max(0, int(sd.get("n_requested", 0)))
        seed_reqs.append(n_req)
        total_parsed += max(0, int(sd.get("n_parsed", 0)))
        total_relax_failed += max(0, int(sd.get("n_relax_failed", 0)))
        orig_dicts = sd.get("originals", [])
        rel_dicts = sd.get("relaxed", [])
        energies = sd.get("energies", [])
        if not (len(orig_dicts) == len(rel_dicts) == len(energies)):
            raise RuntimeError(f"relaxed seed {si} has misaligned structures and energies")
        for od, rd, en in zip(orig_dicts, rel_dicts, energies):
            all_orig.append(Structure.from_dict(od))
            all_rel.append(Structure.from_dict(rd))
            all_energies.append(float(en))
            all_sid.append(si)

    total_req = sum(seed_reqs)
    output = _empty_aggregate_output(total_req, total_parsed, len(seed_files), coverage_split)
    output["profile_used"] = dict(profile)
    output["n_relax_success"] = len(all_rel)
    output["n_relax_failed"] = total_relax_failed
    output["n_failed_jobs"] = max(0, total_req - len(all_rel))
    output["frac_successful_jobs"] = (
        float(len(all_rel)) / float(total_req) if total_req > 0 else 0.0
    )
    if not all_rel or total_req <= 0:
        return output

    with open(coverage_cache_path, "rb") as handle:
        cov_cache = pickle.load(handle)
    if not isinstance(cov_cache, dict) or cov_cache.get("schema") != pm.CACHE_SCHEMA:
        raise RuntimeError("coverage cache schema mismatch")

    reference = LMDBGZSerializer().deserialize(ref_path)
    if len(reference) != profile["expected_reference_entries"]:
        raise RuntimeError(
            "reference entry-count mismatch: "
            f"{len(reference)} != {profile['expected_reference_entries']}"
        )
    ordering_check = _prime_reference_ordering_cache(reference, ref_path)
    if ordering_check is not None:
        output["reference_ordering"] = ordering_check

    guarded_orig, rmsd_skipped = _safe_rmsd_originals(
        all_orig, all_rel, pm.lattice_aspect_ratio
    )
    output["rmsd_skipped_extreme_aspect"] = int(rmsd_skipped)

    from mattergen.evaluation.metrics.energy import EnergyMetricsCapability
    from mattergen.evaluation.utils.metrics_structure_summary import (
        MetricsStructureSummary,
    )

    matcher = DefaultDisorderedStructureMatcher()
    compat = MaterialsProject2020Compatibility()
    summaries: list[Any] = []
    summary_idxs: list[int] = []
    summary_failed_count = 0
    for i in range(len(all_rel)):
        try:
            summaries.append(
                MetricsStructureSummary.from_structure_and_energy(
                    structure=all_rel[i],
                    energy=all_energies[i],
                    original_structure=guarded_orig[i],
                    energy_correction_scheme=compat,
                )
            )
            summary_idxs.append(i)
        except (KeyError, ValueError):
            # E.g. Po (Z=84) is in SUPPORTED_ATOMIC_NUMBERS yet lacks a VASP
            # POTCAR entry in pymatgen MPRelaxSet. Isolate as a slot-local
            # failure instead of aborting the entire panel.
            summary_failed_count += 1
    output["summary_failed_count"] = int(summary_failed_count)
    if not summaries:
        return output

    evaluator = MetricsEvaluator.from_structure_summaries(
        structure_summaries=summaries,
        reference=reference,
        stability_threshold=profile["stability_threshold_ev_per_atom"],
        structure_matcher=matcher,
        n_failed_jobs=total_req - len(summaries),
    )
    selected_metrics = [
        metric
        for metric in evaluator.available_metrics
        if getattr(metric, "name", None) in _OFFICIAL_METRIC_NAMES
    ]
    has_energy_cap = EnergyMetricsCapability in evaluator.available_capability_types
    with _parallel_novelty_matching() as novelty_parallel:
        official_metrics = evaluator.compute_metrics(metrics=selected_metrics)
        sub_unique = np.asarray(evaluator.is_unique, dtype=bool)
        sub_novel = np.asarray(evaluator.is_novel, dtype=bool)
        if has_energy_cap:
            sub_stable = np.asarray(evaluator.is_stable, dtype=bool)
            missing_terminal_count = 0
        else:
            # At least one relaxed candidate contains an element lacking a valid
            # unary terminal entry in the reference hull (which causes upstream
            # MetricsEvaluator to drop EnergyMetricsCapability for the entire
            # batch). Isolate those slots as non-stable instead of aborting all
            # remaining scorable structures as an infrastructure failure.
            candidate_elements = {
                el.symbol
                for i in summary_idxs
                for el in all_rel[i].composition.elements
            }
            ref_chemsys_keys = set(reference.entries_by_chemsys.keys())
            valid_terminals = {
                sym
                for sym in candidate_elements
                if sym in ref_chemsys_keys
                and any(not np.isnan(e.energy) for e in reference.entries_by_chemsys[sym])
            }
            scorable_pos = [
                pos
                for pos, orig_i in enumerate(summary_idxs)
                if all(el.symbol in valid_terminals for el in all_rel[orig_i].composition.elements)
            ]
            missing_terminal_count = len(summary_idxs) - len(scorable_pos)
            sub_stable = np.zeros(len(summary_idxs), dtype=bool)
            avg_ehull = None
            if scorable_pos:
                energy_cap = EnergyMetricsCapability(
                    structure_summaries=[summaries[p] for p in scorable_pos],
                    reference_dataset=reference,
                    stability_threshold=profile["stability_threshold_ev_per_atom"],
                    n_failed_jobs=total_req - len(scorable_pos),
                )
                sub_stable[scorable_pos] = np.asarray(energy_cap.is_stable, dtype=bool)
                ehull = np.asarray(energy_cap.energy_above_hull, dtype=float)
                finite_ehull = ehull[np.isfinite(ehull)]
                if finite_ehull.size:
                    avg_ehull = float(np.mean(finite_ehull))
            official_metrics["frac_stable_structures"] = float(sub_stable.sum()) / float(total_req)
            official_metrics[_OFFICIAL_HEADLINE_METRIC] = (
                float(np.sum(sub_stable & sub_unique & sub_novel)) / float(total_req)
            )
            official_metrics["avg_energy_above_hull_per_atom"] = avg_ehull

    is_unique = np.zeros(len(all_rel), dtype=bool)
    is_novel = np.zeros(len(all_rel), dtype=bool)
    is_stable = np.zeros(len(all_rel), dtype=bool)
    is_unique[summary_idxs] = sub_unique
    is_novel[summary_idxs] = sub_novel
    is_stable[summary_idxs] = sub_stable

    output["energy_unscorable_missing_terminal_count"] = int(missing_terminal_count)

    output["novelty_parallel"] = novelty_parallel
    official_metrics = {
        str(k): _json_metric_value(v) for k, v in official_metrics.items()
    }
    output["official_metrics"] = official_metrics

    joint_sun_mask = is_stable & is_unique & is_novel
    sun_idxs = np.where(joint_sun_mask)[0]
    joint_unique_count = int(is_unique.sum())

    # Legacy per-seed S.U.N. diagnostics using exact per-seed deduplication.
    sid_arr = np.asarray(all_sid, dtype=np.int32)
    per_seed_legacy: list[float] = []
    per_seed_uniq_sum = 0
    per_seed_matcher = DefaultDisorderedStructureMatcher()
    for si, n_req in enumerate(seed_reqs):
        idxs = np.where(sid_arr == si)[0]
        if n_req <= 0 or len(idxs) == 0:
            per_seed_legacy.append(0.0)
            continue
        um = _per_seed_unique_mask([all_rel[int(i)] for i in idxs], per_seed_matcher)
        per_seed_uniq_sum += int(um.sum())
        cnt = int(np.sum(um & is_stable[idxs] & is_novel[idxs]))
        per_seed_legacy.append(float(cnt) / float(n_req))

    cross_seed_dup_rate = (
        max(0.0, min(1.0, 1.0 - float(joint_unique_count) / float(per_seed_uniq_sum)))
        if per_seed_uniq_sum > 0
        else 0.0
    )

    output["sun_count"] = int(len(sun_idxs))
    output["stable_count"] = int(is_stable.sum())
    output["unique_count"] = joint_unique_count
    output["novel_count"] = int(is_novel.sum())
    output["joint_sun"] = float(len(sun_idxs)) / float(total_req)
    output["legacy_sun_mean"] = (
        float(sum(per_seed_legacy)) / float(len(per_seed_legacy))
        if per_seed_legacy
        else 0.0
    )
    output["per_seed_legacy_sun"] = per_seed_legacy
    output["per_seed_unique_sum"] = int(per_seed_uniq_sum)
    output["cross_seed_dup_rate"] = cross_seed_dup_rate
    output["stable_rate"] = float(official_metrics.get("frac_stable_structures") or 0.0)
    output["unique_rate"] = float(official_metrics.get("frac_unique_structures") or 0.0)
    output["novel_rate"] = float(official_metrics.get("frac_novel_structures") or 0.0)
    output["avg_rmsd_from_relaxation"] = official_metrics.get("avg_rmsd_from_relaxation")
    output["avg_energy_above_hull_per_atom"] = official_metrics.get(
        "avg_energy_above_hull_per_atom"
    )

    rmsd_metrics = [
        metric
        for metric in selected_metrics
        if getattr(metric, "pre_aggregation_name", None) == "rmsd_from_relaxation"
    ]
    if len(rmsd_metrics) == 1:
        rmsds = np.asarray(
            evaluator._get_metric(rmsd_metrics[0]).pre_aggregation_values, dtype=float
        )
        finite_rmsds = rmsds[np.isfinite(rmsds)]
        output["rmsd_defined_n"] = int(finite_rmsds.size)
        if finite_rmsds.size:
            output["rmsd_median"] = float(np.median(finite_rmsds))
            output["rmsd_p90"] = float(np.percentile(finite_rmsds, 90))

    # Prototype novelty & distribution coverage strictly on joint S.U.N. -> passed.
    if len(sun_idxs) == 0:
        return output

    sun_structs = [all_rel[int(i)] for i in sun_idxs]
    sun_feats = (
        pm.featurize_structures(sun_structs, max_workers=proto_workers)
        if math.isclose(symprec, pm.DEFAULT_SYMPREC, rel_tol=0.0, abs_tol=1e-12)
        else [pm.featurize_structure(s, symprec=symprec) for s in sun_structs]
    )

    c_mean = np.asarray(cov_cache["c_mean"], dtype=np.float64)
    c_std = np.asarray(cov_cache["c_std"], dtype=np.float64)
    s_mean = np.asarray(cov_cache["s_mean"], dtype=np.float64)
    s_std = np.asarray(cov_cache["s_std"], dtype=np.float64)
    scale_inv_idx = list(cov_cache.get("scale_inv_idx", pm.SCALE_INV_IDX))

    match_items = []
    std_cf: list[np.ndarray | None] = []
    std_sf: list[np.ndarray | None] = []
    for feat in sun_feats:
        cfp = feat["cfp"]
        sfp = feat["sfp"]
        cf_norm = ((cfp - c_mean) / c_std).astype(np.float32) if cfp is not None else None
        sf_norm = ((sfp - s_mean) / s_std).astype(np.float32) if sfp is not None else None
        std_cf.append(cf_norm)
        std_sf.append(sf_norm)
        sf_inv = sf_norm[scale_inv_idx] if sf_norm is not None else None
        match_items.append((feat["hp"], sf_inv, feat["af_anon01"]))

    match_res = pm.match_against_train_prototypes(
        match_items,
        cov_cache["train_hprim_reps"],
        cov_cache["train_af_anon_01"],
        max_workers=proto_workers,
    )

    nov_up_count = 0
    extreme_aspect_excluded = 0
    passed_pos: list[int] = []
    for pos, (seen_af, seen_sm, _rid) in enumerate(match_res):
        if not seen_sm:
            nov_up_count += 1
            if not seen_af:
                if _is_extreme_aspect(sun_structs[pos], sun_feats[pos], pm):
                    extreme_aspect_excluded += 1
                    continue
                passed_pos.append(pos)

    passed_feats = [sun_feats[p] for p in passed_pos]
    unique_proto_labels = {
        str(f["af_anon01"]) for f in passed_feats if f["af_anon01"] is not None
    }
    n_unique_novel_proto = len(unique_proto_labels)

    if coverage_split == "val":
        v_mask = np.asarray(cov_cache["v_va"], dtype=bool)
        ref_cf = np.asarray(cov_cache["cf_va"], dtype=np.float32)[v_mask]
        ref_sf = np.asarray(cov_cache["sf_va"], dtype=np.float32)[v_mask]
        ref_meta = cov_cache["meta_val"]
    else:
        v_mask = np.asarray(cov_cache["v_te"], dtype=bool)
        ref_cf = np.asarray(cov_cache["cf_te"], dtype=np.float32)[v_mask]
        ref_sf = np.asarray(cov_cache["sf_te"], dtype=np.float32)[v_mask]
        ref_meta = cov_cache["meta_test"]

    passed_cf_list = [std_cf[p] for p in passed_pos if std_cf[p] is not None and std_sf[p] is not None]
    passed_sf_list = [std_sf[p] for p in passed_pos if std_cf[p] is not None and std_sf[p] is not None]
    if passed_cf_list:
        gen_cf = np.vstack(passed_cf_list).astype(np.float32)
        gen_sf = np.vstack(passed_sf_list).astype(np.float32)
        cov_r = dm.compute_cov_r(
            ref_cf, ref_sf, gen_cf, gen_sf, comp_cutoff, struct_cutoff
        )
    else:
        cov_r = 0.0

    margs = dm.compute_marginals(passed_feats, ref_meta)
    score_bundle = dm.compute_effective_novel_prototypes(
        n_unique_novel_proto=n_unique_novel_proto,
        cov_r=cov_r,
        jsd_element=margs["jsd_element"],
        n_requested=total_req,
    )

    output.update(score_bundle)
    output["unique_elements"] = int(margs["unique_elements"])
    output["n_passed"] = int(len(passed_pos))
    output["n_unique_novel_proto"] = int(n_unique_novel_proto)
    output["nov_up_count"] = int(nov_up_count)
    output["extreme_aspect_excluded_count"] = int(extreme_aspect_excluded)
    output["marginals"] = margs
    return output


def _exit_with_parent() -> None:
    """End this worker and its matcher children when the scoring parent dies.

    The parent starts this worker in a new session, so the SIGKILL that ends a
    cancelled feedback call's process group never reaches it. A kernel
    parent-death signal does. The handler removes this worker's own temporary
    directory, which holds the decompressed reference copy, and then kills the
    worker's process group, which includes the spawned matcher processes.
    """
    parent = os.environ.get("TASK_SCORE_PARENT_PID")
    if not parent:
        return  # direct local invocation
    if os.getpgid(0) != os.getpid():
        os.setsid()

    def terminate(_signum=None, _frame=None):
        scratch = os.environ.get("TMPDIR", "")
        if (os.path.basename(scratch).startswith("task_sun_mlff_")
                and os.path.isdir(scratch) and not os.path.islink(scratch)):
            shutil.rmtree(scratch, ignore_errors=True)
        os.killpg(os.getpid(), signal.SIGKILL)

    signal.signal(signal.SIGTERM, terminate)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        print("[score_worker] parent-death signal unavailable", file=sys.stderr)
    if os.getppid() != int(parent):
        terminate()


def main() -> int:
    _exit_with_parent()
    argv = sys.argv[1:]
    mode = "legacy"
    if len(argv) >= 2 and argv[0] == "--mode":
        mode = argv[1]
        argv = argv[2:]

    output: dict[str, Any]
    if mode == "relax":
        payload_path, relaxer_path, out_pickle, output_path = argv[0:4]
        try:
            with open(payload_path, "rb") as handle:
                payload = pickle.load(handle)
            if not isinstance(payload, dict):
                raise ValueError("relax payload must be a dictionary")
            output = _relax_payload(payload, relaxer_path, out_pickle)
        except Exception as exc:  # noqa: BLE001 - subprocess must always emit JSON
            output = {"_error": f"{type(exc).__name__}: {exc}"}
    elif mode == "aggregate":
        payload_path, ref_path, coverage_cache_path, output_path = argv[0:4]
        try:
            with open(payload_path, "rb") as handle:
                payload = pickle.load(handle)
            if not isinstance(payload, dict):
                raise ValueError("aggregate payload must be a dictionary")
            _install_hull_backend()
            output = _aggregate_payload(payload, ref_path, coverage_cache_path)
        except Exception as exc:  # noqa: BLE001 - subprocess must always emit JSON
            output = {"_error": f"{type(exc).__name__}: {exc}"}
    elif mode == "legacy":
        payload_path, ref_path, relaxer_path, output_path = argv[0:4]
        try:
            with open(payload_path, "rb") as handle:
                payload = pickle.load(handle)
            # Legacy local payloads were a bare list of structure dictionaries.
            if isinstance(payload, list):
                payload = {"structures": payload, "n_requested": len(payload), "profile": {}}
            if not isinstance(payload, dict):
                raise ValueError("worker payload must be a dictionary")
            health_probe = payload.get("health_probe", False)
            if not isinstance(health_probe, bool):
                raise ValueError("worker health_probe flag must be boolean")
            _install_hull_backend()
            output = (
                _score_health_payload(payload, ref_path, relaxer_path)
                if health_probe
                else _score_payload(payload, ref_path, relaxer_path)
            )
        except Exception as exc:  # noqa: BLE001 - subprocess must always emit JSON
            output = {"_error": f"{type(exc).__name__}: {exc}"}
    else:
        raise ValueError(f"unsupported score_worker mode: {mode!r}")

    output = _strict_json_value(output)
    with open(output_path, "w") as handle:
        json.dump(output, handle, allow_nan=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

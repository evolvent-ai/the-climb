"""Fixed per-molecule normalized heat/cosine traces; no fitted statistics."""
from __future__ import annotations

import hashlib

import numpy as np
from rdkit import Chem, rdBase

DIMENSION = 250
BATCH_SIZE = 32
ROUNDING_SCALE = 1000000
EIGEN_TOLERANCE = 1e-10
DESCRIPTORS = ("heat", "cosine")
TOPOLOGIES = ("original", "degree_rewired")
RECIPE = {
    "name": "netlsd_normalized_trace_250_v1",
    "rdkit_version": "2024.09.1",
    "adjacency": "all_parsed_atoms_and_bonds_undirected_unweighted_no_self_loops_no_added_H",
    "canonicalization": "clear_atom_maps_canonical_isomeric_SMILES_then_reparse_preserving_counts",
    "laplacian": "D_inverse_sqrt_times_D_minus_A_times_D_inverse_sqrt_isolate_row_zero",
    "spectrum": "complete_float64_eigvalsh",
    "eigenvalue_tolerance": EIGEN_TOLERANCE,
    "exact_zero_eigenvalues": "exact_connected_component_count",
    "normalization": "divide_trace_by_this_molecule_atom_count",
    "heat_times": {"function": "numpy.logspace", "start": -2, "stop": 2, "num": 250},
    "cosine_times": {"function": "numpy.linspace", "start": 0, "stop": "2*pi", "num": 250, "endpoint": True},
    "cosine_interpretation": "real_component_only_not_full_complex_wave_signature",
    "rounding_decimal_places": 6,
    "rounding": "nearest_even_integer_micro_units_then_float64_division_by_1000000_on_CPU",
    "gpu_batch_size": BATCH_SIZE,
    "padding": "isolated_nodes_subtract_their_unit_trace_before_normalization",
    "rewiring": {"rng": "numpy.PCG64", "seed_per_molecule": 1729, "proposals_per_edge": 10,
        "minimum_edges": 2, "initial_slots": "sorted_undirected_edges", "slot_selection": "choice_two_without_replacement",
        "orientations": "two_uniform_binary_draws", "swap": "second_endpoints",
        "reject": ["shared_endpoints", "self_loops", "existing_new_edge"],
        "accepted_slots": "replace_selected_slots_with_sorted_endpoints", "components_may_change": True},
    "stored_dtype": "float64", "fitted_population_statistics": False,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def times(descriptor):
    require(descriptor in DESCRIPTORS, "undeclared spectral descriptor")
    return np.logspace(-2, 2, DIMENSION, dtype=np.float64) if descriptor == "heat" else np.linspace(0, 2 * np.pi, DIMENSION, dtype=np.float64)


def checked_adjacency(value):
    a = np.asarray(value, dtype=np.float64)
    require(a.ndim == 2 and a.shape[0] == a.shape[1] and len(a) > 0, "nonempty square molecular adjacency required")
    require(np.isfinite(a).all() and np.all((a == 0) | (a == 1))
        and np.array_equal(a, a.T) and not np.any(np.diag(a)), "simple undirected unweighted adjacency required")
    return a


def component_count(adjacency):
    a = checked_adjacency(adjacency)
    seen = np.zeros(len(a), dtype=bool)
    count = 0
    for start in range(len(a)):
        if seen[start]:
            continue
        count += 1
        seen[start] = True
        pending = [start]
        while pending:
            node = pending.pop()
            for neighbor in np.flatnonzero(a[node]):
                if not seen[neighbor]:
                    seen[neighbor] = True
                    pending.append(int(neighbor))
    return count


def degree_rewire(adjacency):
    a = checked_adjacency(adjacency)
    slots = [(int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(a, 1)))]
    occupied = set(slots)
    edge_count = len(slots)
    attempts = 10 * edge_count if edge_count >= 2 else 0
    accepted = 0
    generator = np.random.Generator(np.random.PCG64(1729))
    for _ in range(attempts):
        i, j = map(int, generator.choice(edge_count, size=2, replace=False))
        left, right = slots[i], slots[j]
        flips = generator.integers(0, 2, size=2)
        a0, b0 = left if not flips[0] else left[::-1]
        c0, d0 = right if not flips[1] else right[::-1]
        if len({a0, b0, c0, d0}) != 4:
            continue
        first, second = tuple(sorted((a0, d0))), tuple(sorted((c0, b0)))
        if first[0] == first[1] or second[0] == second[1] or first in occupied or second in occupied:
            continue
        occupied.remove(left)
        occupied.remove(right)
        occupied.add(first)
        occupied.add(second)
        slots[i], slots[j] = first, second
        accepted += 1
    result = np.zeros_like(a)
    for i, j in slots:
        result[i, j] = result[j, i] = 1.
    require(len(occupied) == edge_count and np.array_equal(result.sum(axis=1), a.sum(axis=1))
        and int(result.sum()) == 2 * edge_count, "rewiring changed node degrees or edge count")
    return result, {"attempted_swaps": attempts, "accepted_swaps": accepted}


def graph_from_molecule(molecule, topology):
    require(rdBase.rdkitVersion == RECIPE["rdkit_version"], "fixed RDKit descriptor runtime changed")
    require(topology in TOPOLOGIES and molecule is not None and molecule.GetNumAtoms() > 0, "invalid molecular graph or topology")
    initial_atoms, initial_bonds = molecule.GetNumAtoms(), molecule.GetNumBonds()
    copy = Chem.Mol(molecule)
    for atom in copy.GetAtoms():
        atom.SetAtomMapNum(0)
    canonical = Chem.MolToSmiles(copy, canonical=True, isomericSmiles=True)
    mol = Chem.MolFromSmiles(canonical)
    require(mol is not None and mol.GetNumAtoms() == initial_atoms and mol.GetNumBonds() == initial_bonds,
        "canonicalization changed parsed atom or bond counts")
    adjacency = np.zeros((initial_atoms, initial_atoms), dtype=np.float64)
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        require(i != j and adjacency[i, j] == 0, "parsed molecule is not a simple graph")
        adjacency[i, j] = adjacency[j, i] = 1.
    diagnostics = {"attempted_swaps": 0, "accepted_swaps": 0}
    if topology == "degree_rewired":
        adjacency, diagnostics = degree_rewire(adjacency)
    checked_adjacency(adjacency)
    return {"adjacency": adjacency, "node_count": initial_atoms, "edge_count": initial_bonds,
        "component_count": component_count(adjacency), "canonical_smiles": canonical,
        "topology": topology, **diagnostics,
        "adjacency_sha256": hashlib.sha256(np.ascontiguousarray(adjacency, dtype=np.uint8).tobytes()).hexdigest()}


def graphs_from_smiles(smiles, topology):
    require(isinstance(smiles, (list, tuple)) and all(isinstance(s, str) and s for s in smiles),
        "ordered nonempty-string SMILES required")
    require(topology in TOPOLOGIES, "undeclared topology")
    return [graph_from_molecule(Chem.MolFromSmiles(s), topology) for s in smiles]


def normalized_spectrum(adjacency):
    a = checked_adjacency(adjacency)
    degree = a.sum(axis=1)
    inverse = np.zeros_like(degree)
    np.divide(1., np.sqrt(degree), out=inverse, where=degree > 0)
    laplacian = inverse[:, None] * (np.diag(degree) - a) * inverse[None, :]
    eigenvalues = np.linalg.eigvalsh(laplacian)
    components = component_count(a)
    require(np.isfinite(eigenvalues).all() and float(eigenvalues.min()) >= -EIGEN_TOLERANCE
        and float(eigenvalues.max()) <= 2 + EIGEN_TOLERANCE
        and np.all(np.abs(eigenvalues[:components]) <= EIGEN_TOLERANCE), "invalid normalized Laplacian eigenspectrum")
    eigenvalues = np.clip(eigenvalues, 0., 2.)
    eigenvalues[:components] = 0.
    return eigenvalues


def rounded_descriptor(eigenvalues, descriptor):
    eigenvalues = np.asarray(eigenvalues, dtype=np.float64)
    require(eigenvalues.ndim == 1 and eigenvalues.size > 0 and np.isfinite(eigenvalues).all()
        and np.all((eigenvalues >= 0) & (eigenvalues <= 2)), "invalid complete spectrum")
    arguments = times(descriptor)[:, None] * eigenvalues[None, :]
    values = (np.exp(-arguments) if descriptor == "heat" else np.cos(arguments)).mean(axis=1)
    return np.rint(values * ROUNDING_SCALE).astype(np.int64).astype(np.float64) / ROUNDING_SCALE


def numpy_descriptors(graphs, descriptor):
    times(descriptor)
    if not graphs:
        return np.empty((0, DIMENSION), dtype=np.float64)
    return np.stack([rounded_descriptor(normalized_spectrum(graph["adjacency"]), descriptor) for graph in graphs])


def torch_descriptors(graphs, descriptor, *, device):
    """Float64 batched spectral algebra; CPU device is for data-free checks only."""
    require(device in ("cpu", "cuda:0"), "one local Torch device required")
    import torch
    scale_values = times(descriptor)
    if not graphs:
        return np.empty((0, DIMENSION), dtype=np.float64)
    output = []
    with torch.no_grad():
        grid = torch.tensor(scale_values, dtype=torch.float64, device=device)
        for start in range(0, len(graphs), BATCH_SIZE):
            batch = graphs[start:start + BATCH_SIZE]
            sizes = [int(graph["node_count"]) for graph in batch]
            maximum = max(sizes)
            padded = np.zeros((len(batch), maximum, maximum), dtype=np.float64)
            for k, graph in enumerate(batch):
                adjacency = checked_adjacency(graph["adjacency"])
                require(len(adjacency) == sizes[k] and component_count(adjacency) == graph["component_count"],
                    "batched graph metadata changed")
                padded[k, :sizes[k], :sizes[k]] = adjacency
            adjacency = torch.tensor(padded, dtype=torch.float64, device=device)
            degree = adjacency.sum(dim=2)
            inverse = torch.where(degree > 0, torch.rsqrt(degree.clamp_min(1.)), torch.zeros_like(degree))
            laplacian = inverse[:, :, None] * (torch.diag_embed(degree) - adjacency) * inverse[:, None, :]
            eigenvalues = torch.linalg.eigvalsh(laplacian)
            require(bool(torch.isfinite(eigenvalues).all()) and float(eigenvalues.min()) >= -EIGEN_TOLERANCE
                and float(eigenvalues.max()) <= 2 + EIGEN_TOLERANCE, "invalid batched normalized spectrum")
            for k, graph in enumerate(batch):
                zeros = maximum - sizes[k] + graph["component_count"]
                require(bool((eigenvalues[k, :zeros].abs() <= EIGEN_TOLERANCE).all()), "batched component zero modes differ")
                eigenvalues[k, :zeros] = 0.
            eigenvalues.clamp_(0., 2.)
            arguments = grid[None, :, None] * eigenvalues[:, None, :]
            traces = (torch.exp(-arguments) if descriptor == "heat" else torch.cos(arguments)).sum(dim=2)
            node_counts = torch.tensor(sizes, dtype=torch.float64, device=device)
            values = (traces - (maximum - node_counts)[:, None]) / node_counts[:, None]
            require(bool(torch.isfinite(values).all()), "nonfinite spectral feature")
            # The integer transfer gives exactly the same final float64 values
            # as native NumPy after the predeclared six-decimal quantization.
            units = torch.round(values * ROUNDING_SCALE).to(torch.int64).cpu().numpy()
            output.append(units.astype(np.float64) / ROUNDING_SCALE)
    return np.concatenate(output, axis=0)


def transform_smiles(smiles, descriptor, topology):
    return numpy_descriptors(graphs_from_smiles(smiles, topology), descriptor)


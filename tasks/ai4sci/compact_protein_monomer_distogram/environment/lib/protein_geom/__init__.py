"""Protein-structure data and geometry helpers for this benchmark.

This package is intentionally domain infrastructure: it contains dataset,
geometry, graph, and metric utilities, but no protein-structure prediction
architecture or training recipe.
"""

from .constants import (
    AA_ALPHABET,
    ATOM_ORDER,
    DISTOGRAM_EDGE_VALUES,
    NUM_DISTOGRAM_BINS,
    PAD_AA_INDEX,
    distogram_centers_np,
    distogram_centers_torch,
    distogram_edges_np,
    distogram_edges_torch,
)
from .data import NpzProteinDistogramDataset, collate_crops, make_split_indices
from .geometry import (
    build_radius_graph,
    cbeta_coords_np,
    distogram_labels_np,
    pairwise_distances_np,
    valid_pair_mask_np,
)
from .metrics import masked_distogram_cross_entropy

__all__ = [
    "AA_ALPHABET",
    "ATOM_ORDER",
    "DISTOGRAM_EDGE_VALUES",
    "NUM_DISTOGRAM_BINS",
    "PAD_AA_INDEX",
    "NpzProteinDistogramDataset",
    "build_radius_graph",
    "cbeta_coords_np",
    "collate_crops",
    "distogram_centers_np",
    "distogram_centers_torch",
    "distogram_edges_np",
    "distogram_edges_torch",
    "distogram_labels_np",
    "make_split_indices",
    "masked_distogram_cross_entropy",
    "pairwise_distances_np",
    "valid_pair_mask_np",
]

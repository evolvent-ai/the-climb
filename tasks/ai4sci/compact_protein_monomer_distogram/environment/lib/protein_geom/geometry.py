"""Geometry and graph helpers for monomer distogram research."""
from __future__ import annotations

import numpy as np

from .constants import DISTOGRAM_EDGE_VALUES


def cbeta_coords_np(backbone_coords: np.ndarray) -> np.ndarray:
    """Return C-beta coordinates from `(..., L, 4, 3)` backbone arrays."""
    coords = np.asarray(backbone_coords, dtype=np.float32)
    if coords.ndim < 3 or coords.shape[-2:] != (4, 3):
        raise ValueError("backbone_coords must have shape (..., L, 4, 3)")
    return coords[..., 3, :]


def pairwise_distances_np(coords: np.ndarray) -> np.ndarray:
    """Compute pairwise Euclidean distances for `(..., L, 3)` coordinates."""
    xyz = np.asarray(coords, dtype=np.float32)
    if xyz.ndim < 2 or xyz.shape[-1] != 3:
        raise ValueError("coords must have shape (..., L, 3)")
    diff = xyz[..., :, None, :] - xyz[..., None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1, dtype=np.float32)).astype(np.float32)


def distogram_labels_np(coords: np.ndarray, edges: np.ndarray | None = None) -> np.ndarray:
    """Bin pairwise distances into the benchmark's 32 distogram classes."""
    bin_edges = DISTOGRAM_EDGE_VALUES if edges is None else np.asarray(edges, dtype=np.float32)
    distances = pairwise_distances_np(coords)
    return np.searchsorted(bin_edges, distances, side="right").astype(np.int64)


def valid_pair_mask_np(
    residue_mask: np.ndarray,
    cbeta_mask: np.ndarray | None = None,
    *,
    include_diagonal: bool = False,
) -> np.ndarray:
    """Build a valid C-beta residue-pair mask from residue and coordinate masks."""
    residue = np.asarray(residue_mask, dtype=bool)
    squeeze = False
    if residue.ndim == 1:
        residue = residue[None, :]
        squeeze = True
    if residue.ndim != 2:
        raise ValueError("residue_mask must have shape (L,) or (B, L)")
    if cbeta_mask is None:
        valid = residue
    else:
        cb = np.asarray(cbeta_mask, dtype=bool)
        if cb.ndim == 1:
            cb = cb[None, :]
        if cb.shape != residue.shape:
            raise ValueError("cbeta_mask must match residue_mask shape")
        valid = residue & cb
    pair = valid[:, :, None] & valid[:, None, :]
    if not include_diagonal:
        eye = np.eye(valid.shape[1], dtype=bool)[None, :, :]
        pair &= ~eye
    return pair[0] if squeeze else pair


def build_radius_graph(
    coords: np.ndarray,
    residue_mask: np.ndarray | None = None,
    *,
    radius: float = 10.0,
    max_neighbors: int | None = None,
    include_self: bool = False,
) -> dict[str, np.ndarray]:
    """Build a small directed radius graph from C-beta coordinates.

    The return format is deliberately PyG-compatible without requiring PyG:
    `edge_index` has shape `(2, E)` and `edge_distance` has shape `(E,)`.
    """
    xyz = np.asarray(coords, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[-1] != 3:
        raise ValueError("coords must have shape (L, 3)")
    if residue_mask is None:
        valid = np.ones((xyz.shape[0],), dtype=bool)
    else:
        valid = np.asarray(residue_mask, dtype=bool)
        if valid.shape != (xyz.shape[0],):
            raise ValueError("residue_mask must have shape (L,)")
    distances = pairwise_distances_np(xyz)
    edges: list[tuple[int, int, float]] = []
    for src in range(xyz.shape[0]):
        if not valid[src]:
            continue
        candidates: list[tuple[float, int]] = []
        for dst in range(xyz.shape[0]):
            if not valid[dst]:
                continue
            if src == dst and not include_self:
                continue
            dist = float(distances[src, dst])
            if np.isfinite(dist) and dist <= float(radius):
                candidates.append((dist, dst))
        candidates.sort(key=lambda item: (item[0], item[1]))
        if max_neighbors is not None:
            candidates = candidates[: int(max_neighbors)]
        edges.extend((src, dst, dist) for dist, dst in candidates)
    if not edges:
        return {
            "edge_index": np.zeros((2, 0), dtype=np.int64),
            "edge_distance": np.zeros((0,), dtype=np.float32),
        }
    edge_index = np.asarray([[src, dst] for src, dst, _dist in edges], dtype=np.int64).T
    edge_distance = np.asarray([dist for _src, _dst, dist in edges], dtype=np.float32)
    return {"edge_index": edge_index, "edge_distance": edge_distance}

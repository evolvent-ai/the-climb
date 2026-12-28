"""Shared protein and distogram constants."""
from __future__ import annotations

import numpy as np
import torch

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
PAD_AA_INDEX = len(AA_ALPHABET)
ATOM_ORDER = ("N", "CA", "C", "CB")
DISTOGRAM_EDGE_VALUES = np.linspace(2.0, 22.0, 31, dtype=np.float32)
NUM_DISTOGRAM_BINS = int(DISTOGRAM_EDGE_VALUES.size + 1)


def distogram_edges_np(dtype: np.dtype = np.float32) -> np.ndarray:
    return DISTOGRAM_EDGE_VALUES.astype(dtype, copy=True)


def distogram_centers_np(dtype: np.dtype = np.float32) -> np.ndarray:
    edges = distogram_edges_np(np.float32)
    centers = np.concatenate([edges[:1] - 0.5, (edges[:-1] + edges[1:]) * 0.5, edges[-1:] + 0.5])
    return centers.astype(dtype, copy=False)


def distogram_edges_torch(
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    return torch.linspace(2.0, 22.0, 31, device=device, dtype=dtype)


def distogram_centers_torch(
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    edges = distogram_edges_torch(device=device, dtype=dtype)
    return torch.cat([edges[:1] - 0.5, (edges[:-1] + edges[1:]) * 0.5, edges[-1:] + 0.5], dim=0)

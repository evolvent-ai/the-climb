"""Metric helpers that mirror the hidden scorer's public contract."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def masked_distogram_cross_entropy(
    logits: torch.Tensor,
    target: torch.Tensor,
    pair_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean CE over valid residue pairs for `(B, L, L, 32)` logits."""
    if logits.ndim != 4 or logits.shape[-1] != 32:
        raise ValueError("logits must have shape (B, L, L, 32)")
    if target.shape != logits.shape[:-1]:
        raise ValueError("target must have shape (B, L, L)")
    if pair_mask.shape != logits.shape[:-1]:
        raise ValueError("pair_mask must have shape (B, L, L)")
    mask = pair_mask.to(device=logits.device, dtype=torch.bool)
    if not bool(mask.any()):
        return logits.new_tensor(float("inf"))
    losses = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(),
        target.to(device=logits.device, dtype=torch.long).reshape(-1),
        reduction="none",
    ).reshape(target.shape)
    return losses[mask].mean()


def long_range_contact_precision(
    distogram_logits,
    cb_coords,
    residue_mask,
    cbeta_mask,
    *,
    min_separation: int = 24,
    contact_bins: int = 10,
) -> float:
    """Long-range contact `P@L/5` for ONE crop.

    `p_contact(i, j)` is the summed probability of bins 0..9 which, under the
    `side="right"` labelling with `edges = linspace(2.0, 22.0, 31)`, is exactly
    `distance < 8 A` (edges[9] == 8.0).

    Eligible pairs have valid C-beta on both ends, lie in the upper triangle
    `i < j`, and are separated by `|i-j| >= min_separation`. With `L` the number
    of residues where `residue_mask` is true, `K = min(n_eligible, max(1, L//5))`.
    Pairs are ranked by `p_contact` descending, ties broken by `(i, j)` ascending,
    and the score is the fraction of the top `K` that are true contacts.

    This is a DIAGNOSTIC only: the hidden score is `distogram_ce` and nothing
    here enters it. It is provided because a contact-style view of long-range
    geometry is a useful local sanity check alongside the loss.
    """
    import numpy as np

    logits = np.asarray(distogram_logits, dtype=np.float64)
    if logits.ndim != 3 or logits.shape[-1] < contact_bins:
        raise ValueError("distogram_logits must have shape (L, L, bins)")
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=-1, keepdims=True)
    p_contact = probs[..., :contact_bins].sum(axis=-1)

    valid = np.asarray(residue_mask, dtype=bool) & np.asarray(cbeta_mask, dtype=bool)
    n = valid.shape[0]
    coords = np.asarray(cb_coords, dtype=np.float32)
    diff = coords[:, None, :] - coords[None, :, :]
    distances = np.sqrt(np.sum(diff * diff, axis=-1))

    rows, cols = np.triu_indices(n, k=min_separation)
    keep = valid[rows] & valid[cols] & np.isfinite(distances[rows, cols])
    rows, cols = rows[keep], cols[keep]
    if rows.size == 0:
        return float("nan")

    length = int(np.asarray(residue_mask, dtype=bool).sum())
    k = min(rows.size, max(1, length // 5))
    # Rank by p_contact descending, ties by (i, j) ascending.
    order = np.lexsort((cols, rows, -p_contact[rows, cols]))[:k]
    true_contact = distances[rows[order], cols[order]] < 8.0
    return float(true_contact.mean())

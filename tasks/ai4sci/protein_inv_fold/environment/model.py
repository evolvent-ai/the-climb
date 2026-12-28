"""EDITABLE - the architecture.

A deliberately plain k-NN message-passing encoder over backbone geometry, with a
per-residue linear readout over the 20 amino acids. It trains, it samples, and
it leaves a lot on the table: the geometry featurisation is minimal (pairwise
CA distances only), there is no decoder, no autoregressive structure, no
orientation or dihedral features, and no attention.

This is the starter you are expected to redesign. Nothing here is fixed.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_AA = 20


def rbf(d: torch.Tensor, num: int = 16, dmin: float = 2.0, dmax: float = 22.0) -> torch.Tensor:
    """Expand distances into a radial-basis bank: (..., ) -> (..., num)."""
    centers = torch.linspace(dmin, dmax, num, device=d.device, dtype=d.dtype)
    width = (dmax - dmin) / num
    return torch.exp(-(((d.unsqueeze(-1) - centers) / width) ** 2))


def knn_graph(ca: torch.Tensor, mask: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """k nearest neighbours by CA distance.

    ca:   (B, L, 3)   mask: (B, L)
    returns idx (B, L, k) and the corresponding distances (B, L, k).
    """
    B, L, _ = ca.shape
    d = torch.cdist(ca, ca)                                   # (B, L, L)
    big = torch.finfo(d.dtype).max / 4
    pad = (~mask.bool()).unsqueeze(1) | (~mask.bool()).unsqueeze(2)
    d = d.masked_fill(pad, big)
    d = d + torch.eye(L, device=d.device, dtype=d.dtype).unsqueeze(0) * big
    k = min(k, max(1, L - 1))
    dist, idx = torch.topk(d, k, dim=-1, largest=False)
    return idx, dist


class EncoderLayer(nn.Module):
    """One round of neighbour message passing + a position-wise FFN."""

    def __init__(self, hidden: int, edge_dim: int, dropout: float) -> None:
        super().__init__()
        self.msg = nn.Sequential(
            nn.Linear(2 * hidden + edge_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, 4 * hidden), nn.GELU(), nn.Linear(4 * hidden, hidden))
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, e: torch.Tensor, idx: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        B, L, k, _ = e.shape
        h_nb = torch.gather(
            h.unsqueeze(1).expand(B, L, L, h.shape[-1]), 2,
            idx.unsqueeze(-1).expand(B, L, k, h.shape[-1]))
        m = self.msg(torch.cat([h.unsqueeze(2).expand(B, L, k, h.shape[-1]), h_nb, e], dim=-1))
        h = self.norm1(h + self.drop(m.mean(dim=2)))
        return self.norm2(h + self.drop(self.ffn(h)))


class InverseFoldingModel(nn.Module):
    def __init__(self, hidden_dim: int = 128, num_encoder_layers: int = 3,
                 k_neighbors: int = 30, dropout: float = 0.1,
                 augment_eps: float = 0.1, num_rbf: int = 16) -> None:
        super().__init__()
        self.k = k_neighbors
        self.augment_eps = augment_eps
        edge_dim = num_rbf * 4          # N/CA/C/O pair distances, RBF-expanded
        self.node_in = nn.Linear(num_rbf * 3, hidden_dim)   # local geometry only
        self.edge_in = nn.Linear(edge_dim, edge_dim)
        self.layers = nn.ModuleList(
            EncoderLayer(hidden_dim, edge_dim, dropout) for _ in range(num_encoder_layers))
        self.out = nn.Linear(hidden_dim, NUM_AA)
        self.num_rbf = num_rbf

    def featurise(self, coords: torch.Tensor, mask: torch.Tensor):
        """coords: (B, L, 4, 3) ordered N, CA, C, O."""
        if self.training and self.augment_eps > 0:
            coords = coords + self.augment_eps * torch.randn_like(coords)
        ca = coords[:, :, 1]
        idx, _ = knn_graph(ca, mask, self.k)
        B, L, k = idx.shape

        # node: distances CA-N, CA-C, CA-O within the residue
        node_d = torch.stack([
            (coords[:, :, 1] - coords[:, :, 0]).norm(dim=-1),
            (coords[:, :, 1] - coords[:, :, 2]).norm(dim=-1),
            (coords[:, :, 1] - coords[:, :, 3]).norm(dim=-1)], dim=-1)
        h = self.node_in(rbf(node_d, self.num_rbf).flatten(-2))

        # edge: CA-CA plus N/C/O cross distances to each neighbour
        feats = []
        for a in range(4):
            src = coords[:, :, a]
            nb = torch.gather(ca.unsqueeze(1).expand(B, L, L, 3), 2,
                              idx.unsqueeze(-1).expand(B, L, k, 3))
            feats.append(rbf((src.unsqueeze(2) - nb).norm(dim=-1), self.num_rbf))
        e = self.edge_in(torch.cat(feats, dim=-1))
        return h, e, idx

    def forward(self, coords: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h, e, idx = self.featurise(coords, mask)
        for layer in self.layers:
            h = layer(h, e, idx, mask)
        return self.out(h)                       # (B, L, 20) logits


def build_model(config: dict) -> InverseFoldingModel:
    m = config.get("model", {}) if isinstance(config, dict) else {}
    return InverseFoldingModel(
        hidden_dim=int(m.get("hidden_dim", 128)),
        num_encoder_layers=int(m.get("num_encoder_layers", 3)),
        k_neighbors=int(m.get("k_neighbors", 30)),
        dropout=float(m.get("dropout", 0.1)),
        augment_eps=float(m.get("augment_eps", 0.1)),
    )

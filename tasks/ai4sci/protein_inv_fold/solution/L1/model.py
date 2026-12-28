"""L1 reference rung - ProteinMPNN (Dauparas et al., Science 2022).

Faithful port of the official training model
(``ProteinMPNN/training/model_utils.py`` @ 8907e667) adapted to this task's data
model. What is kept, verbatim in structure and in initialisation:

  * ``ProteinFeatures`` - the 25 pairwise backbone distance types over
    {N, CA, C, O, virtual Cb}, each RBF-expanded with ``num_rbf=16`` over
    [2, 22] A, concatenated with a relative-position embedding, on a k-NN graph
    built from CA distances (self included as a neighbour, exactly as upstream).
    Gaussian coordinate noise (``augment_eps``) is added in train mode only.
  * ``EncLayer`` / ``DecLayer`` message passing with the ``/scale`` (=30) sum
    aggregation, GELU 3-layer message MLPs, pre-residual LayerNorms and the
    4x position-wise feed-forward.
  * The RANDOM-ORDER AUTOREGRESSIVE decoder: a per-example random decoding
    permutation, a causal *neighbour* mask ``mask_bw`` selecting neighbours
    already decoded, and ``mask_fw`` routing the remaining neighbours to the
    encoder-only features. Training is teacher-forced and fully parallel over
    positions; sampling walks the permutation one position at a time.
  * Xavier-uniform init on every parameter with ``dim > 1``.

What is dropped, and why: this task always hands us exactly ONE chain with no
chain breaks and no missing residues (``lib/cath.py`` masks incomplete residues
out before we see them), so the multi-chain bookkeeping - ``chain_M`` (which
residues are given vs designed), ``chain_encoding_all``, the cross-chain
``E_chains`` bin of the positional encoding, and the +100 residue-index jumps -
is inert. Residue indices are contiguous ``arange(L)``, every residue is
designed, and the padding mask ``mask`` plays the role upstream's
``chain_M * mask`` played. The vocabulary is the 20 standard amino acids rather
than upstream's 21 (their extra letter is X, which cannot occur here).

Two exact-equivalent rewrites, for speed, not behaviour:

  * upstream builds the causal neighbour mask as
    ``einsum('ij,biq,bjp->bqp', 1-triu(ones), P, P)`` - an explicit B x L x L
    permutation product - then gathers it at ``E_idx``. That matrix is exactly
    ``rank[q] > rank[p]`` where ``rank = argsort(decoding_order)``, so we compare
    ranks directly at the k-NN edges and never materialise B x L x L.
  * the k-NN pair distances are computed once and reused, rather than
    recomputing the CA-CA block inside ``_get_rbf``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
NUM_AA = 20


# --------------------------------------------------------------------------
# gather helpers (verbatim from model_utils.py)
# --------------------------------------------------------------------------

def gather_edges(edges: torch.Tensor, neighbor_idx: torch.Tensor) -> torch.Tensor:
    """[B,N,N,C] at [B,N,K] -> [B,N,K,C]."""
    neighbors = neighbor_idx.unsqueeze(-1).expand(-1, -1, -1, edges.size(-1))
    return torch.gather(edges, 2, neighbors)


def gather_nodes(nodes: torch.Tensor, neighbor_idx: torch.Tensor) -> torch.Tensor:
    """[B,N,C] at [B,N,K] -> [B,N,K,C]."""
    flat = neighbor_idx.reshape(neighbor_idx.shape[0], -1)
    flat = flat.unsqueeze(-1).expand(-1, -1, nodes.size(2))
    out = torch.gather(nodes, 1, flat)
    return out.view(list(neighbor_idx.shape)[:3] + [-1])


def gather_nodes_t(nodes: torch.Tensor, neighbor_idx: torch.Tensor) -> torch.Tensor:
    """[B,N,C] at [B,K] -> [B,K,C]."""
    idx_flat = neighbor_idx.unsqueeze(-1).expand(-1, -1, nodes.size(2))
    return torch.gather(nodes, 1, idx_flat)


def cat_neighbors_nodes(h_nodes: torch.Tensor, h_neighbors: torch.Tensor,
                        E_idx: torch.Tensor) -> torch.Tensor:
    return torch.cat([h_neighbors, gather_nodes(h_nodes, E_idx)], -1)


# --------------------------------------------------------------------------
# layers
# --------------------------------------------------------------------------

class PositionWiseFeedForward(nn.Module):
    def __init__(self, num_hidden: int, num_ff: int) -> None:
        super().__init__()
        self.W_in = nn.Linear(num_hidden, num_ff, bias=True)
        self.W_out = nn.Linear(num_ff, num_hidden, bias=True)
        self.act = nn.GELU()

    def forward(self, h_V: torch.Tensor) -> torch.Tensor:
        return self.W_out(self.act(self.W_in(h_V)))


class EncLayer(nn.Module):
    """Encoder message passing: updates nodes, then edges."""

    def __init__(self, num_hidden: int, num_in: int, dropout: float = 0.1,
                 scale: float = 30.0) -> None:
        super().__init__()
        self.num_hidden = num_hidden
        self.scale = scale
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(num_hidden)
        self.norm2 = nn.LayerNorm(num_hidden)
        self.norm3 = nn.LayerNorm(num_hidden)
        self.W1 = nn.Linear(num_hidden + num_in, num_hidden, bias=True)
        self.W2 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.W3 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.W11 = nn.Linear(num_hidden + num_in, num_hidden, bias=True)
        self.W12 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.W13 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.act = nn.GELU()
        self.dense = PositionWiseFeedForward(num_hidden, num_hidden * 4)

    def forward(self, h_V, h_E, E_idx, mask_V=None, mask_attend=None):
        h_EV = cat_neighbors_nodes(h_V, h_E, E_idx)
        h_V_expand = h_V.unsqueeze(-2).expand(-1, -1, h_EV.size(-2), -1)
        h_EV = torch.cat([h_V_expand, h_EV], -1)
        h_message = self.W3(self.act(self.W2(self.act(self.W1(h_EV)))))
        if mask_attend is not None:
            h_message = mask_attend.unsqueeze(-1) * h_message
        dh = torch.sum(h_message, -2) / self.scale
        h_V = self.norm1(h_V + self.dropout1(dh))
        h_V = self.norm2(h_V + self.dropout2(self.dense(h_V)))
        if mask_V is not None:
            h_V = mask_V.unsqueeze(-1) * h_V

        h_EV = cat_neighbors_nodes(h_V, h_E, E_idx)
        h_V_expand = h_V.unsqueeze(-2).expand(-1, -1, h_EV.size(-2), -1)
        h_EV = torch.cat([h_V_expand, h_EV], -1)
        h_message = self.W13(self.act(self.W12(self.act(self.W11(h_EV)))))
        h_E = self.norm3(h_E + self.dropout3(h_message))
        return h_V, h_E


class DecLayer(nn.Module):
    """Decoder message passing over the causally masked neighbourhood."""

    def __init__(self, num_hidden: int, num_in: int, dropout: float = 0.1,
                 scale: float = 30.0) -> None:
        super().__init__()
        self.num_hidden = num_hidden
        self.scale = scale
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(num_hidden)
        self.norm2 = nn.LayerNorm(num_hidden)
        self.W1 = nn.Linear(num_hidden + num_in, num_hidden, bias=True)
        self.W2 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.W3 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.act = nn.GELU()
        self.dense = PositionWiseFeedForward(num_hidden, num_hidden * 4)

    def forward(self, h_V, h_E, mask_V=None, mask_attend=None):
        h_V_expand = h_V.unsqueeze(-2).expand(-1, -1, h_E.size(-2), -1)
        h_EV = torch.cat([h_V_expand, h_E], -1)
        h_message = self.W3(self.act(self.W2(self.act(self.W1(h_EV)))))
        if mask_attend is not None:
            h_message = mask_attend.unsqueeze(-1) * h_message
        dh = torch.sum(h_message, -2) / self.scale
        h_V = self.norm1(h_V + self.dropout1(dh))
        h_V = self.norm2(h_V + self.dropout2(self.dense(h_V)))
        if mask_V is not None:
            h_V = mask_V.unsqueeze(-1) * h_V
        return h_V


class PositionalEncodings(nn.Module):
    """Relative sequence separation, clipped to +-max_relative_feature.

    Upstream carries one extra bin for *different-chain* pairs; single-chain
    inputs never reach it, so it is dropped (2*max+1 bins instead of 2*max+2).
    """

    def __init__(self, num_embeddings: int, max_relative_feature: int = 32) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.max_relative_feature = max_relative_feature
        self.linear = nn.Linear(2 * max_relative_feature + 1, num_embeddings)

    def forward(self, offset: torch.Tensor) -> torch.Tensor:
        d = torch.clip(offset + self.max_relative_feature, 0,
                       2 * self.max_relative_feature)
        d_onehot = F.one_hot(d, 2 * self.max_relative_feature + 1)
        return self.linear(d_onehot.float())


class ProteinFeatures(nn.Module):
    """25 RBF-expanded backbone distance types + relative position, on a k-NN graph."""

    def __init__(self, edge_features: int, node_features: int,
                 num_positional_embeddings: int = 16, num_rbf: int = 16,
                 top_k: int = 48, augment_eps: float = 0.0,
                 max_relative_feature: int = 32) -> None:
        super().__init__()
        self.edge_features = edge_features
        self.node_features = node_features
        self.top_k = top_k
        self.augment_eps = augment_eps
        self.num_rbf = num_rbf
        self.num_positional_embeddings = num_positional_embeddings
        self.embeddings = PositionalEncodings(num_positional_embeddings,
                                              max_relative_feature)
        edge_in = num_positional_embeddings + num_rbf * 25
        self.edge_embedding = nn.Linear(edge_in, edge_features, bias=False)
        self.norm_edges = nn.LayerNorm(edge_features)

    def _dist(self, X: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6):
        """k-NN by CA distance. Padded residues are pushed to the back of the
        ranking exactly as upstream does (D + (1-mask_2D) * D_max)."""
        mask_2D = mask.unsqueeze(1) * mask.unsqueeze(2)
        dX = X.unsqueeze(1) - X.unsqueeze(2)
        D = mask_2D * torch.sqrt(torch.sum(dX ** 2, 3) + eps)
        D_max, _ = torch.max(D, -1, keepdim=True)
        D_adjust = D + (1.0 - mask_2D) * D_max
        k = int(min(self.top_k, X.shape[1]))
        D_neighbors, E_idx = torch.topk(D_adjust, k, dim=-1, largest=False)
        return D_neighbors, E_idx

    def _rbf(self, D: torch.Tensor) -> torch.Tensor:
        D_min, D_max, D_count = 2.0, 22.0, self.num_rbf
        D_mu = torch.linspace(D_min, D_max, D_count, device=D.device,
                              dtype=D.dtype).view(1, 1, 1, -1)
        D_sigma = (D_max - D_min) / D_count
        return torch.exp(-((D.unsqueeze(-1) - D_mu) / D_sigma) ** 2)

    def _get_rbf(self, A: torch.Tensor, B: torch.Tensor, E_idx: torch.Tensor):
        D_A_B = torch.sqrt(torch.sum((A[:, :, None, :] - B[:, None, :, :]) ** 2, -1) + 1e-6)
        D_A_B_neighbors = gather_edges(D_A_B[:, :, :, None], E_idx)[:, :, :, 0]
        return self._rbf(D_A_B_neighbors)

    def forward(self, X: torch.Tensor, mask: torch.Tensor, residue_idx: torch.Tensor):
        if self.training and self.augment_eps > 0:
            X = X + self.augment_eps * torch.randn_like(X)

        b = X[:, :, 1, :] - X[:, :, 0, :]
        c = X[:, :, 2, :] - X[:, :, 1, :]
        a = torch.cross(b, c, dim=-1)
        Cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + X[:, :, 1, :]
        Ca, N, C, O = X[:, :, 1, :], X[:, :, 0, :], X[:, :, 2, :], X[:, :, 3, :]

        D_neighbors, E_idx = self._dist(Ca, mask)

        atoms = {"N": N, "Ca": Ca, "C": C, "O": O, "Cb": Cb}
        # The 25 ordered pair types of the reference implementation.
        pairs = [("Ca", "Ca"), ("N", "N"), ("C", "C"), ("O", "O"), ("Cb", "Cb"),
                 ("Ca", "N"), ("Ca", "C"), ("Ca", "O"), ("Ca", "Cb"),
                 ("N", "C"), ("N", "O"), ("N", "Cb"), ("Cb", "C"), ("Cb", "O"),
                 ("O", "C"), ("N", "Ca"), ("C", "Ca"), ("O", "Ca"), ("Cb", "Ca"),
                 ("C", "N"), ("O", "N"), ("Cb", "N"), ("C", "Cb"), ("O", "Cb"),
                 ("C", "O")]
        RBF_all = [self._rbf(D_neighbors)]                      # Ca-Ca, reuses topk dists
        for p, q in pairs[1:]:
            RBF_all.append(self._get_rbf(atoms[p], atoms[q], E_idx))
        RBF_all = torch.cat(RBF_all, dim=-1)

        offset = residue_idx[:, :, None] - residue_idx[:, None, :]
        offset = gather_edges(offset[:, :, :, None], E_idx)[:, :, :, 0]
        E_positional = self.embeddings(offset.long())

        E = torch.cat((E_positional, RBF_all), -1)
        E = self.norm_edges(self.edge_embedding(E))
        return E, E_idx


# --------------------------------------------------------------------------
# the model
# --------------------------------------------------------------------------

class ProteinMPNN(nn.Module):
    def __init__(self, num_letters: int = NUM_AA, node_features: int = 128,
                 edge_features: int = 128, hidden_dim: int = 128,
                 num_encoder_layers: int = 3, num_decoder_layers: int = 3,
                 vocab: int = NUM_AA, k_neighbors: int = 48,
                 augment_eps: float = 0.2, dropout: float = 0.1,
                 num_rbf: int = 16, num_positional_embeddings: int = 16,
                 max_relative_feature: int = 32,
                 grad_checkpoint: bool = False) -> None:
        super().__init__()
        self.node_features = node_features
        self.edge_features = edge_features
        self.hidden_dim = hidden_dim
        self.grad_checkpoint = grad_checkpoint

        self.features = ProteinFeatures(
            edge_features, node_features, top_k=k_neighbors,
            augment_eps=augment_eps, num_rbf=num_rbf,
            num_positional_embeddings=num_positional_embeddings,
            max_relative_feature=max_relative_feature)

        self.W_e = nn.Linear(edge_features, hidden_dim, bias=True)
        self.W_s = nn.Embedding(vocab, hidden_dim)
        self.encoder_layers = nn.ModuleList(
            EncLayer(hidden_dim, hidden_dim * 2, dropout=dropout)
            for _ in range(num_encoder_layers))
        self.decoder_layers = nn.ModuleList(
            DecLayer(hidden_dim, hidden_dim * 3, dropout=dropout)
            for _ in range(num_decoder_layers))
        self.W_out = nn.Linear(hidden_dim, num_letters, bias=True)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    # -- shared plumbing ---------------------------------------------------

    @staticmethod
    def _residue_idx(B: int, L: int, device) -> torch.Tensor:
        """Contiguous index: one chain, no breaks, no missing residues."""
        return torch.arange(L, device=device).unsqueeze(0).expand(B, L)

    def _encode(self, X, mask, residue_idx):
        E, E_idx = self.features(X, mask, residue_idx)
        h_V = torch.zeros((E.shape[0], E.shape[1], self.hidden_dim),
                          device=E.device, dtype=E.dtype)
        h_E = self.W_e(E)
        mask_attend = gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
        mask_attend = mask.unsqueeze(-1) * mask_attend
        for layer in self.encoder_layers:
            if self.grad_checkpoint and self.training:
                h_V, h_E = torch.utils.checkpoint.checkpoint(
                    layer, h_V, h_E, E_idx, mask, mask_attend, use_reentrant=False)
            else:
                h_V, h_E = layer(h_V, h_E, E_idx, mask, mask_attend)
        return h_V, h_E, E_idx

    @staticmethod
    def _causal_masks(decoding_order, E_idx, mask):
        """mask_bw / mask_fw over k-NN edges.

        Exactly upstream's ``gather(einsum('ij,biq,bjp->bqp', 1-triu, P, P), 2,
        E_idx)``: neighbour p is visible to i iff p is decoded strictly before i.
        """
        B, L, K = E_idx.shape
        rank = torch.argsort(decoding_order, dim=-1)              # rank[b, i]
        rank_nb = torch.gather(rank, 1, E_idx.reshape(B, L * K)).view(B, L, K)
        attend = (rank.unsqueeze(-1) > rank_nb).to(mask.dtype).unsqueeze(-1)
        mask_1D = mask.view(B, L, 1, 1)
        return mask_1D * attend, mask_1D * (1.0 - attend)

    @staticmethod
    def _decoding_order(mask, randn):
        """Random permutation; padded positions are pushed to the front and
        never contribute (upstream: ``argsort((chain_M+0.0001)*|randn|)``)."""
        return torch.argsort((mask + 1e-4) * torch.abs(randn))

    # -- teacher-forced training pass --------------------------------------

    def forward(self, X, S, mask, residue_idx=None, randn=None):
        """Graph-conditioned autoregressive log-probabilities, all positions in
        parallel under one random decoding order per example."""
        device = X.device
        B, L = X.shape[0], X.shape[1]
        if residue_idx is None:
            residue_idx = self._residue_idx(B, L, device)
        h_V, h_E, E_idx = self._encode(X, mask, residue_idx)

        h_S = self.W_s(S)
        h_ES = cat_neighbors_nodes(h_S, h_E, E_idx)
        h_EX_encoder = cat_neighbors_nodes(torch.zeros_like(h_S), h_E, E_idx)
        h_EXV_encoder = cat_neighbors_nodes(h_V, h_EX_encoder, E_idx)

        if randn is None:
            randn = torch.randn(mask.shape, device=device)
        decoding_order = self._decoding_order(mask, randn)
        mask_bw, mask_fw = self._causal_masks(decoding_order, E_idx, mask)
        h_EXV_encoder_fw = mask_fw * h_EXV_encoder

        for layer in self.decoder_layers:
            h_ESV = cat_neighbors_nodes(h_V, h_ES, E_idx)
            h_ESV = mask_bw * h_ESV + h_EXV_encoder_fw
            if self.grad_checkpoint and self.training:
                h_V = torch.utils.checkpoint.checkpoint(
                    layer, h_V, h_ESV, mask, use_reentrant=False)
            else:
                h_V = layer(h_V, h_ESV, mask)

        return F.log_softmax(self.W_out(h_V), dim=-1)

    # -- autoregressive sampling -------------------------------------------

    @torch.no_grad()
    def sample(self, X, mask, temperature: float = 0.1, randn=None,
               residue_idx=None, bias=None):
        """Decode one sequence per batch row along a random permutation.

        Returns (S, log_probs_of_choice) with S of shape [B, L]. ``bias`` is an
        optional [20] logit bias (unused by L1, kept for the sampler's API).
        """
        device = X.device
        B, L = X.shape[0], X.shape[1]
        if residue_idx is None:
            residue_idx = self._residue_idx(B, L, device)
        h_V, h_E, E_idx = self._encode(X, mask, residue_idx)

        if randn is None:
            randn = torch.randn(mask.shape, device=device)
        decoding_order = self._decoding_order(mask, randn)
        mask_bw, mask_fw = self._causal_masks(decoding_order, E_idx, mask)

        h_S = torch.zeros_like(h_V)
        S = torch.zeros((B, L), dtype=torch.long, device=device)
        chosen_lp = torch.zeros((B, L), device=device)
        h_V_stack = [h_V] + [torch.zeros_like(h_V)
                             for _ in range(len(self.decoder_layers))]
        h_EX_encoder = cat_neighbors_nodes(torch.zeros_like(h_S), h_E, E_idx)
        h_EXV_encoder = cat_neighbors_nodes(h_V, h_EX_encoder, E_idx)
        h_EXV_encoder_fw = mask_fw * h_EXV_encoder
        hd = h_V.shape[-1]

        for t_ in range(L):
            t = decoding_order[:, t_]                                   # [B]
            E_idx_t = torch.gather(E_idx, 1, t[:, None, None].repeat(1, 1, E_idx.shape[-1]))
            h_E_t = torch.gather(h_E, 1, t[:, None, None, None].repeat(
                1, 1, h_E.shape[-2], h_E.shape[-1]))
            h_ES_t = cat_neighbors_nodes(h_S, h_E_t, E_idx_t)
            h_EXV_encoder_t = torch.gather(h_EXV_encoder_fw, 1, t[:, None, None, None].repeat(
                1, 1, h_EXV_encoder_fw.shape[-2], h_EXV_encoder_fw.shape[-1]))
            mask_t = torch.gather(mask, 1, t[:, None])
            mask_bw_t = torch.gather(mask_bw, 1, t[:, None, None, None].repeat(
                1, 1, mask_bw.shape[-2], mask_bw.shape[-1]))
            for l, layer in enumerate(self.decoder_layers):
                h_ESV_decoder_t = cat_neighbors_nodes(h_V_stack[l], h_ES_t, E_idx_t)
                h_V_t = torch.gather(h_V_stack[l], 1, t[:, None, None].repeat(1, 1, hd))
                h_ESV_t = mask_bw_t * h_ESV_decoder_t + h_EXV_encoder_t
                h_V_stack[l + 1].scatter_(
                    1, t[:, None, None].repeat(1, 1, hd),
                    layer(h_V_t, h_ESV_t, mask_V=mask_t))
            h_V_t = torch.gather(h_V_stack[-1], 1,
                                 t[:, None, None].repeat(1, 1, hd))[:, 0]
            logits = self.W_out(h_V_t).float()
            if bias is not None:
                logits = logits + bias[None, :]
            if temperature <= 1e-6:
                S_t = torch.argmax(logits, dim=-1, keepdim=True)
                lp = F.log_softmax(logits, dim=-1)
            else:
                lp = F.log_softmax(logits / temperature, dim=-1)
                S_t = torch.multinomial(lp.exp(), 1)
            chosen_lp.scatter_(1, t[:, None], torch.gather(lp, 1, S_t))
            h_S.scatter_(1, t[:, None, None].repeat(1, 1, hd), self.W_s(S_t))
            S.scatter_(1, t[:, None], S_t)
        return S, chosen_lp


def build_model(config: dict) -> ProteinMPNN:
    m = (config or {}).get("model", {}) if isinstance(config, dict) else {}
    hidden = int(m.get("hidden_dim", 128))
    return ProteinMPNN(
        num_letters=NUM_AA,
        vocab=NUM_AA,
        node_features=hidden,
        edge_features=hidden,
        hidden_dim=hidden,
        num_encoder_layers=int(m.get("num_encoder_layers", 3)),
        num_decoder_layers=int(m.get("num_decoder_layers", 3)),
        k_neighbors=int(m.get("k_neighbors", 48)),
        augment_eps=float(m.get("augment_eps", 0.2)),
        dropout=float(m.get("dropout", 0.1)),
        num_rbf=int(m.get("num_rbf", 16)),
        num_positional_embeddings=int(m.get("num_positional_embeddings", 16)),
        max_relative_feature=int(m.get("max_relative_feature", 32)),
        grad_checkpoint=bool(m.get("grad_checkpoint", False)),
    )

"""L2 reference rung - MapDiff, scaled down to the 2 h / 2 x H200 wall.

MapDiff: "Mask-prior-guided denoising diffusion improves inverse protein folding"
(Bai et al., Nature Machine Intelligence 7:876-888, 2025; doi:10.1038/s42256-025-01042-6;
arXiv:2412.07815; code @6c1299584b71d3c53ad42e1d591459a59f299ed3).

PAPER COMPONENT  ->  CLASS IN THIS FILE
-------------------------------------------------------------------------------
structure conditioning (paper: EGNN graph features + IPA rigid frames)
                         -> ``ProteinFeatures``  - a k-NN backbone-geometry graph
                            (25 inter-atomic RBF distance banks incl. virtual Cb,
                            local-frame direction vectors, relative-rotation
                            quaternions, relative sequence position).  Computed
                            ONCE per batch with no_grad and reused by both
                            networks and by every diffusion timestep.
(1) mask-prior denoising network   (paper ``model/ipa/ipa_net.py::IPANetPredictor``,
    pretrained by ``mask_ipa_pretrain.py`` on BERT-style masked residue prediction)
                         -> ``MaskPriorNet`` (+ ``MapDiff.pretrain_loss``, STAGE 1)
(2) discrete (categorical) diffusion denoiser, time-conditioned, pred_x0
    (paper ``model/egnn_pytorch/egnn_net.py::EGNN_NET``)
                         -> ``DenoisingNet``
    categorical transition kernel + cosine discrete noise schedule
    (paper ``model/diffusion.py::DiscreteMarginalTransition`` /
     ``DiscreteUniformTransition`` and ``utils.PredefinedNoiseScheduleDiscrete``)
                         -> ``MapDiff.{alphas_bar, marginal, _q_sample, _posterior}``
    the mask prior GUIDING the denoising trajectory - entropy-ranked re-masking of
    the denoiser's argmax, prior refinement, entropy-weighted logit fusion
    (paper ``model/prior_diff.py::Prior_Diff.{forward,sample_p_zs_given_zt}``,
     ``utils.{get_entropy,fuse_logits_by_log_probs,sin_mask_ratio_adapter}``)
                         -> ``MapDiff.{_entropy_mask, _fuse, _guided_logits}``
(3) Monte-Carlo dropout ensembling at inference
    (paper ``utils.enable_dropout`` + ``Prior_Diff.mc_ddim_sample``, ensemble_num=50)
                         -> ``MapDiff.mc_ddim_sample`` + ``enable_dropout`` (used by
                            sample.py, ``sample.ensemble_num`` in config.yaml)

SCALE-DOWN (nothing but capacity/ensemble size was cut; no stage was deleted - see
solution/reference.md "Compute-matched scale-down protocol"):
  hidden 128 (paper 128), denoiser depth 6 (paper 6), prior depth 6 (paper IPA 6),
  T = 500 (paper 500), 10 reverse steps (paper 5), MC ensemble 25 (paper 50).
  The real cut is per-layer capacity: an MPNN layer is much cheaper than IPA, which
  is what buys ~2-3x the paper's epoch count inside the 2 h wall.
DEVIATION: the mask prior here is a geometric graph transformer over local frames
rather than Invariant Point Attention.  Both are SE(3)-invariant structure encoders
conditioned on a partially masked sequence; IPA's rigid-utils stack is ~1.4 kLOC and
does not fit the per-file cap, and the prior is re-run at every denoising step, so a
cheaper encoder buys diffusion steps.  The STAGE is preserved, the module is not.

The transition kernel is implemented in closed form.  For the uniform/marginal
kernels Qtb = a_bar*I + (1-a_bar)*1 m^T, so every 20x20 matrix product in the paper
collapses to O(20) vector algebra; ``_posterior`` is algebraically identical to
``Prior_Diff.compute_batched_over0_posterior_distribution`` for those kernels.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_AA = 20
ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------

def _rbf(d: torch.Tensor, num: int, dmin: float = 2.0, dmax: float = 22.0) -> torch.Tensor:
    centers = torch.linspace(dmin, dmax, num, device=d.device, dtype=d.dtype)
    width = (dmax - dmin) / num
    return torch.exp(-(((d.unsqueeze(-1) - centers) / width) ** 2))


def _virtual_cb(coords: torch.Tensor) -> torch.Tensor:
    """Ideal Cb from the N/CA/C frame (ProteinMPNN convention)."""
    n, ca, c = coords[:, :, 0], coords[:, :, 1], coords[:, :, 2]
    b, cc = ca - n, c - ca
    a = torch.cross(b, cc, dim=-1)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * cc + ca


def _frames(coords: torch.Tensor) -> torch.Tensor:
    """Per-residue orthonormal local frame (B, L, 3, 3), columns = basis vectors."""
    n, ca, c = coords[:, :, 0], coords[:, :, 1], coords[:, :, 2]
    v1 = F.normalize(ca - n, dim=-1)
    v2 = c - ca
    e3 = F.normalize(torch.cross(v1, v2, dim=-1), dim=-1)
    e2 = torch.cross(e3, v1, dim=-1)
    return torch.stack([v1, e2, e3], dim=-1)


def _quaternions(R: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (..., 3, 3) -> unit quaternion (..., 4)."""
    diag = torch.diagonal(R, dim1=-2, dim2=-1)
    rxx, ryy, rzz = diag.unbind(-1)
    mag = torch.stack([rxx - ryy - rzz, -rxx + ryy - rzz, -rxx - ryy + rzz], dim=-1)
    mag = F.relu(1.0 + torch.cat([(rxx + ryy + rzz).unsqueeze(-1), mag], dim=-1))
    q = torch.sqrt(mag + 1e-8) / 2.0
    signs = torch.stack([R[..., 2, 1] - R[..., 1, 2],
                         R[..., 0, 2] - R[..., 2, 0],
                         R[..., 1, 0] - R[..., 0, 1]], dim=-1)
    q = torch.cat([q[..., :1], torch.sign(signs) * q[..., 1:]], dim=-1)
    return F.normalize(q, dim=-1)


def _dihedrals(coords: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """phi/psi/omega as sin/cos -> (B, L, 6)."""
    B, L = coords.shape[:2]
    X = coords[:, :, :3].reshape(B, 3 * L, 3)
    dX = X[:, 1:] - X[:, :-1]
    U = F.normalize(dX, dim=-1)
    u2, u1, u0 = U[:, :-2], U[:, 1:-1], U[:, 2:]
    n2 = F.normalize(torch.cross(u2, u1, dim=-1), dim=-1)
    n1 = F.normalize(torch.cross(u1, u0, dim=-1), dim=-1)
    cosD = (n2 * n1).sum(-1).clamp(-1 + eps, 1 - eps)
    D = torch.sign((u2 * n1).sum(-1)) * torch.acos(cosD)
    D = F.pad(D, (1, 2)).reshape(B, L, 3)
    return torch.cat([torch.cos(D), torch.sin(D)], dim=-1)


def _gather_nodes(h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """h (B, L, D), idx (B, L, K) -> (B, L, K, D)."""
    B, L, K = idx.shape
    D = h.shape[-1]
    flat = idx.reshape(B, L * K, 1).expand(-1, -1, D)
    return torch.gather(h, 1, flat).reshape(B, L, K, D)


# ---------------------------------------------------------------------------
# ProteinFeatures - the structure conditioning shared by both networks
# ---------------------------------------------------------------------------

class ProteinFeatures(nn.Module):
    """Parameter-free k-NN backbone-geometry featuriser.

    Runs once per batch under ``no_grad`` (nothing here is learned) and the result
    is reused by the denoiser, by the mask prior, and by every diffusion timestep -
    which is what makes a 10-step x 4-ensemble reverse process affordable.
    """

    def __init__(self, k_neighbors: int = 30, num_rbf: int = 16,
                 relpos_k: int = 32, augment_eps: float = 0.1) -> None:
        super().__init__()
        self.k = k_neighbors
        self.num_rbf = num_rbf
        self.relpos_k = relpos_k
        self.augment_eps = augment_eps
        self.node_raw_dim = 6
        self.edge_raw_dim = 25 * num_rbf + 15 + 4 + (2 * relpos_k + 1)

    def forward(self, coords: torch.Tensor, mask: torch.Tensor,
                training_noise: bool = False) -> dict:
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            coords = coords.float()
            mask = mask.float()
            if training_noise and self.augment_eps > 0:
                coords = coords + self.augment_eps * torch.randn_like(coords)
            B, L = coords.shape[:2]
            ca = coords[:, :, 1]
            atoms = torch.cat([coords, _virtual_cb(coords).unsqueeze(2)], dim=2)  # (B,L,5,3)

            # --- k-NN graph on CA, padded residues pushed to infinity ----------
            d = torch.cdist(ca, ca)
            big = 1e6
            bad = (mask < 0.5).unsqueeze(1) | (mask < 0.5).unsqueeze(2)
            d = d.masked_fill(bad, big)
            d = d + torch.eye(L, device=d.device).unsqueeze(0) * big
            k = int(min(self.k, max(1, L - 1)))
            _, idx = torch.topk(d, k, dim=-1, largest=False)                    # (B,L,K)
            nb_mask = _gather_nodes(mask.unsqueeze(-1), idx).squeeze(-1) * mask.unsqueeze(-1)

            # --- pairwise atom distances (25 banks) ---------------------------
            nb_atoms = _gather_nodes(atoms.reshape(B, L, 15), idx).reshape(B, L, k, 5, 3)
            diff = atoms[:, :, None, :, None, :] - nb_atoms[:, :, :, None, :, :]
            dist = diff.norm(dim=-1)                                            # (B,L,K,5,5)
            e_rbf = _rbf(dist, self.num_rbf).reshape(B, L, k, 25 * self.num_rbf)

            # --- orientation: neighbour atoms in the local frame + rel. rotation
            R = _frames(coords)                                                 # (B,L,3,3)
            v = nb_atoms - ca[:, :, None, None, :]
            v = F.normalize(v, dim=-1)
            e_dir = torch.einsum("blkad,bldc->blkac", v, R).reshape(B, L, k, 15)
            Rn = _gather_nodes(R.reshape(B, L, 9), idx).reshape(B, L, k, 3, 3)
            e_quat = _quaternions(torch.einsum("blda,blkdc->blkac", R, Rn))

            # --- relative sequence position -----------------------------------
            pos = torch.arange(L, device=coords.device)
            off = (idx - pos.view(1, L, 1)).clamp(-self.relpos_k, self.relpos_k) + self.relpos_k
            e_pos = F.one_hot(off, 2 * self.relpos_k + 1).float()

            edge_raw = torch.cat([e_rbf, e_dir, e_quat, e_pos], dim=-1)
            node_raw = _dihedrals(coords) * mask.unsqueeze(-1)
        return {"node_raw": node_raw, "edge_raw": edge_raw, "idx": idx,
                "nb_mask": nb_mask, "mask": mask}


# ---------------------------------------------------------------------------
# message passing
# ---------------------------------------------------------------------------

class MPNNLayer(nn.Module):
    """Neighbour message passing + FFN, with an optional edge update."""

    def __init__(self, hidden: int, edge_dim: int, dropout: float,
                 update_edge: bool = True) -> None:
        super().__init__()
        self.update_edge = update_edge
        cat = 2 * hidden + edge_dim
        self.msg = nn.Sequential(nn.Linear(cat, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden))
        self.norm1, self.norm2 = nn.LayerNorm(hidden), nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(nn.Linear(hidden, 4 * hidden), nn.GELU(),
                                 nn.Linear(4 * hidden, hidden))
        self.drop = nn.Dropout(dropout)
        if update_edge:
            self.emsg = nn.Sequential(nn.Linear(cat, edge_dim), nn.GELU(),
                                      nn.Linear(edge_dim, edge_dim))
            self.norm3 = nn.LayerNorm(edge_dim)

    def forward(self, h, e, idx, nb_mask, mask):
        h_j = _gather_nodes(h, idx)
        h_i = h.unsqueeze(2).expand_as(h_j)
        cat = torch.cat([h_i, h_j, e], dim=-1)
        m = self.msg(cat) * nb_mask.unsqueeze(-1)
        agg = m.sum(2) / nb_mask.sum(2, keepdim=True).clamp(min=1.0)
        h = self.norm1(h + self.drop(agg))
        h = self.norm2(h + self.drop(self.ffn(h)))
        h = h * mask.unsqueeze(-1)
        if self.update_edge:
            h_j = _gather_nodes(h, idx)
            h_i = h.unsqueeze(2).expand_as(h_j)
            e = self.norm3(e + self.drop(self.emsg(torch.cat([h_i, h_j, e], dim=-1))))
            e = e * nb_mask.unsqueeze(-1)
        return h, e


def _timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of a normalised timestep (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
    ang = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


# ---------------------------------------------------------------------------
# (2) the diffusion denoiser  <- paper EGNN_NET
# ---------------------------------------------------------------------------

class DenoisingNet(nn.Module):
    """p_theta(x_0 | x_t, structure, t): time-conditioned, pred_x0 objective."""

    def __init__(self, feat: ProteinFeatures, hidden: int = 128, edge_dim: int = 128,
                 depth: int = 6, dropout: float = 0.1) -> None:
        super().__init__()
        self.node_in = nn.Linear(feat.node_raw_dim, hidden)
        self.edge_in = nn.Linear(feat.edge_raw_dim, edge_dim)
        self.aa_in = nn.Linear(NUM_AA, hidden)
        self.norm_e = nn.LayerNorm(edge_dim)
        self.time_mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(),
                                      nn.Linear(hidden, hidden))
        self.layers = nn.ModuleList(
            MPNNLayer(hidden, edge_dim, dropout, update_edge=(i < depth - 1))
            for i in range(depth))
        self.film = nn.ModuleList(nn.Sequential(nn.SiLU(), nn.Linear(hidden, 2 * hidden))
                                  for _ in range(depth))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, NUM_AA)
        self.hidden = hidden

    def forward(self, x_t: torch.Tensor, feats: dict, t_norm: torch.Tensor) -> torch.Tensor:
        mask, idx, nb_mask = feats["mask"], feats["idx"], feats["nb_mask"]
        h = (self.node_in(feats["node_raw"]) + self.aa_in(x_t)) * mask.unsqueeze(-1)
        e = self.norm_e(self.edge_in(feats["edge_raw"])) * nb_mask.unsqueeze(-1)
        temb = self.time_mlp(_timestep_embedding(t_norm, self.hidden))
        for layer, film in zip(self.layers, self.film):
            h, e = layer(h, e, idx, nb_mask, mask)
            scale, shift = film(temb).unsqueeze(1).chunk(2, dim=-1)
            h = h * (1 + scale) + shift
            h = h * mask.unsqueeze(-1)
        return self.out(self.drop(h))


# ---------------------------------------------------------------------------
# (1) the mask prior  <- paper IPANetPredictor
# ---------------------------------------------------------------------------

class MaskPriorNet(nn.Module):
    """p_prior(x_i | structure, partially observed sequence).

    Stage 1 pretrains it on BERT-style corruption (mask / random-replace / keep);
    stage 2 keeps training it inside the diffusion loop, where its input is the
    denoiser's argmax with the highest-entropy positions re-masked.
    """

    def __init__(self, feat: ProteinFeatures, hidden: int = 128, edge_dim: int = 128,
                 depth: int = 4, dropout: float = 0.2, max_len: int = 1200) -> None:
        super().__init__()
        self.node_in = nn.Linear(feat.node_raw_dim, hidden)
        self.edge_in = nn.Linear(feat.edge_raw_dim, edge_dim)
        self.aa_in = nn.Linear(NUM_AA, hidden)
        self.mask_emb = nn.Parameter(torch.zeros(hidden))
        self.norm_e = nn.LayerNorm(edge_dim)
        self.layers = nn.ModuleList(
            MPNNLayer(hidden, edge_dim, dropout, update_edge=(i < depth - 1))
            for i in range(depth))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, NUM_AA)
        self.register_buffer("pe", self._sinusoidal(max_len, hidden), persistent=False)

    @staticmethod
    def _sinusoidal(max_len: int, dim: int) -> torch.Tensor:
        pe = torch.zeros(max_len, dim)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        return pe

    def forward(self, x_aa: torch.Tensor, aa_mask: torch.Tensor, feats: dict) -> torch.Tensor:
        mask, idx, nb_mask = feats["mask"], feats["idx"], feats["nb_mask"]
        L = x_aa.shape[1]
        aa = self.aa_in(x_aa)
        h_aa = torch.where(aa_mask.unsqueeze(-1) > 0.5,
                           self.mask_emb.to(aa.dtype).view(1, 1, -1).expand_as(aa), aa)
        pe = self.pe[:L].to(h_aa.dtype).unsqueeze(0) if L <= self.pe.shape[0] else 0.0
        h = (h_aa + self.node_in(feats["node_raw"]) + pe) * mask.unsqueeze(-1)
        e = self.norm_e(self.edge_in(feats["edge_raw"])) * nb_mask.unsqueeze(-1)
        for layer in self.layers:
            h, e = layer(h, e, idx, nb_mask, mask)
        return self.out(self.drop(h))


# ---------------------------------------------------------------------------
# MapDiff  <- paper Prior_Diff
# ---------------------------------------------------------------------------

def _cosine_alphas_bar(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Discrete cosine schedule (paper utils.cosine_beta_schedule_discrete)."""
    steps = timesteps + 2
    x = torch.linspace(0, steps, steps)
    ab = torch.cos(0.5 * math.pi * ((x / steps) + s) / (1 + s)) ** 2
    ab = ab / ab[0]
    alphas = (ab[1:] / ab[:-1]).clamp(min=1e-4, max=1.0)
    betas = (1 - alphas).clamp(0, 0.9999)
    return torch.cumprod(1 - betas, dim=0)[: timesteps + 1]


def enable_dropout(module: nn.Module) -> None:
    """MC-dropout: keep every Dropout stochastic while the rest stays in eval."""
    for m in module.modules():
        if isinstance(m, nn.Dropout):
            m.train()


class MapDiff(nn.Module):
    """Mask-prior-guided discrete diffusion over sequences (all three stages)."""

    def __init__(self, features: ProteinFeatures, denoiser: DenoisingNet,
                 prior: MaskPriorNet, timesteps: int = 100,
                 min_mask_ratio: float = 0.4, dev_mask_ratio: float = 0.2,
                 fusion_temp: float = 1.0, noise_type: str = "marginal",
                 entropy_reduction: str = "mean") -> None:
        super().__init__()
        self.features, self.denoiser, self.prior = features, denoiser, prior
        self.timesteps = timesteps
        self.min_mask_ratio, self.dev_mask_ratio = min_mask_ratio, dev_mask_ratio
        self.fusion_temp = fusion_temp
        self.noise_type = noise_type
        self.entropy_reduction = entropy_reduction
        self.register_buffer("alphas_bar", _cosine_alphas_bar(timesteps))
        self.register_buffer("marginal", torch.full((NUM_AA,), 1.0 / NUM_AA))

    # -- transition kernel ---------------------------------------------------

    def _limit(self) -> torch.Tensor:
        if self.noise_type == "uniform":
            return torch.full_like(self.marginal, 1.0 / NUM_AA)
        return self.marginal

    def _q_probs(self, x0: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
        """q(x_t | x_0) = a_bar * x_0 + (1 - a_bar) * m   (closed form of x0 @ Qtb)."""
        m = self._limit().view(1, 1, -1)
        return ab.view(-1, 1, 1) * x0 + (1 - ab.view(-1, 1, 1)) * m

    def _q_sample(self, x0: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
        probs = self._q_probs(x0, ab).clamp_min(1e-9)
        idx = torch.multinomial(probs.reshape(-1, NUM_AA), 1).reshape(probs.shape[:2])
        return F.one_hot(idx, NUM_AA).float()

    def _posterior(self, x_t: torch.Tensor, p0: torch.Tensor,
                   ab_t: torch.Tensor, ab_s: torch.Tensor) -> torch.Tensor:
        """sum_{x0} p_theta(x0) q(x_{t-1} | x_t, x0), closed form for the
        uniform / marginal kernels (identical to the paper's 20x20 formulation)."""
        m = self._limit().view(1, 1, -1)
        ab_t, ab_s = ab_t.view(-1, 1, 1), ab_s.view(-1, 1, 1)
        beta_eff = (1.0 - ab_t / ab_s.clamp_min(1e-9)).clamp(0.0, 1.0)   # DDIM-style Qt
        m_c = (m * x_t).sum(-1, keepdim=True)                            # m at the x_t class
        left = beta_eff * m_c + (1 - beta_eff) * x_t                     # x_t @ Qt^T
        denom = (ab_t * x_t + (1 - ab_t) * m_c).clamp_min(1e-9)          # x_0 @ Qtb @ x_t^T
        share = (p0 / denom).sum(-1, keepdim=True)
        unnorm = left * (ab_s * p0 / denom + (1 - ab_s) * m * share)
        unnorm = unnorm.clamp_min(1e-9)
        return unnorm / unnorm.sum(-1, keepdim=True)

    # -- entropy-guided mask prior ------------------------------------------

    def _entropy(self, log_probs: torch.Tensor) -> torch.Tensor:
        ent = -(log_probs.exp() * log_probs)
        return ent.mean(-1) if self.entropy_reduction == "mean" else ent.sum(-1)

    def _mask_ratio(self, ab: torch.Tensor) -> torch.Tensor:
        """sin_mask_ratio_adapter: more re-masking early (noisy) than late."""
        return self.min_mask_ratio + torch.sin((1 - ab) * math.pi * 0.5) * self.dev_mask_ratio

    @staticmethod
    def _entropy_mask(entropy: torch.Tensor, mask: torch.Tensor,
                      ratio: torch.Tensor) -> torch.Tensor:
        """Per-chain top-`ratio` fraction of residues by predictive entropy."""
        B, L = entropy.shape
        ent = entropy.masked_fill(mask < 0.5, float("-inf"))
        order = ent.argsort(dim=-1, descending=True)
        rank = torch.empty_like(order)
        rank.scatter_(1, order, torch.arange(L, device=ent.device).expand(B, L))
        n_valid = mask.sum(-1)
        n_mask = torch.clamp((ratio.reshape(-1) * n_valid).round(), min=1.0)
        return ((rank < n_mask.unsqueeze(-1)) & (mask > 0.5)).float()

    def _fuse(self, logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
        """fuse_logits_by_log_probs: weight each expert by softmax(-entropy)."""
        ea = self._entropy(F.log_softmax(logits_a.float(), dim=-1))
        eb = self._entropy(F.log_softmax(logits_b.float(), dim=-1))
        w = torch.softmax(-torch.stack([ea, eb], 0) / self.fusion_temp, dim=0)
        return w[0].unsqueeze(-1) * logits_a + w[1].unsqueeze(-1) * logits_b

    def _guided_logits(self, base_logits: torch.Tensor, feats: dict,
                       ab: torch.Tensor) -> torch.Tensor:
        """One mask-prior guidance pass: re-mask the denoiser's most uncertain
        positions, refine with the prior, fuse the two logit sets by entropy."""
        log_probs = F.log_softmax(base_logits.float(), dim=-1)
        sel = self._entropy_mask(self._entropy(log_probs), feats["mask"], self._mask_ratio(ab))
        x_hat = F.one_hot(log_probs.argmax(-1), NUM_AA).to(base_logits.dtype)
        prior_logits = self.prior(x_hat, sel, feats)
        return self._fuse(base_logits, prior_logits), prior_logits, sel

    # -- STAGE 1: mask-prior pretraining ------------------------------------

    def pretrain_loss(self, coords, mask, labels, candi_rate=0.6, mask_rate=0.8,
                      replace_rate=0.1):
        """BERT-style masked residue prediction (paper CollatorIPAPretrain)."""
        feats = self.features(coords, mask, training_noise=self.training)
        x0 = F.one_hot(labels.clamp_min(0), NUM_AA).float()
        r = torch.rand_like(mask)
        candidate = (r < candi_rate) & (mask > 0.5)
        r2 = torch.rand_like(mask)
        is_mask = candidate & (r2 < mask_rate)
        is_replace = candidate & (r2 >= mask_rate) & (r2 < mask_rate + replace_rate)
        rnd = F.one_hot(torch.randint(0, NUM_AA, labels.shape, device=labels.device), NUM_AA)
        x_in = torch.where(is_replace.unsqueeze(-1), rnd.float(), x0)
        logits = self.prior(x_in, is_mask.float(), feats)
        sel = candidate
        loss = F.cross_entropy(logits[sel].float(), labels[sel]) if sel.any() \
            else logits.sum() * 0.0
        with torch.no_grad():
            acc = ((logits[sel].argmax(-1) == labels[sel]).float().mean()
                   if sel.any() else torch.zeros((), device=logits.device))
        return loss, acc

    # -- STAGE 2: diffusion training ----------------------------------------

    def diffusion_loss(self, coords, mask, labels):
        """Paper Prior_Diff.forward: CE(pred_x0) + CE(prior on the re-masked set)."""
        feats = self.features(coords, mask, training_noise=self.training)
        B = coords.shape[0]
        x0 = F.one_hot(labels.clamp_min(0), NUM_AA).float() * mask.unsqueeze(-1)
        t_int = torch.randint(1, self.timesteps + 1, (B,), device=coords.device)
        ab = self.alphas_bar[t_int]
        x_t = self._q_sample(x0, ab) * mask.unsqueeze(-1)
        base_logits = self.denoiser(x_t, feats, t_int.float() / self.timesteps)
        valid = mask > 0.5
        base_loss = F.cross_entropy(base_logits[valid].float(), labels[valid])
        with torch.no_grad():
            log_probs = F.log_softmax(base_logits.float(), dim=-1)
            sel = self._entropy_mask(self._entropy(log_probs), mask, self._mask_ratio(ab))
            x_hat = F.one_hot(log_probs.argmax(-1), NUM_AA).float()
        prior_logits = self.prior(x_hat, sel, feats)
        pick = sel > 0.5
        mask_loss = F.cross_entropy(prior_logits[pick].float(), labels[pick]) if pick.any() \
            else prior_logits.sum() * 0.0
        with torch.no_grad():
            acc = (base_logits[valid].argmax(-1) == labels[valid]).float().mean()
        return base_loss, mask_loss, acc

    def forward(self, coords, mask, labels, mode: str = "diffusion"):
        """Single entry point so DDP sees every stage's graph."""
        if mode == "pretrain":
            loss, acc = self.pretrain_loss(coords, mask, labels)
            return loss, acc
        base_loss, mask_loss, acc = self.diffusion_loss(coords, mask, labels)
        return base_loss, mask_loss, acc

    # -- (3) inference: MC-dropout ensembled DDIM ----------------------------

    @torch.no_grad()
    def mc_ddim_sample(self, feats: dict, stride: int = 10, diverse: bool = True):
        """One reverse trajectory; returns the fused logits of the final step."""
        mask = feats["mask"]
        B, L = mask.shape
        limit = self._limit().view(1, 1, -1).expand(B, L, NUM_AA)
        idx = torch.multinomial(limit.reshape(-1, NUM_AA), 1).reshape(B, L)
        x_t = F.one_hot(idx, NUM_AA).float() * mask.unsqueeze(-1)
        logits = None
        for s_int in reversed(range(0, self.timesteps, stride)):
            t_int = min(s_int + stride, self.timesteps)
            ab_t = self.alphas_bar[t_int].expand(B)
            ab_s = self.alphas_bar[s_int].expand(B)
            tn = torch.full((B,), t_int / self.timesteps, device=mask.device)
            base_logits = self.denoiser(x_t, feats, tn)
            logits, _, _ = self._guided_logits(base_logits, feats, ab_t)
            if s_int == 0:
                break
            p0 = torch.softmax(logits.float(), dim=-1)
            probs = self._posterior(x_t, p0, ab_t, ab_s)
            if diverse:
                nxt = torch.multinomial(probs.reshape(-1, NUM_AA).clamp_min(1e-9), 1)
                nxt = nxt.reshape(B, L)
            else:
                nxt = probs.argmax(-1)
            x_t = F.one_hot(nxt, NUM_AA).float() * mask.unsqueeze(-1)
        return logits

    @torch.no_grad()
    def ensemble_logits(self, coords, mask, stride: int = 10, ensemble: int = 4,
                        diverse: bool = True, return_members: bool = False):
        """MC-dropout ensembling: average the fused logits over `ensemble`
        stochastic trajectories (paper ensemble_num 50, cut to 25 for the wall).

        With ``return_members`` the individual trajectories are handed back too -
        each is a self-consistent sequence hypothesis, which is a better source of
        the diversity best-of-N scTM rewards than per-position temperature noise."""
        feats = self.features(coords, mask, training_noise=False)
        acc, members = None, []
        for _ in range(max(1, ensemble)):
            lg = self.mc_ddim_sample(feats, stride=stride, diverse=diverse).float()
            acc = lg if acc is None else acc + lg
            if return_members:
                members.append(lg)
        mean = acc / max(1, ensemble)
        return (mean, members) if return_members else mean


# ---------------------------------------------------------------------------

def build_model(config: dict) -> MapDiff:
    m = (config or {}).get("model", {}) if isinstance(config, dict) else {}
    d = (config or {}).get("diffusion", {}) if isinstance(config, dict) else {}
    hidden = int(m.get("hidden_dim", 128))
    edge_dim = int(m.get("edge_dim", 128))
    dropout = float(m.get("dropout", 0.1))
    feat = ProteinFeatures(k_neighbors=int(m.get("k_neighbors", 30)),
                           num_rbf=int(m.get("num_rbf", 16)),
                           relpos_k=int(m.get("relpos_k", 32)),
                           augment_eps=float(m.get("augment_eps", 0.1)))
    denoiser = DenoisingNet(feat, hidden=hidden, edge_dim=edge_dim,
                            depth=int(m.get("denoiser_layers", 6)), dropout=dropout)
    prior = MaskPriorNet(feat, hidden=hidden, edge_dim=edge_dim,
                         depth=int(m.get("prior_layers", 4)),
                         dropout=float(m.get("prior_dropout", 0.2)))
    return MapDiff(feat, denoiser, prior,
                   timesteps=int(d.get("timesteps", 100)),
                   min_mask_ratio=float(d.get("min_mask_ratio", 0.4)),
                   dev_mask_ratio=float(d.get("dev_mask_ratio", 0.2)),
                   fusion_temp=float(d.get("fusion_temp", 1.0)),
                   noise_type=str(d.get("noise_type", "marginal")),
                   entropy_reduction=str(d.get("entropy_reduction", "mean")))

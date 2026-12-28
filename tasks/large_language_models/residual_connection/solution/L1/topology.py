"""mHC — Manifold-Constrained Hyper-Connections (DeepSeek, arXiv:2512.24880).

Faithful reimplementation of Eq. (7)-(9) at sublayer granularity (the paper
unrolls each block into Attention and FFN junctions, Fig. 3 caption):

    x_vec  = RMSNorm(vec(x_j))                      # x_j in R^{n x C}
    [Hpre~, Hpost~, Hres~] = alpha * (x_vec @ phi) + b
    Hpre  = sigmoid(Hpre~)                          # R^{1 x n}
    Hpost = 2 * sigmoid(Hpost~)                     # R^{1 x n}
    Hres  = SinkhornKnopp(exp(Hres~), t_max=20)     # doubly stochastic, R^{n x n}
    layer input   = Hpre @ x_j
    x_{j+1}       = Hres @ x_j + Hpost^T @ F(...)

Paper-pinned constants: n = 4, t_max = 20, gate init alpha = 0.01.
Choices where the paper is silent (documented in reference.md): static biases b
init 0; phi init N(0, 0.02); stream entry = broadcast of the embedding; readout
= mean over streams (scale-invariant under the final RMSNorm); RMSNorm of the
flattened stream carries no separate gain (the paper folds it into phi).
Mixed precision: the ENTIRE coefficient path (flattened-stream RMSNorm, phi
projection, sigma / Sinkhorn) runs in genuine fp32 under an autocast-disabled
region — the phi matmul is ~0.3% of backbone FLOPs, so there is no reason to
let bf16 rounding perturb the routing logits. Stream mixing (the big
einsums) stays bf16. Sinkhorn runs in the log domain for backward stability
(see sinkhorn_knopp docstring; the exp/divide form NaN'd its backward once
trained logit spans crossed ~88).

Performance note: each of the read and write paths is a single torch.compile'd
graph shared by all junctions (per-junction params are tensor arguments — a
Python junction index would trigger one dynamo specialization per junction,
2L of them). Eager, this topology is launch-bound: ~40 Sinkhorn kernels plus
three tiny strided-batched einsums per junction, x2L junctions per micro-step.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from climb.topology import ResidualTopology


def sinkhorn_knopp(logits: torch.Tensor, n_iter: int = 20) -> torch.Tensor:
    """Project [..., n, n] onto the Birkhoff polytope. Eq. (9): M_t = Tr(Tc(M)).

    Log-domain iteration (subtract logsumexp over columns, then rows): the
    SAME fixed point as exp/normalize (benign-input outputs match to ~2e-7),
    but backward-stable. The exp/divide form divides by column sums that
    underflow once the logit span exceeds ~-ln(fp32 subnormal) ≈ 88; its
    forward stays finite while the division backward overflows to NaN —
    measured as the loss-finite/grad_norm-NaN aborts in the v3 campaign.
    logsumexp's backward is a softmax (bounded [0,1]) at every step, so
    gradients stay finite and nonzero at arbitrary spans. Temperature is 1
    and ordering is column-then-row, per the paper; t_max iterations only
    approximate double stochasticity for wide logits (documented)."""
    z = logits
    for _ in range(n_iter):
        z = z - torch.logsumexp(z, dim=-2, keepdim=True)   # columns
        z = z - torch.logsumexp(z, dim=-1, keepdim=True)   # rows
    return z.exp()


class MHCTopology(ResidualTopology):
    N_STREAMS = 4
    T_MAX = 20
    ALPHA_INIT = 0.01

    def __init__(self, cfg):
        super().__init__(cfg)
        n, c, j = self.N_STREAMS, cfg.d_model, cfg.n_sublayer
        self.n = n
        # per-junction dynamic projections phi: [nC, n^2 + 2n]
        self.phi = nn.Parameter(torch.randn(j, n * c, n * n + 2 * n) * 0.02)
        self.alpha_pre = nn.Parameter(torch.full((j,), self.ALPHA_INIT))
        self.alpha_post = nn.Parameter(torch.full((j,), self.ALPHA_INIT))
        self.alpha_res = nn.Parameter(torch.full((j,), self.ALPHA_INIT))
        self.b_pre = nn.Parameter(torch.zeros(j, n))
        self.b_post = nn.Parameter(torch.zeros(j, n))
        self.b_res = nn.Parameter(torch.zeros(j, n, n))
        self._cache = {}
        self._read_fn = self._read_impl
        self._write_fn = self._write_impl

    def _read_impl(self, state, phi, a_pre, a_post, a_res, b_pre, b_post, b_res):
        """One graph: coefficients + the stream read. Returns (x, hpost, hres).
        The whole coefficient path (RMSNorm -> phi projection -> sigma /
        Sinkhorn) runs in genuine fp32 with autocast disabled — the routing
        logits are the stability-critical quantity, and reference.md pins the
        coefficient path to fp32. Stream mixing stays bf16 outside."""
        n = self.n
        vec = state.reshape(*state.shape[:2], n * state.shape[-1])
        with torch.autocast(vec.device.type, enabled=False):
            v = F.rms_norm(vec.float(), (vec.shape[-1],), eps=1e-5)
            raw = v @ phi
            hpre = torch.sigmoid(a_pre * raw[..., :n] + b_pre)
            hpost = 2.0 * torch.sigmoid(a_post * raw[..., n:2 * n] + b_post)
            hres_logit = a_res * raw[..., 2 * n:].view(*raw.shape[:-1], n, n) + b_res
            hres = sinkhorn_knopp(hres_logit, self.T_MAX)
        x = torch.einsum("btn,btnc->btc", hpre.to(state.dtype), state)
        return x, hpost, hres

    def _write_impl(self, state, hpost, hres, out):
        """One graph: doubly-stochastic mixing + the gated write."""
        mixed = torch.einsum("btij,btjc->btic", hres.to(state.dtype), state)
        return mixed + hpost.to(out.dtype).unsqueeze(-1) * out.unsqueeze(2)

    def compile_hot_paths(self):
        self._read_fn = torch.compile(self._read_impl, dynamic=False)
        self._write_fn = torch.compile(self._write_impl, dynamic=False)
        return self

    def init_state(self, emb):
        self._cache.clear()
        return emb.unsqueeze(2).expand(-1, -1, self.n, -1).contiguous()

    def read(self, state, j):
        x, hpost, hres = self._read_fn(
            state, self.phi[j], self.alpha_pre[j], self.alpha_post[j],
            self.alpha_res[j], self.b_pre[j], self.b_post[j], self.b_res[j])
        self._cache[j] = (hpost, hres)
        return x

    def write(self, state, j, out):
        hpost, hres = self._cache.pop(j)
        return self._write_fn(state, hpost, hres, out)

    def readout(self, state):
        return state.mean(dim=2)

"""Continuous normalizing flow trained by flow matching (arXiv:2506.18987, sec. 3-4).

Coordinates
    y in (0,1)^16          Chili random numbers (the flow's data space)
    z = logit(y(1-eps)+eps/2) in R^16   (eps = 1e-6)
    z0 ~ N(0, I)  --ODE(t: 0->1)-->  z1,  y = logit^{-1}(z1)
Density
    log q_y(y | h) = log N(z0) - int_0^1 div v dt + log|dz/dy|
Models
    VectorField        MLP 4x512 SELU on [z, Fourier(t), emb(h)]         (the paper's network)
    TokenVectorField   6 particle tokens (4 gluons, t-bar, global) with kinematic
                       features and per-particle helicity bits, 2 pre-LN attention
                       blocks; attention is written out explicitly because the fused
                       kernel has no forward-mode derivative (needed for the exact
                       divergence).
Training   L = E[ w~ ||v(z_t, t | h) - (z1 - z0)||^2 ],  z_t = t z1 + (1-t) z0,  t ~ U^{2/3}
Divergence exact: the batch is replicated 16x with unit tangents and one forward-mode
           JVP yields all diagonal Jacobian entries.
ODE        fixed-step RK4.
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn as nn

EPS_AFF = 1e-6
LOG_2PI = math.log(2.0 * math.pi)
DIM = 16
N_HEL = 256
BLOCK = 32


# ----------------------------------------------------------------------------- coordinates
def logit_fwd(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    t = y * (1.0 - EPS_AFF) + EPS_AFF / 2
    z = torch.log(t) - torch.log1p(-t)
    ld = (math.log(1.0 - EPS_AFF) - torch.log(t) - torch.log1p(-t)).sum(1)
    return z, ld


def logit_inv(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    t = torch.sigmoid(z)
    y = (t - EPS_AFF / 2) / (1.0 - EPS_AFF)
    ld = (math.log(1.0 - EPS_AFF) + nn.functional.softplus(-z) + nn.functional.softplus(z)).sum(1)
    return y, ld


# ----------------------------------------------------------------------------- models
class VectorField(nn.Module):
    """The paper's MLP vector field with helicity embedding."""

    def __init__(self, dim: int = DIM, n_hel: int = N_HEL, emb_dim: int = 256, width: int = 512,
                 depth: int = 4, n_fourier: int = 8):
        super().__init__()
        self.dim, self.conditional = dim, True
        self.register_buffer("freqs", 2.0 ** torch.arange(n_fourier).float() * math.pi)
        self.emb = nn.Embedding(n_hel, emb_dim)
        d_in = dim + 2 * n_fourier + emb_dim
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SELU()]
            d = width
        layers += [nn.Linear(d, dim)]
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 1.0 / math.sqrt(m.in_features))
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.net[-1].weight)              # identity flow at initialisation
        nn.init.normal_(self.emb.weight, 0.0, 1.0)

    def forward(self, z: torch.Tensor, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        tt = t.unsqueeze(-1) * self.freqs
        return self.net(torch.cat([z, torch.sin(tt), torch.cos(tt), self.emb(h)], dim=-1))


class _AttnBlock(nn.Module):
    """Pre-LN transformer block with explicit attention (forward-mode AD compatible)."""

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.h, self.dh = n_heads, d // n_heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, self.dh).unbind(2)
        att = torch.softmax(torch.einsum("bthd,bshd->bhts", q, k) / math.sqrt(self.dh), dim=-1)
        o = torch.einsum("bhts,bshd->bthd", att, v).reshape(B, T, d)
        x = x + self.proj(o)
        return x + self.ff(self.ln2(x))


class TokenVectorField(nn.Module):
    """Particle-token transformer vector field.

    The 16 Chili numbers are split into 6 tokens: 4 gluon blocks (3 numbers each:
    pT, rapidity, relative azimuth), the t-bar block (3) and the global block (1).
    Gluon tokens carry kinematic features (log pT, rapidity, cos/sin of the absolute
    azimuth, reconstructed with Chili's running reference) so attention sees pairwise
    structure directly; each particle token gets its own helicity-bit embedding, the
    global token the incoming and top helicity bits. Block order carries meaning in
    y-space (the relative azimuths), so a positional embedding is kept - this is not
    an equivariant network.
    """

    def __init__(self, dim: int = DIM, n_hel: int = N_HEL, d_model: int = 128, n_layers: int = 2,
                 n_heads: int = 4, n_fourier: int = 8):
        super().__init__()
        assert dim == DIM
        self.dim, self.conditional, self.n_fourier = dim, True, n_fourier
        self.register_buffer("freqs", 2.0 ** torch.arange(n_fourier).float() * math.pi)
        d = d_model
        self.in_gluon = nn.Linear(3 + 4, d)
        self.in_tb = nn.Linear(3, d)
        self.in_glob = nn.Linear(1 + 2 * n_fourier, d)
        self.pos = nn.Embedding(6, d)
        self.hel = nn.Embedding(2, d)
        self.hel_glob = nn.Embedding(16, d)
        self.t_emb = nn.Linear(2 * n_fourier, d)
        self.enc = nn.ModuleList([_AttnBlock(d, n_heads) for _ in range(n_layers)])
        self.out_gluon, self.out_tb, self.out_glob = nn.Linear(d, 3), nn.Linear(d, 3), nn.Linear(d, 1)
        for m in (self.out_gluon, self.out_tb, self.out_glob):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, z: torch.Tensor, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        from sym import S_CMS, PT2MIN, PT2MAX
        B = z.shape[0]
        y = torch.sigmoid(z)
        yg = y[:, :12].reshape(B, 4, 3)
        r_pt, r_y = yg[..., 0].clamp(1e-6, 1 - 1e-6), yg[..., 1]
        pt2 = 1.0 / (1.0 / PT2MIN + r_pt * (1.0 / PT2MAX - 1.0 / PT2MIN))
        yb = torch.acosh(torch.sqrt(S_CMS / 4 / pt2).clamp_min(1.0 + 1e-6))
        rap = -yb + 2 * yb * r_y
        ptk = torch.sqrt(pt2)
        phi_abs = []
        psx = torch.zeros(B, dtype=z.dtype, device=z.device)
        psy = torch.zeros_like(psx)
        for k in range(4):
            ref = torch.where((psx == 0) & (psy == 0), torch.full_like(psx, -math.pi / 2), torch.atan2(psy, psx))
            ph = 2 * math.pi * yg[:, k, 2] + ref
            phi_abs.append(ph)
            psx = psx + ptk[:, k] * torch.cos(ph)
            psy = psy + ptk[:, k] * torch.sin(ph)
        phi_abs = torch.stack(phi_abs, 1)
        feat_g = torch.stack([torch.log(ptk / 20.0), rap / 5.0, torch.cos(phi_abs), torch.sin(phi_abs)], -1)
        tt = t.unsqueeze(-1) * self.freqs
        tf = torch.cat([torch.sin(tt), torch.cos(tt)], -1)
        tok_g = self.in_gluon(torch.cat([z[:, :12].reshape(B, 4, 3), feat_g], -1))
        tok_tb = self.in_tb(z[:, 12:15]).unsqueeze(1)
        tok_gl = self.in_glob(torch.cat([z[:, 15:16], tf], -1)).unsqueeze(1)
        tok = torch.cat([tok_g, tok_tb, tok_gl], 1) + self.pos.weight.unsqueeze(0)
        bits = torch.stack([(h >> (4 + k)) & 1 for k in range(4)] + [(h >> 3) & 1], 1)
        tok = tok + torch.cat([self.hel(bits), self.hel_glob(h & 0b1111).unsqueeze(1)], 1)
        tok = tok + self.t_emb(tf).unsqueeze(1)
        o = tok
        for blk in self.enc:
            o = blk(o)
        return torch.cat([self.out_gluon(o[:, :4]).reshape(B, 12), self.out_tb(o[:, 4]), self.out_glob(o[:, 5])], -1)


def build_model(mcfg: dict) -> nn.Module:
    arch = str(mcfg.get("arch", "mlp"))
    if arch == "xf":
        return TokenVectorField(d_model=int(mcfg.get("d_model", 128)), n_layers=int(mcfg.get("n_layers", 2)),
                                n_heads=int(mcfg.get("n_heads", 4)))
    if arch == "mlp":
        return VectorField(emb_dim=int(mcfg.get("emb_dim", 256)), width=int(mcfg.get("width", 512)),
                           depth=int(mcfg.get("depth", 4)))
    raise ValueError(f"unknown arch {arch!r}")


# ----------------------------------------------------------------------------- objective
def sample_t(n: int, device) -> torch.Tensor:
    """p(t) ∝ t^{1/2}  (the paper's alpha = 1)."""
    return torch.rand(n, device=device) ** (2.0 / 3.0)


def fm_loss(model, z1: torch.Tensor, w: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Weighted flow-matching loss on the linear interpolant; w normalised to mean 1."""
    z0 = torch.randn_like(z1)
    t = sample_t(z1.shape[0], z1.device)
    tt = t.unsqueeze(-1)
    zt = (1.0 - tt) * z0 + tt * z1
    v = model(zt, t, h)
    return (w * ((v - (z1 - z0)) ** 2).sum(1)).mean()


# ----------------------------------------------------------------------------- exact divergence + ODE
def vf_and_div(model, z: torch.Tensor, t: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    B, d = z.shape
    z_rep, t_rep, h_rep = z.repeat(d, 1), t.repeat(d), h.repeat(d)
    tangent = torch.eye(d, device=z.device, dtype=z.dtype).repeat_interleave(B, dim=0)
    v_rep, jv = torch.func.jvp(lambda zz: model(zz, t_rep, h_rep), (z_rep,), (tangent,))
    div = jv.view(d, B, d).diagonal(dim1=0, dim2=2).sum(-1)
    return v_rep[:B], div


def integrate(model, z: torch.Tensor, h: torch.Tensor, t0: float, t1: float, n_steps: int,
              chunk: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """RK4 from t0 to t1; returns (z(t1), int div v dt)."""
    if chunk is not None and z.shape[0] > chunk:
        outs = [integrate(model, z[i:i + chunk], h[i:i + chunk], t0, t1, n_steps)
                for i in range(0, z.shape[0], chunk)]
        return torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs])
    dt = (t1 - t0) / n_steps
    D = torch.zeros(z.shape[0], device=z.device, dtype=z.dtype)
    tvec = torch.full((z.shape[0],), t0, device=z.device, dtype=z.dtype)
    for _ in range(n_steps):
        k1, d1 = vf_and_div(model, z, tvec, h)
        k2, d2 = vf_and_div(model, z + 0.5 * dt * k1, tvec + 0.5 * dt, h)
        k3, d3 = vf_and_div(model, z + 0.5 * dt * k2, tvec + 0.5 * dt, h)
        k4, d4 = vf_and_div(model, z + dt * k3, tvec + dt, h)
        z = z + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        D = D + dt / 6.0 * (d1 + 2 * d2 + 2 * d3 + d4)
        tvec = tvec + dt
    return z, D


def log_normal(z: torch.Tensor) -> torch.Tensor:
    return -0.5 * (z * z).sum(1) - 0.5 * z.shape[1] * LOG_2PI


@torch.no_grad()
def sample(model, n: int, h: torch.Tensor, n_steps: int, device, chunk: int | None = None,
           generator: torch.Generator | None = None, z0: torch.Tensor | None = None
           ) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw n events conditioned on h (n,): returns (y float64 (n,16), log q_y(y|h) float64)."""
    if z0 is None:
        z0 = torch.randn(n, DIM, device=device, generator=generator)
    z1, D = integrate(model, z0, h, 0.0, 1.0, n_steps, chunk)
    y, ld = logit_inv(z1.double())
    return y.clamp(0.0, 1.0), log_normal(z0).double() - D.double() + ld


@torch.no_grad()
def sample_adaptive(model, n: int, h: torch.Tensor, n_steps: int, device, chunk: int | None = None,
                    generator: torch.Generator | None = None, check_steps: int = 0, refine_steps: int = 0,
                    refine_frac: float = 0.01, refine_abs: float = 0.1
                    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """sample() with step-size control on the density.

    Fixed-step RK4 is accurate on the bulk but a rare stiff trajectory can be
    mis-integrated by units of log q; at millions of events such an event carries
    an absurd weight and alone decides eps_0.001 (measured 2026-09-06: 32 steps,
    4.2M events, three seeds - one lost >50% of the integral to one event). The
    control: integrate every draw twice, with n_steps and with the much coarser
    check_steps; the disagreement is a Richardson-type error estimate for the
    fine solution. Draws whose disagreement exceeds refine_abs, or lies in the top
    refine_frac, are re-integrated with refine_steps and take that density.
    Costs (check_steps + refine_frac*refine_steps)/n_steps extra; returns the
    diagnostics of the pass as a dict.
    """
    z0 = torch.randn(n, DIM, device=device, generator=generator)
    y, lq = sample(model, n, h, n_steps, device, chunk, z0=z0)
    info = {"n": int(n), "refined": 0, "max_disagreement": 0.0, "threshold": 0.0}
    if check_steps <= 0 or refine_steps <= 0:
        return y, lq, info
    _, lq_c = sample(model, n, h, check_steps, device, chunk, z0=z0)
    delta = (lq - lq_c).abs()
    k = max(1, int(refine_frac * n))
    thr = min(float(refine_abs), float(torch.topk(delta, k).values[-1]))
    flag = delta >= thr
    info.update({"max_disagreement": float(delta.max()), "threshold": thr, "refined": int(flag.sum())})
    if bool(flag.any()):
        y_r, lq_r = sample(model, int(flag.sum()), h[flag], refine_steps, device, chunk, z0=z0[flag])
        y = y.clone(); lq = lq.clone()
        y[flag] = y_r
        lq[flag] = lq_r
    return y, lq, info


@torch.no_grad()
def log_prob(model, y: torch.Tensor, h: torch.Tensor, n_steps: int, device,
             chunk: int | None = None, *, check_steps: int = 0, refine_steps: int = 0,
             refine_abs: float = 0.05) -> torch.Tensor:
    """Exact-divergence backward RK4 density log q_y(y | h) on per-event queries.

    Strictly per-event (no batch-dependent top-k selection) so outputs are
    invariant to query batch size and ordering. If adaptive refinement is
    configured (``check_steps > 0`` and ``refine_steps > n_steps``), integrates
    with ``refine_steps`` directly when a coarse check disagrees by more than
    ``refine_abs`` (or is non-finite). Divergent corner trajectories map to
    ``-inf`` rather than NaN.
    """
    yt = y.to(device=device, dtype=torch.float64).clamp(0.0, 1.0)
    ht = h.to(device=device, dtype=torch.long)
    z1, ld = logit_fwd(yt)
    z1_f = z1.float()

    def _bwd(zf: torch.Tensor, hf: torch.Tensor, steps: int) -> torch.Tensor:
        z0, D_bwd = integrate(model, zf, hf, 1.0, 0.0, steps, chunk)
        # Integrating t: 1 -> 0 has dt < 0, so D_bwd = -D_fwd and log q uses + D_bwd.
        z0_d = z0.double()
        D_d = D_bwd.double()
        ok = torch.isfinite(z0_d).all(dim=1) & torch.isfinite(D_d)
        raw = log_normal(torch.where(torch.isfinite(z0_d), z0_d, 0.0)) + torch.where(torch.isfinite(D_d), D_d, 0.0)
        return torch.where(ok & torch.isfinite(raw), raw, torch.full_like(raw, -math.inf))

    use_steps = int(n_steps)
    if check_steps > 0 and refine_steps > use_steps:
        # Purely per-event refinement avoids any batch-order/size dependence.
        lq = _bwd(z1_f, ht, use_steps)
        lq_c = _bwd(z1_f, ht, int(check_steps))
        need = (~torch.isfinite(lq)) | (~torch.isfinite(lq_c)) | ((lq - lq_c).abs() >= float(refine_abs))
        if bool(need.any()):
            lq = lq.clone()
            lq[need] = _bwd(z1_f[need], ht[need], int(refine_steps))
    else:
        lq = _bwd(z1_f, ht, use_steps)
    out = lq + ld
    return torch.where(torch.isnan(out) | torch.isposinf(out), torch.full_like(out, -math.inf), out)


def unwrap(model):
    for _ in range(4):
        model = getattr(model, "_orig_mod", getattr(model, "module", model))
    return model


# ----------------------------------------------------------------------------- multi-GPU generation
def generate_blocks(ckpt_path: str, n_blocks: int, ode_steps: int, chunk: int, seed: int,
                    devices: list[int] | None = None, timeout: float = 7200.0, check_steps: int = 0,
                    refine_steps: int = 0, refine_frac: float = 0.01, refine_abs: float = 0.1):
    """Sample n_blocks blocks (one helicity each) with the flow saved at ckpt_path,
    spread over `devices` (default: every visible GPU), one PROCESS per GPU
    (gen_worker.py). Returns numpy (y, h_blocks, log_q) with
    log_q = log p_model(h) + log q(y | h). check_steps > 0 enables the step-size
    control of sample_adaptive.

    Processes, not threads: forward-mode AD keeps a process-global level stack and
    two threads integrating at once fail with "no level exists"."""
    import numpy as np
    import subprocess
    import sys
    import tempfile
    if devices is None:
        devices = list(range(torch.cuda.device_count()))
    if not devices:
        raise RuntimeError("sampling needs a GPU")
    per = [n_blocks // len(devices) + (1 if i < n_blocks % len(devices) else 0) for i in range(len(devices))]
    worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_worker.py")
    with tempfile.TemporaryDirectory(prefix="task_gen_") as tmp:
        procs, outs = [], []
        for i, dev in enumerate(devices):
            out = os.path.join(tmp, f"part{i}.npz")
            outs.append(out)
            cmd = [sys.executable, worker, str(i), str(dev), ckpt_path, str(per[i]), str(ode_steps), str(chunk),
                   str(seed), out, str(check_steps), str(refine_steps), str(refine_frac), str(refine_abs)]
            procs.append(subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE))
        errs = []
        for i, pr in enumerate(procs):
            try:
                _o, e = pr.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                pr.kill()
                errs.append(f"cuda:{devices[i]}: timeout")
                continue
            if pr.returncode != 0 or not os.path.isfile(outs[i]):
                tail = " | ".join((e or b"").decode("utf-8", "replace").strip().splitlines()[-4:])
                errs.append(f"cuda:{devices[i]}: rc={pr.returncode} {tail}")
        if errs:
            raise RuntimeError("generation failed: " + " || ".join(errs))
        parts = [np.load(o) for o in outs]
        return (np.concatenate([p["y"] for p in parts]), np.concatenate([p["h"] for p in parts]),
                np.concatenate([p["log_q"] for p in parts]))

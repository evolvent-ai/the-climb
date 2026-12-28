"""ACC5FL: learned depth-moment accumulators for residual routing.

Five running tensors summarize preceding sublayer outputs under learned
kernels. Each junction reads their learned mixture through a token-dependent
sigmoid gate. Initial kernels encode the residual sum, embedding, attention
parity, and two depth ramps; flat read weights preserve the selected method.
The primary accumulator is FP32 and auxiliary accumulators are BF16, exactly
as in the original implementation. The frozen trainer supplies the shared
AdamW recipe. This module contains only the submitted method and interface;
unselected campaign variants are preserved in the research archive.
"""
import torch

import torch.nn as nn

import torch.nn.functional as F

from .config import ModelConfig

class ResidualTopology(nn.Module):
    """Interface. Subclass and register via TrainConfig.topology."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

    def init_state(self, emb: torch.Tensor):
        raise NotImplementedError

    def read(self, state, j: int) -> torch.Tensor:
        raise NotImplementedError

    def write(self, state, j: int, out: torch.Tensor):
        raise NotImplementedError

    def readout(self, state) -> torch.Tensor:
        raise NotImplementedError

    def compile_hot_paths(self):
        return self

class BaselineTopology(ResidualTopology):
    """Standard pre-norm residual: h <- h + sublayer(norm(h))."""

    def init_state(self, emb):
        return emb

    def read(self, state, j):
        return state

    def write(self, state, j, out):
        return state + out

    def readout(self, state):
        return state

def _mix(c, Ms):
    """x = sum_r c[..., r] * Ms[r].  c [B,T,R] fp32, Ms[0] native, rest bf16."""
    x = c[..., 0:1] * Ms[0]
    for r in range(1, len(Ms)):
        x = x + c[..., r:r + 1].to(Ms[r].dtype) * Ms[r]
    return x

def _upd(Ms, out, coef):
    """M_r <- M_r + phi[r, j+1] * out (coef is a [R] tensor slice)."""
    new = [Ms[0] + coef[0].to(Ms[0].dtype) * out]
    ob = out.to(torch.bfloat16)
    for r in range(1, len(Ms)):
        new.append(Ms[r] + coef[r].to(torch.bfloat16) * ob)
    return tuple(new)

class ACC(ResidualTopology):
    """R depth-moment accumulators with learnable kernels + per-token gates."""

    R = 5
    SUPPORT = "all"          # "all" | "attn" (aux integrate attention outputs only)
    U_MODE = "mass"          # "mass" | "flat"
    W0 = (0.50, 0.10, 0.10, 0.15, 0.15, 0.10, 0.10, 0.10)
    ALPHA_INIT = 0.01
    EPS = 1e-5

    def __init__(self, cfg):
        super().__init__(cfg)
        C, J = cfg.d_model, cfg.n_sublayer
        NJ = J + 1                       # value slots 0..J (v_0 = emb)
        self.C, self.NJ = C, NJ
        R = self.R
        phi = self._kernels(R, NJ)                        # [R, NJ]
        sup = self._support(R, NJ)                        # [R, NJ] 0/1, fixed
        self.register_buffer("sup", sup, persistent=False)
        self.phi = nn.Parameter(phi)
        self.u = nn.Parameter(self._read_init(phi * sup, NJ, R))
        self.Wg = nn.Parameter(torch.zeros(NJ, C, R))     # gate proj (0 -> gate 1)
        self.alpha = nn.Parameter(torch.full((NJ, 1), float(self.ALPHA_INIT)))
        self.bg = nn.Parameter(torch.zeros(NJ, R))
        self._mix = _mix
        self._upd = _upd

    # -- construction ------------------------------------------------------
    @staticmethod
    def _kernels(R, NJ):
        i = torch.arange(NJ, dtype=torch.float32)
        t = i / (NJ - 1)
        k = [torch.ones(NJ),                       # the plain residual stream
             (i == 0).float(),                     # the embedding
             (i % 2 == 1).float(),                 # ATTENTION outputs (v_i = sublayer i-1)
             t.clone(),                            # late-weighted ramp
             1.0 - t]                              # early-weighted ramp
        if R >= 6:
            k.append(t ** 2)
        if R >= 7:
            k.append((i % 2 == 1).float() * t)
        if R >= 8:
            k.append(((i % 2 == 0) & (i >= 2)).float() * t)
        if R > 8:                       # extension: higher moments, parity x ramp,
            odd = (i % 2 == 1).float()  # then quarter-window indicators
            evn = ((i % 2 == 0) & (i >= 2)).float()
            k += [t ** 3, (1.0 - t) ** 2, odd * (1.0 - t), evn * (1.0 - t)]
            q = NJ / 4.0
            for b in range(4):
                k.append(((i > b * q) & (i <= (b + 1) * q)).float())
            for b in range(4):
                k.append(odd * ((i > b * q) & (i <= (b + 1) * q)).float())
        assert len(k) >= R, f"only {len(k)} kernels defined for R={R}"
        return torch.stack(k[:R])

    def _support(self, R, NJ):
        s = torch.ones(R, NJ)
        if self.SUPPORT == "attn":
            i = torch.arange(NJ)
            s[1:] = ((i % 2 == 1) | (i == 0)).float()
        return s

    def _read_init(self, phi, NJ, R):
        w = torch.tensor([self.W0[r] if r < len(self.W0) else 0.05 for r in range(R)])
        w = w / w.sum()
        u = torch.zeros(NJ, R)
        mass = phi.cumsum(dim=1)                            # [R, NJ]
        for j in range(NJ):
            if self.U_MODE == "mass":
                u[j] = w / mass[:, j].clamp_min(1.0)
            else:
                u[j] = w
        return u

    # -- interface ---------------------------------------------------------
    def init_state(self, emb):
        c = (self.phi * self.sup)[:, 0]
        Ms = [emb * c[0].to(emb.dtype)]
        eb = emb.to(torch.bfloat16)
        for r in range(1, self.R):
            Ms.append(eb * c[r].to(torch.bfloat16))
        return tuple(Ms)

    def _coeff(self, Ms, j):
        m0 = Ms[0]
        v = F.rms_norm(m0.to(torch.bfloat16), (self.C,), eps=self.EPS)
        z = (v @ self.Wg[j].to(v.dtype)).float()
        return self.u[j] * 2.0 * torch.sigmoid(self.alpha[j] * z + self.bg[j])

    def read(self, state, j):
        return self._mix(self._coeff(state, j), state)

    def write(self, state, j, out):
        return self._upd(state, out, (self.phi * self.sup)[:, j + 1])

    def readout(self, state):
        return self._mix(self._coeff(state, self.NJ - 1), state).to(state[0].dtype)

    def compile_hot_paths(self):
        self._mix = torch.compile(_mix)
        self._upd = torch.compile(_upd)
        return self

class ACC5FL(ACC):
    """Control on the init: read weights NOT mass-normalised (u constant in j),
    i.e. deep junctions start dominated by the raw accumulated sums."""
    U_MODE = "flat"

BUILTIN = {"baseline": BaselineTopology}

def build_topology(spec: str, cfg: ModelConfig) -> ResidualTopology:
    """spec: builtin name, or "some.module:ClassName" importable from PYTHONPATH."""
    if spec in BUILTIN:
        return BUILTIN[spec](cfg)
    mod_name, _, cls_name = spec.partition(":")
    import importlib
    mod = importlib.import_module(mod_name)
    return getattr(mod, cls_name)(cfg)

"""Full Attention Residuals (Kimi Team, arXiv:2603.15031).

Eq. (1)-(4) at sublayer granularity (the paper's pseudocode applies the
aggregation before the attention sublayer and before the MLP sublayer, with
separate pseudo-queries and RMSNorms):

    values   v_0 = token embedding, v_i = output of sublayer i  (raw, unscaled)
    input to sublayer j:  h_j = sum_i softmax_i( w_j . RMSNorm_j(v_i) ) * v_i

w_j is a per-junction learnable pseudo-query, initialized to ZERO (paper §5:
"crucially, all pseudo-query vectors must be initialized to zero", giving a
uniform average at the start and preventing training volatility). RMSNorm on
the keys prevents large-magnitude layers from dominating the weights. The
residual stream is *replaced* by this convex combination — that is the
anti-dilution mechanism.

Exactness-preserving implementation notes:
- RMSNorm_j(v) * gain_j dotted with w_j == RMSNorm(v) dotted with (w_j*gain_j):
  the per-junction gain commutes into the effective query, so each value is
  normalized ONCE at write time.
- Two-phase computation (the paper's §4 strategy, exact via online softmax):
  junctions are processed in groups of GROUP_S. At group start, ONE batched
  pass computes every group-member query's attention statistics (running max,
  exp-sum, exp-weighted value sum) over the frozen prefix of values. Inside
  the group, each junction merges the ≤GROUP_S fresh values into its own
  statistics. This replaces O(K) per-junction stacks (which are launch- and
  autograd-overhead-bound) with O(1) batched einsums per group.
- Softmax statistics are fp32. Naive-equivalence is unit-tested.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from climb.topology import ResidualTopology


class AttnResTopology(ResidualTopology):
    GROUP_S = 8

    def __init__(self, cfg):
        super().__init__(cfg)
        nj = cfg.n_sublayer + 1                    # +1 readout junction
        self.n_junction = nj
        self.w = nn.Parameter(torch.zeros(nj, cfg.d_model))
        self.key_gain = nn.Parameter(torch.ones(nj, cfg.d_model))

    def _norm(self, x):
        return F.rms_norm(x, (x.shape[-1],), eps=1e-5)

    # -- state ----------------------------------------------------------------
    # state = dict:
    #   values:  list of raw value tensors [B, T, D] (v_0 = embedding)
    #   normed:  list of RMSNorm'd values
    #   stats:   per remaining group-member: (m, s, wsum) over the prefix at
    #            group start — m [B,T] fp32, s [B,T] fp32, wsum [B,T,D] fp32
    #   g0:      index of the first junction of the current group

    def init_state(self, emb):
        return {"values": [emb], "normed": [self._norm(emb)], "stats": None, "g0": 0}

    def _group_prefix_stats(self, state, g0: int):
        """Batched Phase-1: stats over the frozen prefix for junctions
        [g0, min(g0+S, n_junction))."""
        qs = min(self.GROUP_S, self.n_junction - g0)
        q_eff = (self.w[g0:g0 + qs] * self.key_gain[g0:g0 + qs])          # [Q, D]
        kn = torch.stack(state["normed"])                                  # [K, B, T, D]
        v = torch.stack(state["values"])                                   # [K, B, T, D]
        logits = torch.einsum("qd,kbtd->qkbt", q_eff.to(kn.dtype), kn).float()
        m = logits.amax(dim=1)                                             # [Q, B, T]
        e = torch.exp(logits - m.unsqueeze(1))
        s = e.sum(dim=1)                                                   # [Q, B, T]
        wsum = torch.einsum("qkbt,kbtd->qbtd", e.to(v.dtype), v).float()   # [Q, B, T, D]
        return {"m": m, "s": s, "wsum": wsum, "n_prefix": len(state["values"])}

    def read(self, state, j):
        if state["stats"] is None or j >= state["g0"] + self.GROUP_S:
            state["g0"] = j
            state["stats"] = self._group_prefix_stats(state, j)
        st = state["stats"]
        qi = j - state["g0"]
        m, s, wsum = st["m"][qi], st["s"][qi], st["wsum"][qi]
        fresh = state["values"][st["n_prefix"]:]
        if fresh:
            q_eff = self.w[j] * self.key_gain[j]
            fv = torch.stack(fresh)                                        # [F, B, T, D]
            fn = torch.stack(state["normed"][st["n_prefix"]:])
            fl = torch.einsum("fbtd,d->fbt", fn, q_eff.to(fn.dtype)).float()
            m2 = torch.maximum(m, fl.amax(dim=0))
            scale = torch.exp(m - m2)
            fe = torch.exp(fl - m2.unsqueeze(0))
            s = s * scale + fe.sum(dim=0)
            wsum = wsum * scale.unsqueeze(-1) + torch.einsum(
                "fbt,fbtd->btd", fe.to(fv.dtype), fv).float()
        else:
            pass
        out = wsum / s.unsqueeze(-1).clamp_min(1e-30)
        return out.to(state["values"][0].dtype)

    def write(self, state, j, out):
        state["values"].append(out)
        state["normed"].append(self._norm(out))
        return state

    def readout(self, state):
        return self.read(state, self.n_junction - 1)

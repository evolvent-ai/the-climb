"""Reference mixer: KDA (K3 form, tuned geometry) + cross-layer value
residual — drop-in climb/mixer.py replacement.

Two published components, composed:
  * Kimi Delta Attention, K3 parameterization ("Kimi Linear",
    arXiv:2510.26692; K3 technical report §2.1.1): delta rule with
    channel-wise decay (DPLR special case), bounded log-decay
    -5*sigmoid(e^A z) (A zero-init, safe_gate), full-rank sigmoid output
    gate, ShortConv(4)+Swish, in-kernel L2 norm; fla v0.5.2 submodules and
    the chunk_kda kernel. Head geometry is harness-tuned: 3 SQUARE heads x
    (160 x 160) = 76.8K state entries/layer (300 KiB fp32, inside the
    512 KiB contract cap) — see kda_tuned.py for the tuning provenance.
  * Value residual ("Value Residual Learning", arXiv:2410.17897; the form
    RWKV-7 uses componentwise): layer 0 publishes its post-conv value
    tensor through the backbone's cross-layer slot `xl`; every deeper
    layer blends v <- lerp(v, v_first, sigmoid(LoRA_576->32->480(x))),
    LoRA A zero / B orthogonal*0.1, gate bias 0.73.

Why the reference rungs carry value residual: it is a published, generic
lever that jointly improves every delta-rule mixer on this harness
(DeltaNet -0.015, KDA -0.009 on the maintainer pilot), so by the ladder's
rule it belongs in the references, not in the agent tier. N_LAYER=25 lands
total params at 134,505,931 (-0.01%). FLA_TILELANG=0.

Training path = trimmed forward around the fla chunk_kda kernel (identical
math to the reference layer); stateful path carries the three ShortConv
caches + the recurrent matrix state.

Measured on this task's H200 environment: see instruction.md's reference
table (signed at rung signing).
"""
import torch
import torch.nn as nn

from climb.config import ModelConfig
from climb.contract import UNSET

N_LAYER = 25
_HEADS = 3
_HEAD_DIM = 160
_V_LORA_RANK = 32


class KDAVRMixer(nn.Module):
    """KDA (K3 form, 3x160 square heads) + cross-layer value residual.

    Training path = trimmed forward around the fla chunk_kda kernel (the
    same submodules as fla KimiDeltaAttention, with the value lerped toward
    the layer-0 anchor before the delta rule). Stateful path carries the
    three ShortConv caches + the recurrent matrix state explicitly."""

    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        from fla.layers.kda import KimiDeltaAttention
        self.layer_idx = layer_idx
        inner = KimiDeltaAttention(
            hidden_size=cfg.d_model, expand_v=1,
            head_dim=_HEAD_DIM, num_heads=_HEADS,
            mode="chunk", use_short_conv=True, conv_size=4,
            safe_gate=True, lower_bound=-5.0,
            norm_eps=cfg.norm_eps, layer_idx=0,
        )
        # K3 full-rank output gate (replaces Kimi-Linear low-rank g_proj)
        inner.g_proj = nn.Linear(cfg.d_model, inner.value_dim, bias=False)
        self.inner = inner
        if layer_idx != 0:
            self.v_lora = nn.Sequential(
                nn.Linear(cfg.d_model, _V_LORA_RANK, bias=False),
                nn.Linear(_V_LORA_RANK, inner.value_dim, bias=True),
            )
            with torch.no_grad():
                # RWKV-7 LoRA semantics: A zero, B orthogonal*0.1 (a doubly-
                # zero init would freeze both matrices' gradients forever)
                nn.init.zeros_(self.v_lora[0].weight)
                nn.init.orthogonal_(self.v_lora[1].weight, gain=0.1)
                self.v_lora[1].bias.fill_(0.73)
            # zero/constant gate init is part of the design: skip backbone re-init
            self.v_lora[0]._keep_init = True
            self.v_lora[1]._keep_init = True

    def _kernel(self, q, k, vh, g, beta, initial_state, output_final_state):
        from fla.ops.kda import chunk_kda
        m = self.inner
        return chunk_kda(
            q=q, k=k, v=vh, g=g, beta=beta,
            A_log=m.A_log, dt_bias=m.dt_bias,
            initial_state=initial_state, output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True, allow_neg_eigval=False,
            safe_gate=True, lower_bound=-5.0, state_v_first=True,
            cu_seqlens=None,
        )

    def forward(self, x, xl=None, state=UNSET):
        from einops import rearrange
        m = self.inner
        stateful = state is not UNSET
        st = state if (stateful and state is not None) else {}
        q, cq = m.q_conv1d(x=m.q_proj(x), cache=st.get("conv_q"),
                           output_final_state=stateful)
        k, ck = m.k_conv1d(x=m.k_proj(x), cache=st.get("conv_k"),
                           output_final_state=stateful)
        v, cv = m.v_conv1d(x=m.v_proj(x), cache=st.get("conv_v"),
                           output_final_state=stateful)
        if self.layer_idx == 0:
            xl = v
        else:
            v = torch.lerp(v, xl, self.v_lora(x).sigmoid())
        g = m.f_proj(x)
        beta = m.b_proj(x)
        q, k = (rearrange(t, "... (h d) -> ... h d", d=m.head_k_dim) for t in (q, k))
        g = rearrange(g, "... (h d) -> ... h d", d=m.head_k_dim)
        vh = rearrange(v, "... (h d) -> ... h d", d=m.head_v_dim)
        o, rec = self._kernel(q, k, vh, g, beta,
                              initial_state=st.get("recurrent"),
                              output_final_state=stateful)
        o = m.o_norm(o, rearrange(m.g_proj(x), "... (h d) -> ... h d", d=m.head_v_dim))
        o = rearrange(o, "b t h d -> b t (h d)")
        o = m.o_proj(o)
        if not stateful:
            return o, xl
        return o, xl, {"conv_q": cq, "conv_k": ck, "conv_v": cv, "recurrent": rec}


def build_mixer(cfg: ModelConfig, layer_idx: int) -> nn.Module:
    return KDAVRMixer(cfg, layer_idx)

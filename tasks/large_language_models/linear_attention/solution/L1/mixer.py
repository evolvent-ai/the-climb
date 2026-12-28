"""Reference mixer: DeltaNet + cross-layer value residual — drop-in
climb/mixer.py replacement.

Two published components, composed:
  * DeltaNet (ungated delta rule), "Parallelizing Linear Transformers with
    the Delta Rule over Sequence Length", Yang, Wang, Zhang, Shen, Kim —
    arXiv:2406.06484 (NeurIPS 2024):
        S_t = (I - beta_t k_t k_t^T) S_{t-1} + beta_t v_t k_t^T
    fla reference submodules, paper form (expand_k = expand_v = 1, SiLU +
    in-kernel L2 norm on q/k, ShortConv(4), no output gate), 9 heads x 64
    at d576; state per layer 9 x (64 x 64) fp32 = 144 KiB.
  * Value residual ("Value Residual Learning", arXiv:2410.17897; the form
    RWKV-7 uses componentwise): layer 0 publishes its post-conv value
    tensor through the backbone's cross-layer slot `xl`; every deeper
    layer blends v <- lerp(v, v_first, sigmoid(LoRA_576->8->576(x))),
    LoRA A zero / B orthogonal*0.1, gate bias 0.73.

Why the reference rungs carry value residual: it is a published, generic
lever that jointly improves every delta-rule mixer on this harness
(DeltaNet -0.015, KDA -0.009 on the maintainer pilot), so by the ladder's
rule it belongs in the references, not in the agent tier. Rank 8 (not the
32 used on KDA) keeps DeltaNet inside the +1.5% budget at N_LAYER=27:
136,421,568 params (+1.42%). Plain triton kernels (FLA_TILELANG=0).

Measured on this task's H200 environment: see instruction.md's reference
table (signed at rung signing).
"""
import torch
import torch.nn as nn

from climb.config import ModelConfig
from climb.contract import UNSET

N_LAYER = 27
_HEADS = 9
_V_LORA_RANK = 8


class DeltaNetVRMixer(nn.Module):
    """DeltaNet + value residual. Training path = trimmed forward around the
    fla chunk_delta_rule kernel (identical math to the reference layer);
    stateful path carries the three ShortConv caches + the recurrent state."""

    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        from fla.layers.delta_net import DeltaNet
        self.layer_idx = layer_idx
        self.inner = DeltaNet(
            hidden_size=cfg.d_model,
            expand_k=1.0, expand_v=1.0,
            num_heads=_HEADS,
            mode="chunk",
            use_beta=True, use_gate=False,
            use_short_conv=True, conv_size=4,
            qk_activation="silu", qk_norm="l2",
            norm_eps=cfg.norm_eps,
            layer_idx=0,
        )
        if layer_idx != 0:
            self.v_lora = nn.Sequential(
                nn.Linear(cfg.d_model, _V_LORA_RANK, bias=False),
                nn.Linear(_V_LORA_RANK, self.inner.value_dim, bias=True),
            )
            with torch.no_grad():
                # RWKV-7 LoRA semantics: A zero, B orthogonal*0.1 (a doubly-
                # zero init would freeze both matrices' gradients forever)
                nn.init.zeros_(self.v_lora[0].weight)
                nn.init.orthogonal_(self.v_lora[1].weight, gain=0.1)
                self.v_lora[1].bias.fill_(0.73)
            self.v_lora[0]._keep_init = True
            self.v_lora[1]._keep_init = True

    def forward(self, x, xl=None, state=UNSET):
        from einops import rearrange
        from fla.ops.delta_rule import chunk_delta_rule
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
        beta = m.b_proj(x).sigmoid()
        q, k = (rearrange(t, "... (h d) -> ... h d", d=m.head_k_dim) for t in (q, k))
        vh = rearrange(v, "... (h d) -> ... h d", d=m.head_v_dim)
        o, rec = chunk_delta_rule(
            q=q, k=k, v=vh, beta=beta,
            initial_state=st.get("recurrent"), output_final_state=stateful,
            cu_seqlens=None,
            use_qk_l2norm_in_kernel=True,
        )
        o = m.o_norm(o)
        o = rearrange(o, "b t h d -> b t (h d)")
        o = m.o_proj(o)
        if not stateful:
            return o, xl
        return o, xl, {"conv_q": cq, "conv_k": ck, "conv_v": cv, "recurrent": rec}


def build_mixer(cfg: ModelConfig, layer_idx: int) -> nn.Module:
    return DeltaNetVRMixer(cfg, layer_idx)

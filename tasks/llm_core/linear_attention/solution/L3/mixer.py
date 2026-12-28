"""L3 incumbent: kdaar+kdacmhg with the shared HGRN synchronization repair.

KDA 3x160 + value residual, pair-shared ReLU^2 branch (width 600),
ShortConvolution(4) input, per-channel value write gate, HGRN EMA input,
and lexical q/k/decay residuals. N_LAYER=23; 136,423,781 parameters.
The public-module sources and historical lever table are in meta.yaml.

The private MIT FLA 0.5.2 HGRN copy below adds two inter-chunk barriers.
It fixes forward/backward synchronization without changing the recurrence,
optimizer, LR or frozen recipe. This repair is not a method-gain lever.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from climb.config import ModelConfig
from climb.contract import UNSET

N_LAYER = 23
_HEADS = 3
_HEAD_DIM = 160
_V_LORA_RANK = 32
_CM_WIDTH = 600
_FIR_TAPS = 4
_IVG_RANK = 20
_HG_RANK = 16
_LEX_RANK = 16
_LEX_BIAS = 0.0               # residual gates start at sigmoid(0) = 0.5
_HG_HORIZON = (0.70, 0.99)   # EMA forget-rate init span (sigmoid space), per channel

# branch modules are shared across layer pairs; build_mixer is called once
# per layer in order, so a fresh cache is started whenever layer 0 builds
_share_cache = {}


class KDAARHGMixer(nn.Module):
    """KDA (K3 form, 3x160) + value residual + pair-shared token-FIR ReLU^2
    channel branch with a data-dependent EMA input + per-channel value write
    gate. Training path = trimmed forward around the fla chunk_kda kernel
    (+ the fla chunk_hgrn kernel for the EMA); stateful path carries the
    three ShortConv caches, the recurrent matrix state, the branch's last
    three input tokens (the FIR history) and the EMA state."""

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
            self.v_lora[0]._keep_init = True
            self.v_lora[1]._keep_init = True
        # lexical-address residuals (layers >= 1): the query, the key and the
        # decay input are lerped toward layer 0's with low-rank sigmoid gates
        # (A zero, B orthogonal*0.1, bias 0 => exactly 0.5 at step 0)
        if layer_idx != 0:
            self.q_lora = self._lex_gate(cfg, inner.key_dim)
            self.k_lora = self._lex_gate(cfg, inner.key_dim)
            self.g_lora = self._lex_gate(cfg, inner.key_dim)
        # per-channel value write gate: A backbone-init, B zero + zero bias
        # => gate == 1 exactly at step 0 (function-preserving)
        self.ivg = nn.Sequential(
            nn.Linear(cfg.d_model, _IVG_RANK, bias=False),
            nn.Linear(_IVG_RANK, inner.value_dim, bias=True),
        )
        with torch.no_grad():
            nn.init.zeros_(self.ivg[1].weight)
            nn.init.zeros_(self.ivg[1].bias)
        self.ivg[1]._keep_init = True
        # token-FIR ReLU^2 channel branch, shared across layer pairs;
        # W2 zero-init = staged wake (the branch is exactly OFF at step 0)
        if layer_idx == 0:
            _share_cache.clear()
        if layer_idx % 2 == 1 and (layer_idx - 1) in _share_cache:
            self.cm_taps, self.cm_w1, self.cm_w2 = _share_cache[layer_idx - 1]
        else:
            s = torch.sigmoid(torch.tensor(0.5)).item()
            taps = torch.zeros(cfg.d_model, _FIR_TAPS)
            taps[:, 0] = 1.0 - s
            taps[:, 1] = s
            self.cm_taps = nn.Parameter(taps)
            self.cm_taps._no_weight_decay = True   # bias-like (2-D by layout only)
            self.cm_w1 = nn.Linear(cfg.d_model, _CM_WIDTH, bias=False)
            self.cm_w2 = nn.Linear(_CM_WIDTH, cfg.d_model, bias=False)
            with torch.no_grad():
                nn.init.zeros_(self.cm_w2.weight)
            self.cm_w2._keep_init = True
        _share_cache[layer_idx] = (self.cm_taps, self.cm_w1, self.cm_w2)
        # data-dependent per-channel EMA feeding the branch: rate gate A zero /
        # B orthogonal*0.1 / bias spanning ~3..100-token horizons; rho zero
        # => exact identity at step 0 (the EMA is computed but not consumed)
        lo, hi = _HG_HORIZON
        self.hg = nn.Sequential(
            nn.Linear(cfg.d_model, _HG_RANK, bias=False),
            nn.Linear(_HG_RANK, cfg.d_model, bias=True),
        )
        with torch.no_grad():
            nn.init.zeros_(self.hg[0].weight)
            nn.init.orthogonal_(self.hg[1].weight, gain=0.1)
            self.hg[1].bias.copy_(torch.linspace(math.log(lo / (1 - lo)), math.log(hi / (1 - hi)), cfg.d_model))
        self.hg[0]._keep_init = True
        self.hg[1]._keep_init = True
        self.hg_rho = nn.Parameter(torch.zeros(cfg.d_model))

    @staticmethod
    def _lex_gate(cfg, d_out):
        gate = nn.Sequential(nn.Linear(cfg.d_model, _LEX_RANK, bias=False),
                             nn.Linear(_LEX_RANK, d_out, bias=True))
        with torch.no_grad():
            nn.init.zeros_(gate[0].weight)
            nn.init.orthogonal_(gate[1].weight, gain=0.1)
            gate[1].bias.fill_(_LEX_BIAS)
        gate[0]._keep_init = True
        gate[1]._keep_init = True
        return gate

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

    def _fir(self, x, prev):
        # 4-tap causal FIR over [prev tokens | x]; prev is zeros at sequence
        # start, the previous segment's last 3 tokens when running segmented
        B, T, D = x.shape
        J = _FIR_TAPS
        xpad = torch.cat([prev, x], dim=1)
        xs = xpad[:, J - 1:J - 1 + T] * self.cm_taps[:, 0]
        for j in range(1, J):
            xs = xs + xpad[:, J - 1 - j:J - 1 - j + T] * self.cm_taps[:, j]
        return xs

    def _ema(self, x, h0, stateful):
        # h_t = gam_t h_{t-1} + (1 - gam_t) x_t, gam_t = sigmoid(hg(x_t)); the
        # fla HGRN kernel takes (input, log-forget) and carries h across
        # segments through initial_state / output_final_state
        logg = F.logsigmoid(self.hg(x))
        xin = x * (-torch.expm1(logg))
        h, hT = chunk_hgrn(xin.to(x.dtype), logg.to(x.dtype), initial_state=h0,
                           output_final_state=stateful)
        return h, hT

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
        g = m.f_proj(x)
        if self.layer_idx == 0:
            xl = {"v0": v, "q0": q, "k0": k, "g0": g}
        else:
            v = torch.lerp(v, xl["v0"], self.v_lora(x).sigmoid())
            q = torch.lerp(q, xl["q0"], self.q_lora(x).sigmoid())
            k = torch.lerp(k, xl["k0"], self.k_lora(x).sigmoid())
            g = torch.lerp(g, xl["g0"], self.g_lora(x).sigmoid())
        v = v * (2.0 * torch.sigmoid(self.ivg(x)))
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
        prev = st.get("cm_prev")
        if prev is None:
            prev = x.new_zeros(x.shape[0], _FIR_TAPS - 1, x.shape[2])
        h, hT = self._ema(x, st.get("hg"), stateful)
        u = self._fir(x, prev) + self.hg_rho.to(x.dtype) * h
        o = o + self.cm_w2(torch.relu(self.cm_w1(u)).square())
        if not stateful:
            return o, xl
        tail = torch.cat([prev, x], dim=1)[:, -(_FIR_TAPS - 1):].detach()
        return o, xl, {"conv_q": cq, "conv_k": ck, "conv_v": cv,
                       "recurrent": rec, "cm_prev": tail, "hg": hT.detach()}


def build_mixer(cfg: ModelConfig, layer_idx: int) -> nn.Module:
    return KDAARHGMixer(cfg, layer_idx)


# Private FLA 0.5.2 HGRN copy: synchronize inter-chunk global-memory dependencies.
# Synchronization barriers for inter-chunk shared-memory race safety.
# MIT License
#
# Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# this function implements the chunkwise form of HGRN, inspired by
# [Volodymyr Kyrylov in his blog post](https://proger.github.io/posts/scan/chunk.html)
# also refer to the `accelerated-scan` lib: https://github.com/proger/accelerated-scan

# from tests on H800, with B, D = 16, 128, we see that the chunk can be greatly faster than the recurrent:
#
# Performance:
#    seq_len     chunk  recurrent  chunk_bwd  recurrent_bwd
# 0    128.0  0.039360   0.061056   0.312160       0.205008
# 1    256.0  0.045824   0.123712   0.308784       0.297696
# 2    512.0  0.058688   0.241952   0.310720       0.626528
# 3   1024.0  0.088288   0.476992   0.313184       1.333152
# 4   2048.0  0.169472   0.943264   0.452464       2.724864
# 5   4096.0  0.329920   1.886144   0.881600       5.551520
# 6   8192.0  0.647872   3.755040   1.740496      11.117184
# 7  16384.0  1.272064   7.520576   3.446608      22.362528


import torch
import triton
import triton.language as tl

from fla.ops.utils.op import exp
from fla.utils import autotune_cache_kwargs, input_guard


@triton.autotune(
    configs=[
        triton.Config({'BD': 32}, num_warps=1),
        triton.Config({'BD': 32}, num_warps=2),
        triton.Config({'BD': 32}, num_warps=4),
        triton.Config({'BD': 32}, num_warps=8),
        triton.Config({'BD': 64}, num_warps=1),
        triton.Config({'BD': 64}, num_warps=2),
        triton.Config({'BD': 64}, num_warps=4),
        triton.Config({'BD': 64}, num_warps=8),
        triton.Config({'BD': 128}, num_warps=1),
        triton.Config({'BD': 128}, num_warps=2),
        triton.Config({'BD': 128}, num_warps=4),
        triton.Config({'BD': 128}, num_warps=8),
    ],
    key=['D'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_hgrn_fwd_kernel_h(
    x,
    g,
    gc,
    o,
    h0,
    T,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
):
    i_d, i_t, i_b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    o_d = i_d * BD + tl.arange(0, BD)
    mask = o_d < D

    p_x = x + i_b * T * D + i_t * BT * D + o_d
    p_g = g + i_b * T * D + i_t * BT * D + o_d
    p_gc = gc + i_b * T * D + i_t * BT * D + o_d
    p_o = o + i_b * T * D + i_t * BT * D + o_d

    b_h = tl.zeros([BD], dtype=tl.float32)
    b_gc = tl.zeros([BD], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if i_t == 0:
            b_h += tl.load(h0 + i_b * D + o_d, mask=mask, other=0).to(tl.float32)
    for i in range(0, BT):
        mask_t = mask & ((i_t * BT + i) < T)
        b_x = tl.load(p_x, mask=mask_t, other=0).to(tl.float32)
        b_g = tl.load(p_g, mask=mask_t, other=0).to(tl.float32)
        b_h = exp(b_g) * b_h + b_x
        b_gc = b_gc + b_g
        tl.store(p_gc, b_gc.to(p_o.dtype.element_ty), mask=mask_t)
        tl.store(p_o, b_h.to(p_o.dtype.element_ty), mask=mask_t)

        p_x += D
        p_g += D
        p_gc += D
        p_o += D


@triton.jit(do_not_specialize=['T'])
def chunk_hgrn_fwd_kernel_o(
    gc,
    o,
    s_b,
    s_t,
    s_d,
    T,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    i_d, i_b = tl.program_id(0), tl.program_id(1)
    o_d = i_d * BD + tl.arange(0, BD)
    mask = o_d < D

    for i_t in range(1, tl.cdiv(T, BT)):
        o_t = (i_t * BT).to(tl.int64) + tl.arange(0, BT)
        m_g = (o_t[:, None] < T) & mask[None, :]
        p_gc = gc + i_b * s_b + o_t[:, None] * s_t + o_d[None, :] * s_d
        p_o = o + i_b * s_b + o_t[:, None] * s_t + o_d[None, :] * s_d

        # [BD,]
        b_h0 = tl.load(o + i_b * T * D + i_t * BT * D - D + o_d, mask=mask, other=0).to(tl.float32)
        # [BT, BD]
        b_gc = tl.load(p_gc, mask=m_g, other=0.0).to(tl.float32)
        b_o = tl.load(p_o, mask=m_g, other=0.0).to(tl.float32)
        b_o = b_o + exp(b_gc) * b_h0[None, :]
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_g)
        tl.debug_barrier()


@triton.autotune(
    configs=[
        triton.Config({'BD': BD}, num_warps=num_warps)
        for BD in [32, 64, 128]
        for num_warps in [1, 2, 4, 8]
    ],
    key=['D'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_hgrn_bwd_kernel_h(
    g,
    gc,
    dx,
    do,
    T,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    i_d, i_t, i_b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    o_d = i_d * BD + tl.arange(0, BD)
    mask = o_d < D
    BC = min(BT, T - i_t * BT)
    NT = tl.num_programs(1)

    p_g = g + (i_b * T + i_t * BT + BC - 1) * D + o_d
    p_gc = gc + (i_b * T + i_t * BT + BC - 1) * D + o_d
    p_dx = dx + (i_b * T + i_t * BT + BC - 1) * D + o_d
    p_do = do + (i_b * T + i_t * BT + BC - 1) * D + o_d

    if i_t == NT - 1:
        b_gc = tl.zeros([BD], dtype=tl.float32)
    else:
        b_gc = tl.load(g + (i_b * T + i_t * BT + BT) * D + o_d, mask=mask, other=0).to(tl.float32)
    b_dh = tl.zeros([BD], dtype=tl.float32)
    for _ in range(BC - 1, -1, -1):
        tl.store(p_gc, b_gc.to(p_gc.dtype.element_ty), mask=mask)

        b_g = tl.load(p_g, mask=mask, other=0).to(tl.float32)
        b_do = tl.load(p_do, mask=mask, other=0).to(tl.float32)

        b_gc = b_gc + b_g
        b_dh = b_dh + b_do
        b_dx = b_dh
        b_dh = b_dh * exp(b_g)

        tl.store(p_dx, b_dx.to(p_dx.dtype.element_ty), mask=mask)

        p_g -= D
        p_gc -= D
        p_dx -= D
        p_do -= D


@triton.jit(do_not_specialize=['T'])
def chunk_hgrn_bwd_kernel_o(
    g,
    gc,
    o,
    dx,
    dg,
    s_b,
    s_t,
    s_d,
    T,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    i_d, i_b = tl.program_id(0), tl.program_id(1)
    o_d = i_d * BD + tl.arange(0, BD)
    mask = o_d < D

    for i_t in range(tl.cdiv(T, BT) - 1, -1, -1):
        o_t = (i_t * BT).to(tl.int64) + tl.arange(0, BT)
        o_to = (i_t * BT - 1).to(tl.int64) + tl.arange(0, BT)
        m_g = (o_t[:, None] < T) & mask[None, :]
        m_go = ((o_to >= 0) & (o_to < T))[:, None] & mask[None, :]
        p_g = g + i_b * s_b + o_t[:, None] * s_t + o_d[None, :] * s_d
        p_gc = gc + i_b * s_b + o_t[:, None] * s_t + o_d[None, :] * s_d
        p_o = o + i_b * s_b + o_to[:, None] * s_t + o_d[None, :] * s_d
        p_dx = dx + i_b * s_b + o_t[:, None] * s_t + o_d[None, :] * s_d
        p_dg = dg + i_b * s_b + o_t[:, None] * s_t + o_d[None, :] * s_d

        # [BD,]
        mask_t = mask & ((i_t + 1) * BT < T)
        b_ht = tl.load(dx + i_b * T * D + (i_t + 1) * BT * D + o_d, mask=mask_t, other=0).to(tl.float32)
        # [BT, BD]
        b_g = tl.load(p_g, mask=m_g, other=0.0).to(tl.float32)
        b_gc = tl.load(p_gc, mask=m_g, other=0.0).to(tl.float32)
        b_o = tl.load(p_o, mask=m_go, other=0.0).to(tl.float32)
        b_dx = tl.load(p_dx, mask=m_g, other=0.0).to(tl.float32)

        b_dx = b_dx + exp(b_gc) * b_ht[None, :]
        b_dg = b_o * b_dx * exp(b_g)
        tl.store(p_dx, b_dx.to(p_dx.dtype.element_ty), mask=m_g)
        tl.store(p_dg, b_dg.to(p_dg.dtype.element_ty), mask=m_g)
        tl.debug_barrier()


class ChunkHGRNFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(ctx, x, g, initial_state=None, output_final_state=False):
        B, T, D = x.shape
        BT, BD = 128, min(64, triton.next_power_of_2(D))
        num_warps = 8 if BD == 64 else 4

        gc = torch.empty_like(g, dtype=torch.float)
        o = torch.empty_like(x, dtype=torch.float)
        def grid(meta): return (triton.cdiv(D, meta['BD']), triton.cdiv(T, meta['BT']), B)
        chunk_hgrn_fwd_kernel_h[grid](
            x, g, gc, o, initial_state,
            T=T, D=D, BT=BT,
            USE_INITIAL_STATE=initial_state is not None,
        )
        def grid(meta): return (triton.cdiv(D, meta['BD']), B)
        chunk_hgrn_fwd_kernel_o[grid](
            gc, o,
            o.stride(-3), o.stride(-2), o.stride(-1),
            T=T, D=D, BT=BT, BD=BD,
            num_warps=num_warps,
        )
        final_state = None
        if output_final_state:
            final_state = o[:, -1].clone()
        o = o.to(x.dtype)
        ctx.save_for_backward(g, o, initial_state)
        return o, final_state

    @staticmethod
    @input_guard
    def backward(ctx, do, dht=None):
        g, o, initial_state = ctx.saved_tensors
        B, T, D = do.shape
        BT, BD = 128, min(64, triton.next_power_of_2(D))
        num_warps = 8 if BD == 64 else 4

        gc = torch.empty_like(g, dtype=torch.float)
        dx = torch.empty_like(o, dtype=torch.float)
        def grid(meta): return (triton.cdiv(D, meta['BD']), triton.cdiv(T, meta['BT']), B)
        chunk_hgrn_bwd_kernel_h[grid](
            g, gc, dx, do,
            T=T, D=D, BT=BT,
        )

        dg = torch.empty_like(g, dtype=torch.float)
        def grid(meta): return (triton.cdiv(D, meta['BD']), B)
        chunk_hgrn_bwd_kernel_o[grid](
            g, gc, o, dx, dg,
            o.stride(-3), o.stride(-2), o.stride(-1),
            T=T, D=D, BT=BT, BD=BD,
            num_warps=num_warps,
        )
        if initial_state is not None:
            dg[:, 0] = (initial_state * dx[:, 0] * g[:, 0].float().exp()).to(dg.dtype)

        return dx.to(o.dtype), dg, None, None


@torch.compiler.disable
def chunk_hgrn(
    x: torch.Tensor,
    g: torch.Tensor,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    return ChunkHGRNFunction.apply(x, g, initial_state, output_final_state)

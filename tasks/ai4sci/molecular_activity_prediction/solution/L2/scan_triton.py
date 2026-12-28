"""Selective diagonal state scan, with recomputing analytic backward.

The public mathematical reference lives in models.selective_scan_reference.
Only GPU calls import this module. CPU inference requires no Triton dependency.
Each program handles one (sample, inner channel), in fixed 128-token chunks.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _compose(a1, b1, a2, b2):
    return a2 * a1, a2 * b1 + b2


@triton.jit
def _forward(U, DT, A, B, C, D, Y, H0, L: tl.constexpr, DIM: tl.constexpr,
             N: tl.constexpr, CHUNKS: tl.constexpr, BLOCK: tl.constexpr):
    batch, channel = tl.program_id(0), tl.program_id(1)
    t = tl.arange(0, BLOCK)
    n = tl.arange(0, N)
    av = tl.load(A + channel * N + n)
    dv = tl.load(D + channel)
    carry = tl.full((N,), 0, tl.float32)
    for chunk in range(CHUNKS):
        pos = chunk * BLOCK + t
        tl.store(H0 + ((batch * DIM + channel) * CHUNKS + chunk) * N + n, carry)
        u = tl.load(U + (batch * DIM + channel) * L + pos, pos < L, other=0)
        dt = tl.load(DT + (batch * DIM + channel) * L + pos, pos < L, other=0)
        bv = tl.load(B + (batch * L + pos[:, None]) * N + n[None, :], pos[:, None] < L, other=0)
        cv = tl.load(C + (batch * L + pos[:, None]) * N + n[None, :], pos[:, None] < L, other=0)
        aa = tl.exp(dt[:, None] * av[None, :])
        bb = dt[:, None] * bv * u[:, None]
        prefix, state = tl.associative_scan((aa, bb), 0, _compose)
        state = state + prefix * carry[None, :]
        result = tl.sum(state * cv, 1) + dv * u
        tl.store(Y + (batch * DIM + channel) * L + pos, result, pos < L)
        carry = tl.sum(tl.where(t[:, None] == BLOCK - 1, state, 0.), 0)


@triton.jit
def _backward(U, DT, A, B, C, D, DY, H0, DU, DDT, DA, DB, DC, DD,
              L: tl.constexpr, DIM: tl.constexpr, N: tl.constexpr, CHUNKS: tl.constexpr, BLOCK: tl.constexpr):
    batch, channel = tl.program_id(0), tl.program_id(1)
    t = tl.arange(0, BLOCK)
    n = tl.arange(0, N)
    av = tl.load(A + channel * N + n)
    dv = tl.load(D + channel)
    next_gradient = tl.full((N,), 0, tl.float32)
    da = tl.full((N,), 0, tl.float32)
    dd = tl.full((), 0, tl.float32)
    for reverse_chunk in range(CHUNKS):
        chunk = CHUNKS - 1 - reverse_chunk
        pos = chunk * BLOCK + t
        offset = (batch * DIM + channel) * L + pos
        u = tl.load(U + offset, pos < L, other=0)
        dt = tl.load(DT + offset, pos < L, other=0)
        dy = tl.load(DY + offset, pos < L, other=0)
        bv = tl.load(B + (batch * L + pos[:, None]) * N + n[None, :], pos[:, None] < L, other=0)
        cv = tl.load(C + (batch * L + pos[:, None]) * N + n[None, :], pos[:, None] < L, other=0)
        initial = tl.load(H0 + ((batch * DIM + channel) * CHUNKS + chunk) * N + n)
        aa = tl.exp(dt[:, None] * av[None, :])
        bb = dt[:, None] * bv * u[:, None]
        prefix, state = tl.associative_scan((aa, bb), 0, _compose)
        state = state + prefix * initial[None, :]
        previous_index = tl.broadcast_to(tl.maximum(t - 1, 0)[:, None], (BLOCK, N))
        previous = tl.gather(state, previous_index, 0)
        previous = tl.where(t[:, None] == 0, initial[None, :], previous)
        dt_next = tl.load(DT + offset + 1, pos + 1 < L, other=0)
        a_next = tl.where(pos[:, None] + 1 < L, tl.exp(dt_next[:, None] * av[None, :]), 0.)
        suffix, gradient = tl.associative_scan((a_next, cv * dy[:, None]), 0, _compose, reverse=True)
        gradient = gradient + suffix * next_gradient[None, :]
        next_gradient = tl.sum(tl.where(t[:, None] == 0, gradient, 0.), 0)
        du = tl.sum(gradient * dt[:, None] * bv, 1) + dy * dv
        ddt = tl.sum(gradient * (aa * av[None, :] * previous + bv * u[:, None]), 1)
        da += tl.sum(gradient * aa * dt[:, None] * previous, 0)
        dd += tl.sum(dy * u, 0)
        partial_offset = ((batch * DIM + channel) * L + pos[:, None]) * N + n[None, :]
        tl.store(DB + partial_offset, gradient * dt[:, None] * u[:, None], pos[:, None] < L)
        tl.store(DC + partial_offset, state * dy[:, None], pos[:, None] < L)
        tl.store(DU + offset, du, pos < L)
        tl.store(DDT + offset, ddt, pos < L)
    tl.store(DA + (batch * DIM + channel) * N + n, da)
    tl.store(DD + batch * DIM + channel, dd)


class SelectiveScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, dt, a, b, c, d):
        values = [v.float().contiguous() for v in (u, dt, a, b, c, d)]
        u, dt, a, b, c, d = values
        batch, dim, length = u.shape
        states = a.shape[1]
        if states & (states - 1):
            raise ValueError("scan state dimension must be a power of two")
        chunks = triton.cdiv(length, 128)
        result = torch.empty_like(u)
        h0 = torch.empty((batch, dim, chunks, states), device=u.device, dtype=torch.float32)
        _forward[(batch, dim)](u, dt, a, b, c, d, result, h0, length, dim, states, chunks, 128,
                              num_warps=4, enable_fp_fusion=False)
        ctx.save_for_backward(*values, h0)
        return result

    @staticmethod
    def backward(ctx, dy):
        u, dt, a, b, c, d, h0 = ctx.saved_tensors
        batch, dim, length = u.shape
        states, chunks = a.shape[1], h0.shape[2]
        du, ddt = torch.empty_like(u), torch.empty_like(dt)
        da = torch.empty((batch, dim, states), device=u.device)
        dd = torch.empty((batch, dim), device=u.device)
        db = torch.empty((batch, dim, length, states), device=u.device)
        dc = torch.empty_like(db)
        _backward[(batch, dim)](u, dt, a, b, c, d, dy.contiguous(), h0, du, ddt, da, db, dc, dd,
                                length, dim, states, chunks, 128, num_warps=4, enable_fp_fusion=False)
        return du, ddt, da.sum(0), db.sum(1), dc.sum(1), dd.sum(0)


def selective_scan(u, dt, a, b, c, d):
    return SelectiveScan.apply(u, dt, a, b, c, d)

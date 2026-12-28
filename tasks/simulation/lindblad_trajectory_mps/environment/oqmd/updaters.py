"""Coherent updaters: the frozen local-evolution traces the worker may run.

Three updaters are legal (see ``UPDATER_IDS``):

``FIXED_2TDVP``
    A symmetric two-site TDVP sweep with a hard cap: every bond visit performs
    one SVD and keeps at most ``chi_max`` singular values above the relative
    cutoff, recording the squared discarded norm.

``DYNAMIC_TDVP``
    The same sweep schedule, but each prospective two-site visit is preceded by
    an *algebraic* rank gate: the two-site SVD rank is bounded by
    ``min(2*rL, 2*rR)``; when that bound is <= ``chi_max`` the two-site update
    runs and keeps **all** singular values (no truncation is possible), and
    otherwise the two-site tensor is never formed at all and the visit falls
    back to a one-site update plus a zero-site (bond) backstep. It is an
    explicit cap-``chi_max`` adaptation, not a cutoff pretending to be exact.

``FIXED_2TDVP_LMR``
    The ``FIXED_2TDVP`` sweep with a different split rule. Identical to it on any
    bond visit that discards nothing. Bond dimension, sweep schedule, step
    durations, metering and RNG consumption are all unchanged, so the only
    difference is the value of the tensors a truncating split returns. Whether
    that helps, hurts, or does nothing on a given panel is not asserted here;
    read the code and measure it.

Both directions are exact mirrors of each other: ``RL_FIRST`` is
``R^-1 . LR_FIRST(R(state), R(mpo))`` with the task-owned reflection ``R`` that
reverses MPS sites, MPO sites and MPO bonds simultaneously.

Sweep skeleton (a full time step ``dt``), center entering and leaving at site 0:

* forward bonds ``0 .. L-3``: two-site ``+dt/2``, right split, then a one-site
  ``-dt/2`` backstep on the right site (or, in the gated one-site branch, a
  one-site ``+dt/2`` on the left site followed by a zero-site ``-dt/2``);
* turning bond ``L-2``: a single ``+dt`` update and a left split;
* backward bonds ``L-3 .. 0``: the mirror of the forward branch.

Each site therefore advances by exactly ``dt`` and each bond retreats by ``dt``.
"""
from __future__ import annotations

import numpy as np

from .lanczos import expm_krylov
from .mps import _lq_right, _qr_left, split_two_site
from .mpo import (fuse_left, fuse_right, grow_left, grow_right,
                  h_one_site_fused, h_two_site_fused, h_zero_site,
                  reflect_mpo, right_environments, trivial_env)

UPDATER_IDS = ("FIXED_2TDVP", "DYNAMIC_TDVP", "FIXED_2TDVP_LMR")
DIRECTIONS = ("LR_FIRST", "RL_FIRST")

SVD_CUTOFF = 1e-10

# --- alternative split helpers ----------------------------------------------
LMR_ROUNDS = 6
LMR_TOL = 1e-12
LMR_FLOOR = 1e-12
_I2 = np.eye(2, dtype=np.complex128)


def _lmr_sqrt2(h):
    t = float(np.real(h[0, 0] + h[1, 1]))
    d = float(np.real(h[0, 0] * h[1, 1] - h[0, 1] * h[1, 0]))
    d = d if d > 0.0 else 0.0
    s = np.sqrt(d)
    den = t + 2.0 * s
    if den <= 0.0:
        return None
    return (h + s * _I2) / np.sqrt(den)


def _lmr_inv2(m):
    det = m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]
    scale = float(np.max(np.abs(m)))
    if scale <= 0.0 or abs(det) <= LMR_FLOOR * scale * scale:
        return None
    return np.array([[m[1, 1], -m[0, 1]], [-m[1, 0], m[0, 0]]],
                    dtype=np.complex128) / det


def _lmr_transport(r_target, r_current):
    a = _lmr_sqrt2(r_target)
    b = _lmr_sqrt2(r_current)
    if a is None or b is None:
        return None
    bi = _lmr_inv2(b)
    return None if bi is None else a @ bi


def _lmr_marginals(rho):
    n = float(np.real(rho[0, 0, 0, 0] + rho[0, 1, 0, 1]
                      + rho[1, 0, 1, 0] + rho[1, 1, 1, 1]))
    if n <= 0.0 or not np.isfinite(n):
        return None, None
    return (np.trace(rho, axis1=1, axis2=3) / n,
            np.trace(rho, axis1=0, axis2=2) / n)


def _lmr_apply_site(rho, g, site):
    ket, bra = (0, 2) if site == 0 else (1, 3)
    out = np.tensordot(g, rho, axes=([1], [ket]))
    out = np.moveaxis(out, 0, ket)
    out = np.tensordot(out, g.conj(), axes=([bra], [1]))
    return np.moveaxis(out, -1, bra)


def _lmr_rho12(theta):
    dl, d1, d2, dr = theta.shape
    m = theta.reshape(dl, d1 * d2, dr)
    return np.einsum("lar,lbr->ab", m, m.conj()).reshape(2, 2, 2, 2)


def _lmr_maps(rho_target, rho_start):
    r1t, r2t = _lmr_marginals(rho_target)
    if r1t is None:
        return None, None
    g1 = _I2.copy()
    g2 = _I2.copy()
    rho = rho_start
    for _ in range(LMR_ROUNDS):
        r1, r2 = _lmr_marginals(rho)
        if r1 is None:
            return None, None
        if max(np.linalg.norm(r1 - r1t), np.linalg.norm(r2 - r2t)) <= LMR_TOL:
            break
        a = _lmr_transport(r1t, r1)
        if a is None:
            return None, None
        rho = _lmr_apply_site(rho, a, 0)
        g1 = a @ g1
        _, r2 = _lmr_marginals(rho)
        if r2 is None:
            return None, None
        b = _lmr_transport(r2t, r2)
        if b is None:
            return None, None
        rho = _lmr_apply_site(rho, b, 1)
        g2 = b @ g2
    if not (np.all(np.isfinite(g1)) and np.all(np.isfinite(g2))):
        return None, None
    return g1, g2


def lmr_restore(theta_full, left, right, to_right, meter):
    """Post-process a truncating split.

    ``left``/``right`` are the truncated tensors from :func:`split_two_site`;
    ``theta_full`` is the tensor they were truncated from. Returns replacements
    with identical shapes (bond dimension unchanged), or the inputs unchanged
    when the transform is not numerically safe.
    """
    theta_t = np.tensordot(left, right, axes=(2, 0))
    g1, g2 = _lmr_maps(_lmr_rho12(theta_full), _lmr_rho12(theta_t))
    if g1 is None:
        meter["lmr_fallbacks"] = meter.get("lmr_fallbacks", 0) + 1
        return left, right
    new = np.einsum("ab,lbsr->lasr", g1, theta_t)
    new = np.einsum("ab,lsbr->lsar", g2, new)
    nrm = float(np.linalg.norm(new))
    if not np.isfinite(nrm) or nrm <= 0.0:
        meter["lmr_fallbacks"] = meter.get("lmr_fallbacks", 0) + 1
        return left, right
    new = new * (float(np.linalg.norm(theta_t)) / nrm)
    keep = left.shape[2]
    dl, d1, d2, dr = new.shape
    mat = new.reshape(dl * d1, d2 * dr)
    u, s, vh = np.linalg.svd(mat, full_matrices=False)
    u, s, vh = u[:, :keep], s[:keep], vh[:keep, :]
    meter["lmr_restores"] = meter.get("lmr_restores", 0) + 1
    if to_right:
        return u.reshape(dl, d1, keep), (s[:, None] * vh).reshape(keep, d2, dr)
    return (u * s[None, :]).reshape(dl, d1, keep), vh.reshape(keep, d2, dr)


def _reflect_state(state) -> None:
    state.tensors = [t.transpose(2, 1, 0).copy() for t in reversed(state.tensors)]
    state.center = state.L - 1 - state.center


def _evolve(matvec, tensor, tau, meter):
    out, iters = expm_krylov(matvec, tensor, tau)
    if meter is not None:
        meter["lanczos_iters"] += iters
        meter["local_solves"] += 1
    return out


def _sweep_lr(state, mpo, dt, updater, chi_max, meter):
    """One full symmetric sweep, center at site 0 on entry and on exit."""
    a = state.tensors
    n = state.L
    if state.center != 0:
        state.move_center(0)
        a = state.tensors
    renv = right_environments(a, mpo)
    lenv = [None] * n
    lenv[0] = trivial_env()
    dynamic = (updater == "DYNAMIC_TDVP")
    lmr = (updater == "FIXED_2TDVP_LMR")

    def two_site_allowed(b):
        if not dynamic:
            return True
        return min(2 * a[b].shape[0], 2 * a[b + 1].shape[2]) <= chi_max

    def split(theta, to_right):
        if dynamic:
            # rank is algebraically bounded by chi_max here: keep everything.
            return split_two_site(theta, chi_max, 0.0, to_right)
        left, right, disc = split_two_site(theta, chi_max, SVD_CUTOFF, to_right)
        if lmr:
            meter["lmr_visits"] = meter.get("lmr_visits", 0) + 1
            if disc > 0.0:
                # something was discarded: apply the alternative split rule.
                left, right = lmr_restore(theta, left, right, to_right, meter)
        return left, right, disc

    bond_disc = [0.0] * max(1, n - 1)

    def record_split(b, discarded):
        meter["splits"] += 1
        meter["discarded_sq"] += discarded
        meter["max_discarded_sq"] = max(meter["max_discarded_sq"], discarded)
        bond_disc[b] = discarded

    # --- forward: bonds 0 .. L-3 -----------------------------------------
    for b in range(0, n - 2):
        if two_site_allowed(b):
            theta = np.tensordot(a[b], a[b + 1], axes=(2, 0))
            lw = fuse_left(lenv[b], mpo[b])
            rw = fuse_right(renv[b + 1], mpo[b + 1])
            theta = _evolve(lambda x: h_two_site_fused(lw, rw, x),
                            theta, 0.5 * dt, meter)
            a[b], a[b + 1], disc = split(theta, to_right=True)
            record_split(b, disc)
            meter["two_site_visits"] += 1
            lenv[b + 1] = grow_left(lenv[b], a[b], mpo[b])
            lw1 = fuse_left(lenv[b + 1], mpo[b + 1])
            a[b + 1] = _evolve(lambda x: h_one_site_fused(lw1, renv[b + 1], x),
                               a[b + 1], -0.5 * dt, meter)
        else:
            lw0 = fuse_left(lenv[b], mpo[b])
            a[b] = _evolve(lambda x: h_one_site_fused(lw0, renv[b], x),
                           a[b], 0.5 * dt, meter)
            q, r = _qr_left(a[b])
            a[b] = q
            lenv[b + 1] = grow_left(lenv[b], a[b], mpo[b])
            r = _evolve(lambda x, b=b: h_zero_site(lenv[b + 1], renv[b], x),
                        r, -0.5 * dt, meter)
            a[b + 1] = np.tensordot(r, a[b + 1], axes=(1, 0))
            meter["one_site_visits"] += 1
        state.center = b + 1

    # --- turning bond L-2 (full dt) --------------------------------------
    b = n - 2
    theta = np.tensordot(a[b], a[b + 1], axes=(2, 0))
    lw = fuse_left(lenv[b], mpo[b])
    rw = fuse_right(renv[b + 1], mpo[b + 1])
    theta = _evolve(lambda x: h_two_site_fused(lw, rw, x), theta, dt, meter)
    a[b], a[b + 1], disc = split(theta, to_right=False)
    record_split(b, disc)
    meter["two_site_visits"] += 1
    renv[b] = grow_right(renv[b + 1], a[b + 1], mpo[b + 1])
    state.center = b

    # --- backward: bonds L-3 .. 0 ----------------------------------------
    for b in range(n - 3, -1, -1):
        if two_site_allowed(b):
            lw1 = fuse_left(lenv[b + 1], mpo[b + 1])
            a[b + 1] = _evolve(lambda x: h_one_site_fused(lw1, renv[b + 1], x),
                               a[b + 1], -0.5 * dt, meter)
            theta = np.tensordot(a[b], a[b + 1], axes=(2, 0))
            lw = fuse_left(lenv[b], mpo[b])
            rw = fuse_right(renv[b + 1], mpo[b + 1])
            theta = _evolve(lambda x: h_two_site_fused(lw, rw, x),
                            theta, 0.5 * dt, meter)
            a[b], a[b + 1], disc = split(theta, to_right=False)
            record_split(b, disc)
            meter["two_site_visits"] += 1
            renv[b] = grow_right(renv[b + 1], a[b + 1], mpo[b + 1])
        else:
            lmat, q = _lq_right(a[b + 1])
            a[b + 1] = q
            renv[b] = grow_right(renv[b + 1], a[b + 1], mpo[b + 1])
            lmat = _evolve(lambda x, b=b: h_zero_site(lenv[b + 1], renv[b], x),
                           lmat, -0.5 * dt, meter)
            a[b] = np.tensordot(a[b], lmat, axes=(2, 0))
            lw0 = fuse_left(lenv[b], mpo[b])
            a[b] = _evolve(lambda x: h_one_site_fused(lw0, renv[b], x),
                           a[b], 0.5 * dt, meter)
            meter["one_site_visits"] += 1
        state.center = b

    meter["bond_discarded"] = bond_disc


def coherent(state, mpo, dt, updater: str, direction: str, chi_max: int, meter):
    """Advance ``state`` by ``dt`` under ``mpo`` with the chosen updater/direction.

    The state must be normalized with its orthogonality center at site 0; it is
    returned in the same gauge.
    """
    if updater not in UPDATER_IDS:  # pragma: no cover - plans are validated
        raise ValueError(f"illegal updater {updater!r}")
    if direction not in DIRECTIONS:  # pragma: no cover
        raise ValueError(f"illegal direction {direction!r}")
    meter["coherent_calls"] += 1
    if direction == "RL_FIRST":
        _reflect_state(state)
        state.recanonicalize(0)
        _sweep_lr(state, reflect_mpo(mpo), dt, updater, chi_max, meter)
        _reflect_state(state)
        state.recanonicalize(0)
        # report per-bond truncation in the physical (unreflected) frame
        meter["bond_discarded"] = list(reversed(meter["bond_discarded"]))
    else:
        _sweep_lr(state, mpo, dt, updater, chi_max, meter)
    state.normalize()
    meter["max_bond"] = max(meter["max_bond"], state.max_bond())

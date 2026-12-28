"""Krylov (Lanczos) evaluation of ``exp(-1j * tau * H) v`` for Hermitian H.

The local propagator used by every coherent updater. The iteration budget is
part of the frozen numerical contract: at most ``MAX_ITER`` Lanczos iterations
with residual tolerance ``TOL``; a 26th iteration is never taken.

Convergence is screened by the cheap a-priori bound
``|tau|^k prod(beta_i) / k!`` and only confirmed with the exact residual
``|tau| * beta_k * |y_k|`` once that bound is small, which keeps the small
eigen-decomposition off the hot path.
"""
from __future__ import annotations

import numpy as np

MAX_ITER = 25
TOL = 1e-10


def _tridiag_exp(alphas, betas, tau):
    n = len(alphas)
    t = np.diag(np.asarray(alphas, dtype=np.float64))
    if n > 1:
        off = np.asarray(betas[:n - 1], dtype=np.float64)
        t += np.diag(off, 1) + np.diag(off, -1)
    evals, evecs = np.linalg.eigh(t)
    return evecs @ (np.exp(-1j * tau * evals) * evecs[0, :].conj())


def expm_krylov(matvec, v, tau, max_iter: int = MAX_ITER, tol: float = TOL):
    """Return ``(exp(-1j*tau*H) v, iterations_used)``.

    ``matvec(x)`` applies the Hermitian H; ``v`` may have any shape (it is
    flattened internally and restored on return).
    """
    beta0 = float(np.linalg.norm(v))
    if beta0 == 0.0:
        return v.copy(), 0
    basis = [v / beta0]
    alphas = []
    betas = []
    atau = abs(tau)
    bound = 1.0
    used = 0
    coeffs = None
    for k in range(max_iter):
        used = k + 1
        w = matvec(basis[k])
        alpha = float(np.real(np.vdot(basis[k], w)))
        w = w - alpha * basis[k]
        if k > 0:
            w = w - betas[k - 1] * basis[k - 1]
        for q in basis:  # full reorthogonalisation; the Krylov space is tiny
            w = w - np.vdot(q, w) * q
        alphas.append(alpha)
        beta = float(np.linalg.norm(w))
        if beta < 1e-14:
            coeffs = _tridiag_exp(alphas, betas, tau)
            break
        bound *= atau * beta / (k + 1)
        if k >= 1 and bound < tol * 1e3:
            coeffs = _tridiag_exp(alphas, betas, tau)
            if atau * beta * abs(coeffs[-1]) < tol:
                break
        betas.append(beta)
        basis.append(w / beta)
    if coeffs is None:
        coeffs = _tridiag_exp(alphas, betas, tau)
    out = np.zeros(v.shape, dtype=np.complex128)
    for c, q in zip(coeffs, basis):
        out = out + c * q
    return beta0 * out, used

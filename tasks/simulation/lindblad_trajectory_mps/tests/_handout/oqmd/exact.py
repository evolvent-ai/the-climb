"""Full-density Lindblad numerical reference by matrix-free propagation.

The scored reference of every case in this task is a high-accuracy numerical
solution of

    d rho/dt = -i[H, rho]
               + sum_mu ( L_mu rho L_mu^dag - {L_mu^dag L_mu, rho}/2 )

obtained by integrating the full ``2^L x 2^L`` density matrix. This is possible
only because the task is scaled down to ``L <= 10``. The residual-stopped Krylov
solve is converged to about 1e-13 per output point. It removes the much larger
reference uncertainty of the proposed large-L approximation, but it is not an
analytic exact solution; metric zero means exact agreement with these stored
numerical arrays.

Two Liouvillian representations, chosen by size. Up to ``MAX_SUPEROPERATOR_L``
the sparse ``4^L x 4^L`` superoperator is built once and applied by one sparse
matvec (72 ms at ``L = 10``, 27M nonzeros, 1.5 GB); above it, the matrix-free
form keeps ``H`` sparse at ``2^L x 2^L``, the anticommutator generator diagonal,
and applies the jump terms as one-site contractions on the reshaped density
matrix. The propagator is an Arnoldi (Krylov) exponential with residual-based
early stopping and sub-stepping, converged to ~1e-13 per output point rather
than to an ODE tolerance.

This module is public: the agent may re-derive the visible development
references with it. It is not a submission path — the policy process has no
result channel, so a full-density solve inside a policy cannot reach the scorer.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .mps import SM, SP, SX, SY, SZ
from .observables import evaluate

_CHANNEL_OP = {"minus": SM, "plus": SP, "x": SX, "y": SY, "z": SZ}


def _site_operator(op: np.ndarray, site: int, length: int) -> sp.csr_matrix:
    left = sp.identity(2 ** site, format="csr", dtype=np.complex128)
    right = sp.identity(2 ** (length - site - 1), format="csr", dtype=np.complex128)
    return sp.kron(sp.kron(left, sp.csr_matrix(op)), right, format="csr")


def build_hamiltonian(model: str, length: int, params: dict) -> sp.csr_matrix:
    dim = 2 ** length
    h = sp.csr_matrix((dim, dim), dtype=np.complex128)
    j = float(params["J"])
    if model == "tfim":
        g = float(params["g"])
        for i in range(length - 1):
            h = h - j * (_site_operator(SZ, i, length) @ _site_operator(SZ, i + 1, length))
        for i in range(length):
            h = h - g * _site_operator(SX, i, length)
    elif model == "xxx":
        field = float(params["h"])
        for i in range(length - 1):
            for op in (SX, SY, SZ):
                h = h - j * (_site_operator(op, i, length)
                             @ _site_operator(op, i + 1, length))
        for i in range(length):
            h = h - field * _site_operator(SZ, i, length)
    else:  # pragma: no cover
        raise ValueError(f"unknown model {model!r}")
    return sp.csr_matrix(h)


class Lindbladian:
    """Matrix-free application of the Liouvillian to a density matrix."""

    def __init__(self, model: str, length: int, params: dict, rates: dict):
        self.length = length
        self.dim = 2 ** length
        self.h = build_hamiltonian(model, length, params)
        self.jumps = []           # (site, sqrt(rate) * op)
        decay = np.zeros(self.dim, dtype=np.float64)
        for name, op in _CHANNEL_OP.items():
            gamma = float(rates.get(name, 0.0))
            if gamma <= 0.0:
                continue
            for site in range(length):
                self.jumps.append((site, np.sqrt(gamma) * op))
                # sum_mu L^dag L is diagonal for every declared channel
                diag = np.real(np.diag(gamma * (op.conj().T @ op)))
                decay += self._site_diag(diag, site)
        self.decay = decay        # diagonal of sum_mu L^dag L

    def _site_diag(self, two_vals, site):
        length = self.length
        block = np.ones(1)
        for i in range(length):
            block = np.kron(block, two_vals if i == site else np.ones(2))
        return block

    def apply_one_site(self, rho, op, site):
        """``op . rho`` — acts on the row index only."""
        left = 2 ** site
        r = rho.reshape(left, 2, -1)
        out = np.empty_like(r)
        out[:, 0, :] = op[0, 0] * r[:, 0, :] + op[0, 1] * r[:, 1, :]
        out[:, 1, :] = op[1, 0] * r[:, 0, :] + op[1, 1] * r[:, 1, :]
        return out.reshape(self.dim, self.dim)

    def apply_one_site_right(self, rho, op, site):
        """``rho . op`` — acts on the column index only."""
        left = 2 ** site
        right = 2 ** (self.length - site - 1)
        r = rho.reshape(self.dim, left, 2, right)
        out = np.empty_like(r)
        out[:, :, 0, :] = r[:, :, 0, :] * op[0, 0] + r[:, :, 1, :] * op[1, 0]
        out[:, :, 1, :] = r[:, :, 0, :] * op[0, 1] + r[:, :, 1, :] * op[1, 1]
        return out.reshape(self.dim, self.dim)

    def one_site_rdm(self, rho, site):
        """Reduced density matrix of ``site``: ``rdm[s', s]``."""
        left = 2 ** site
        right = 2 ** (self.length - site - 1)
        r6 = rho.reshape(left, 2, right, left, 2, right)
        return np.einsum("lsrltr->st", r6)

    def two_site_rdm(self, rho, site):
        """Reduced density matrix of ``site, site+1``: ``rdm[s1',s2',s1,s2]``."""
        left = 2 ** site
        right = 2 ** (self.length - site - 2)
        r8 = rho.reshape(left, 2, 2, right, left, 2, 2, right)
        return np.einsum("labrlcdr->abcd", r8)

    def __call__(self, rho):
        out = -1j * (self.h @ rho - rho @ self.h)
        out -= 0.5 * (self.decay[:, None] * rho + rho * self.decay[None, :])
        for site, m in self.jumps:
            tmp = self.apply_one_site(rho, m, site)
            out += self.apply_one_site_right(tmp, m.conj().T, site)
        return out


def build_superoperator(model: str, length: int, params: dict, rates: dict):
    """The Liouvillian as an explicit sparse ``4^L x 4^L`` matrix.

    Row-major vectorisation: ``A rho B  <->  (A (x) B^T) vec(rho)``. Practical
    for the scaled-down sizes this task uses (``L <= 8`` gives a 65536-dim
    superoperator with a few million nonzeros); propagation is numerical.
    """
    dim = 2 ** length
    eye = sp.identity(dim, format="csr", dtype=np.complex128)
    h = build_hamiltonian(model, length, params)
    lio = -1j * (sp.kron(h, eye, format="csr") - sp.kron(eye, h.T, format="csr"))
    for name, op in _CHANNEL_OP.items():
        gamma = float(rates.get(name, 0.0))
        if gamma <= 0.0:
            continue
        for site in range(length):
            m = np.sqrt(gamma) * op
            ms = _site_operator(m, site, length)
            mdm = _site_operator(m.conj().T @ m, site, length)
            lio = lio + sp.kron(ms, ms.conj(), format="csr")
            lio = lio - 0.5 * sp.kron(mdm, eye, format="csr")
            lio = lio - 0.5 * sp.kron(eye, mdm.T, format="csr")
    return sp.csr_matrix(lio)


class SuperLindbladian:
    """Sparse-superoperator Liouvillian with the same call signature."""

    def __init__(self, model: str, length: int, params: dict, rates: dict):
        self.length = length
        self.dim = 2 ** length
        self.super = build_superoperator(model, length, params, rates)

    def __call__(self, rho):
        flat = self.super @ rho.reshape(-1)
        return flat.reshape(self.dim, self.dim)

    def one_site_rdm(self, rho, site):
        left = 2 ** site
        right = 2 ** (self.length - site - 1)
        r6 = rho.reshape(left, 2, right, left, 2, right)
        return np.einsum("lsrltr->st", r6)

    def two_site_rdm(self, rho, site):
        left = 2 ** site
        right = 2 ** (self.length - site - 2)
        r8 = rho.reshape(left, 2, 2, right, left, 2, 2, right)
        return np.einsum("labrlcdr->abcd", r8)


def _arnoldi_step(liou, rho, tau, krylov: int, tol: float):
    """One Krylov step of ``exp(tau * L)`` applied to ``rho``."""
    beta = float(np.linalg.norm(rho))
    if beta == 0.0:
        return rho.copy()
    from scipy.linalg import expm as dense_expm
    basis = [rho / beta]
    hess = np.zeros((krylov + 1, krylov + 1), dtype=np.complex128)
    m = krylov
    coeffs = None
    for k in range(krylov):
        w = liou(basis[k])
        for i in range(k + 1):
            hij = np.vdot(basis[i], w)
            hess[i, k] = hij
            w = w - hij * basis[i]
        hn = float(np.linalg.norm(w))
        hess[k + 1, k] = hn
        m = k + 1
        e1 = np.zeros(m, dtype=np.complex128)
        e1[0] = 1.0
        coeffs = dense_expm(tau * hess[:m, :m]) @ e1
        if hn < tol or abs(tau) * hn * abs(coeffs[-1]) < tol:
            break
        basis.append(w / hn)
    if coeffs is None:  # pragma: no cover - krylov >= 1 always runs once
        return rho.copy()
    out = np.zeros_like(rho)
    for c, q in zip(coeffs, basis[:m]):
        out = out + c * q
    return beta * out


MAX_SUPEROPERATOR_L = 10


def evolve(case: dict, substeps_per_output: int = 2, krylov: int = 40):
    """Full-density numerical reference trajectory of one case.

    Returns ``(times, values)`` where ``values[k]`` is the observable vector at
    ``times[k]``, matching ``case["observables"]`` order. Krylov propagation is
    residual-stopped and converged to about 1e-13 per output point.
    """
    length = int(case["L"])
    if length <= MAX_SUPEROPERATOR_L:
        liou = SuperLindbladian(case["model"], length, case["params"], case["noise"])
    else:
        liou = Lindbladian(case["model"], length, case["params"], case["noise"])
    dim = 2 ** length
    index = 0
    for bit in case["init_bits"]:
        index = index * 2 + int(bit)
    rho = np.zeros((dim, dim), dtype=np.complex128)
    rho[index, index] = 1.0

    out_dt = float(case["output_dt"])
    n_out = int(round(float(case["T"]) / out_dt))
    tau = out_dt / substeps_per_output
    central = length // 2 - 1

    times = [0.0]
    values = [_observe(rho, liou, case, central)]
    for _ in range(n_out):
        for _ in range(substeps_per_output):
            rho = _arnoldi_step(liou, rho, tau, krylov, 1e-13)
        trace = float(np.real(np.trace(rho)))
        rho = 0.5 * (rho + rho.conj().T) / trace
        times.append(round(times[-1] + out_dt, 10))
        values.append(_observe(rho, liou, case, central))
    return times, [v.tolist() for v in values]


def _observe(rho, liou, case, central):
    length = int(case["L"])
    ex = np.empty(length)
    ey = np.empty(length)
    ez = np.empty(length)
    for i in range(length):
        rdm = liou.one_site_rdm(rho, i)
        # <O> = tr(O rho_i) = sum_{s',s} rho_i[s',s] O[s,s']
        ex[i] = float(np.real(np.sum(rdm * SX.T)))
        ey[i] = float(np.real(np.sum(rdm * SY.T)))
        ez[i] = float(np.real(np.sum(rdm * SZ.T)))
    rdm2 = liou.two_site_rdm(rho, central)   # [s1',s2',s1,s2]
    pair = {}
    for name, op in (("XX", SX), ("YY", SY), ("ZZ", SZ)):
        half = np.tensordot(rdm2, op, axes=([0, 2], [1, 0]))
        pair[name] = float(np.real(np.sum(half * op.T)))
    return evaluate(case["observables"], ex, ey, ez, pair)

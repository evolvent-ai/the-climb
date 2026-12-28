"""Matrix-product states for the trajectory-MPS worker.

Conventions
-----------
* site tensor ``A[i]`` has shape ``(Dl, 2, Dr)`` (left bond, physical, right bond),
  dtype ``complex128``; ``Dl == 1`` at site 0 and ``Dr == 1`` at site L-1.
* physical basis is ``(|0>, |1>)`` with ``Z|0> = +|0>`` and ``Z|1> = -|1>``.
* an MPS carries an explicit orthogonality ``center``: sites left of it are
  left-canonical, sites right of it are right-canonical, and the whole norm sits
  in the center tensor (so ``norm() == ||A[center]||_F``).

Nothing here is stochastic and nothing here knows about policies; this module is
pure linear algebra owned by the task.
"""
from __future__ import annotations

import numpy as np

I2 = np.eye(2, dtype=np.complex128)
SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
# sigma^- lowers |0> -> |1> in the Z|0>=+|0> convention, i.e. |1><0|.
SM = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
SP = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)

PAULI = {"I": I2, "X": SX, "Y": SY, "Z": SZ, "SM": SM, "SP": SP}


def _qr_left(A: np.ndarray):
    """A (Dl,d,Dr) -> (Q (Dl,d,r) left-canonical, R (r,Dr))."""
    dl, d, dr = A.shape
    q, r = np.linalg.qr(A.reshape(dl * d, dr))
    return q.reshape(dl, d, q.shape[1]), r


def _lq_right(A: np.ndarray):
    """A (Dl,d,Dr) -> (L (Dl,r), Q (r,d,Dr) right-canonical)."""
    dl, d, dr = A.shape
    m = A.reshape(dl, d * dr)
    q1, r1 = np.linalg.qr(m.conj().T)          # m^dagger = q1 r1
    lmat = r1.conj().T                          # (Dl, r)
    q = q1.conj().T                             # (r, d*Dr), rows orthonormal
    return lmat, q.reshape(q.shape[0], d, dr)


def split_two_site(theta: np.ndarray, chi_max: int, cutoff: float,
                   to_right: bool):
    """SVD-split a two-site tensor ``theta`` (Dl,d,d,Dr).

    Returns ``(left, right, discarded_sq)``. ``to_right=True`` puts the singular
    values into the right tensor (orthogonality center moves right); otherwise
    into the left one. ``discarded_sq`` is the squared norm of the dropped
    singular values (relative to the total), the standard truncation diagnostic.
    """
    dl, d1, d2, dr = theta.shape
    mat = theta.reshape(dl * d1, d2 * dr)
    u, s, vh = np.linalg.svd(mat, full_matrices=False)
    total = float(np.sum(s ** 2))
    if total <= 0.0:
        keep = 1
    else:
        rel = s / s[0]
        keep = int(np.sum(rel > cutoff))
        keep = max(1, min(keep, chi_max))
    discarded = float(np.sum(s[keep:] ** 2)) / total if total > 0.0 else 0.0
    u, s, vh = u[:, :keep], s[:keep], vh[:keep, :]
    if to_right:
        left = u.reshape(dl, d1, keep)
        right = (s[:, None] * vh).reshape(keep, d2, dr)
    else:
        left = (u * s[None, :]).reshape(dl, d1, keep)
        right = vh.reshape(keep, d2, dr)
    return left, right, discarded


class MPS:
    """A finite open-boundary MPS with an explicit orthogonality center."""

    __slots__ = ("tensors", "center")

    def __init__(self, tensors, center: int = 0):
        self.tensors = tensors
        self.center = center

    # --- construction -----------------------------------------------------
    @staticmethod
    def product_state(bits) -> "MPS":
        tensors = []
        for b in bits:
            a = np.zeros((1, 2, 1), dtype=np.complex128)
            a[0, int(b), 0] = 1.0
            tensors.append(a)
        return MPS(tensors, center=0)

    def copy(self) -> "MPS":
        return MPS([t.copy() for t in self.tensors], self.center)

    # --- basic properties -------------------------------------------------
    @property
    def L(self) -> int:
        return len(self.tensors)

    def bond_dims(self):
        return [t.shape[2] for t in self.tensors[:-1]]

    def max_bond(self) -> int:
        return max([1] + self.bond_dims())

    def norm(self) -> float:
        return float(np.linalg.norm(self.tensors[self.center]))

    def normalize(self) -> float:
        n = self.norm()
        if n > 0.0:
            self.tensors[self.center] = self.tensors[self.center] / n
        return n

    # --- gauge moves ------------------------------------------------------
    def move_center(self, target: int) -> None:
        while self.center < target:
            i = self.center
            q, r = _qr_left(self.tensors[i])
            self.tensors[i] = q
            self.tensors[i + 1] = np.tensordot(r, self.tensors[i + 1], axes=(1, 0))
            self.center = i + 1
        while self.center > target:
            i = self.center
            lmat, q = _lq_right(self.tensors[i])
            self.tensors[i] = q
            self.tensors[i - 1] = np.tensordot(self.tensors[i - 1], lmat, axes=(2, 0))
            self.center = i - 1

    def recanonicalize(self, target: int = 0) -> None:
        """Restore canonical form after arbitrary local operators were applied.

        Sweeps L-1 -> 0 then 0 -> target, so no assumption is made about the
        current gauge. Bond dimensions are never increased by this.
        """
        for i in range(self.L - 1, 0, -1):
            lmat, q = _lq_right(self.tensors[i])
            self.tensors[i] = q
            self.tensors[i - 1] = np.tensordot(self.tensors[i - 1], lmat, axes=(2, 0))
        self.center = 0
        if target != 0:
            self.move_center(target)

    # --- local operators --------------------------------------------------
    def apply_one_site(self, op: np.ndarray, site: int) -> None:
        """A[site] <- op . A[site]; the gauge outside ``site`` is untouched."""
        a = self.tensors[site]
        self.tensors[site] = np.tensordot(op, a, axes=([1], [1])).transpose(1, 0, 2)

    def apply_site_ops(self, ops) -> None:
        """Apply a list of L one-site operators (``None`` skips a site)."""
        for i, op in enumerate(ops):
            if op is not None:
                self.apply_one_site(op, i)

    # --- expectation values ----------------------------------------------
    def product_expectation(self, ops) -> complex:
        """``<psi| op_0 (x) op_1 (x) ... |psi>`` for one-site ``ops`` (None = I).

        Needs no canonical form and mutates nothing; used for the exact no-jump
        survival weight of a dissipative layer.
        """
        env = np.ones((1, 1), dtype=np.complex128)
        for i, a in enumerate(self.tensors):
            op = ops[i]
            b = a if op is None else np.tensordot(
                op, a, axes=([1], [1])).transpose(1, 0, 2)
            tmp = np.tensordot(env, b, axes=([1], [0]))
            env = np.tensordot(a.conj(), tmp, axes=([0, 1], [0, 1]))
        return complex(env[0, 0])

    def local_expectations(self, want_two_site_bond: int = -1):
        """One-site <X_i>, <Y_i>, <Z_i> for every site, in ONE canonical sweep.

        Returns ``(ex, ey, ez, pair)`` where ``pair`` is a dict of central-bond
        two-site correlators ``{"XX":.., "YY":.., "ZZ":..}`` when
        ``want_two_site_bond >= 0`` (bond b couples sites b and b+1), else ``{}``.

        The sweep runs on a private copy of the tensor list, so the caller's
        state and gauge are untouched. The state must be normalized.
        """
        tensors = list(self.tensors)
        center = self.center
        # gauge down to site 0 without disturbing the caller
        for i in range(center, 0, -1):
            lmat, q = _lq_right(tensors[i])
            tensors[i] = q
            tensors[i - 1] = np.tensordot(tensors[i - 1], lmat, axes=(2, 0))
        n = len(tensors)
        ex = np.empty(n)
        ey = np.empty(n)
        ez = np.empty(n)
        pair = {}
        for i in range(n):
            a = tensors[i]
            # one-site reduced density matrix rho[s', s] (the center's gauge
            # makes the rest of the chain contract to the identity)
            rho = np.tensordot(a.conj(), a, axes=([0, 2], [0, 2]))
            ex[i] = float(np.real(np.sum(rho * SX)))
            ey[i] = float(np.real(np.sum(rho * SY)))
            ez[i] = float(np.real(np.sum(rho * SZ)))
            if i == want_two_site_bond and i + 1 < n:
                theta = np.tensordot(a, tensors[i + 1], axes=(2, 0))  # (l,s1,s2,r)
                rho2 = np.tensordot(theta.conj(), theta, axes=([0, 3], [0, 3]))
                for name, op in (("XX", SX), ("YY", SY), ("ZZ", SZ)):
                    half = np.tensordot(rho2, op, axes=([0, 2], [0, 1]))
                    pair[name] = float(np.real(np.sum(half * op)))
            if i + 1 < n:
                q, r = _qr_left(tensors[i])
                tensors[i] = q
                tensors[i + 1] = np.tensordot(r, tensors[i + 1], axes=(1, 0))
        return ex, ey, ez, pair

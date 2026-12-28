"""Hamiltonian MPOs and the environment/effective-Hamiltonian contractions.

MPO tensor ``W[i]`` has shape ``(wl, wr, d_out, d_in)``.  Boundary MPO tensors
are already contracted with the boundary vectors, so ``W[0].shape[0] == 1`` and
``W[-1].shape[1] == 1``.

Hamiltonians (open boundaries, sites counted from 0):

    H_TFIM = -J sum_i Z_i Z_{i+1} - g sum_i X_i
    H_XXX  = -J sum_i (X_i X_{i+1} + Y_i Y_{i+1} + Z_i Z_{i+1}) - h sum_i Z_i
"""
from __future__ import annotations

import numpy as np

from .mps import I2, SX, SY, SZ


def _bulk_tfim(j: float, g: float) -> np.ndarray:
    w = np.zeros((3, 3, 2, 2), dtype=np.complex128)
    w[0, 0] = I2
    w[1, 0] = SZ
    w[2, 0] = -g * SX
    w[2, 1] = -j * SZ
    w[2, 2] = I2
    return w


def _bulk_xxx(j: float, h: float) -> np.ndarray:
    w = np.zeros((5, 5, 2, 2), dtype=np.complex128)
    w[0, 0] = I2
    w[1, 0] = SX
    w[2, 0] = SY
    w[3, 0] = SZ
    w[4, 0] = -h * SZ
    w[4, 1] = -j * SX
    w[4, 2] = -j * SY
    w[4, 3] = -j * SZ
    w[4, 4] = I2
    return w


def build_mpo(model: str, length: int, params: dict):
    """Return the list of L MPO tensors for ``model`` in {"tfim","xxx"}."""
    if model == "tfim":
        bulk = _bulk_tfim(float(params["J"]), float(params["g"]))
    elif model == "xxx":
        bulk = _bulk_xxx(float(params["J"]), float(params["h"]))
    else:  # pragma: no cover - guarded by the case loader
        raise ValueError(f"unknown model {model!r}")
    tensors = [bulk.copy() for _ in range(length)]
    tensors[0] = tensors[0][-1:, :, :, :]      # left boundary vector (0,...,0,1)
    tensors[-1] = tensors[-1][:, :1, :, :]     # right boundary vector (1,0,...,0)
    return tensors


def reflect_mpo(mpo):
    """The task-owned reflection R applied to an MPO (sites and bonds mirrored)."""
    return [w.transpose(1, 0, 2, 3).copy() for w in reversed(mpo)]


# --- environments ---------------------------------------------------------

def trivial_env() -> np.ndarray:
    return np.ones((1, 1, 1), dtype=np.complex128)


def grow_left(lenv: np.ndarray, a: np.ndarray, w: np.ndarray) -> np.ndarray:
    s1 = np.tensordot(lenv, a, axes=([2], [0]))            # (p,a,s,y)
    s2 = np.tensordot(s1, w, axes=([1, 2], [0, 3]))        # (p,y,b,t)
    s3 = np.tensordot(a.conj(), s2, axes=([0, 1], [0, 3]))  # (x,y,b)
    return s3.transpose(0, 2, 1)


def grow_right(renv: np.ndarray, a: np.ndarray, w: np.ndarray) -> np.ndarray:
    s1 = np.tensordot(a, renv, axes=([2], [2]))            # (y,s,p,b)
    s2 = np.tensordot(s1, w, axes=([1, 3], [3, 1]))        # (y,p,a,t)
    s3 = np.tensordot(a.conj(), s2, axes=([2, 1], [1, 3]))  # (x,y,a)
    return s3.transpose(0, 2, 1)


def right_environments(tensors, mpo):
    """``renv[i]`` contracts sites > i; ``renv[L-1]`` is trivial."""
    n = len(tensors)
    renv = [None] * n
    renv[n - 1] = trivial_env()
    for i in range(n - 1, 0, -1):
        renv[i - 1] = grow_right(renv[i], tensors[i], mpo[i])
    return renv


# --- effective-Hamiltonian applications -----------------------------------

def fuse_left(lenv, w):
    """``LW[X,l,b,t,s]`` — the left environment pre-contracted with one MPO tensor."""
    return np.tensordot(lenv, w, axes=([1], [0]))


def fuse_right(renv, w):
    """``RW[Z,r,b,t,s]`` — the right environment pre-contracted with one MPO tensor."""
    return np.tensordot(renv, w, axes=([1], [1]))


def h_one_site_fused(lw, renv, v):
    s1 = np.tensordot(lw, v, axes=([1, 4], [0, 1]))        # (X,b,t,r)
    return np.tensordot(s1, renv, axes=([1, 3], [1, 2]))   # (X,t,Z)


def h_two_site_fused(lw, rw, theta):
    s1 = np.tensordot(lw, theta, axes=([1, 4], [0, 1]))    # (X,b,t1,s2,r)
    out = np.tensordot(s1, rw, axes=([1, 3, 4], [2, 4, 1]))  # (X,t1,Z,t2)
    return out.transpose(0, 1, 3, 2)                       # (X,t1,t2,Z)


def h_one_site(lenv, renv, w, v):
    return h_one_site_fused(fuse_left(lenv, w), renv, v)


def h_two_site(lenv, renv, w1, w2, theta):
    return h_two_site_fused(fuse_left(lenv, w1), fuse_right(renv, w2), theta)


def h_zero_site(lenv, renv, c):
    s1 = np.tensordot(lenv, c, axes=([2], [0]))            # (X,a,r)
    return np.tensordot(s1, renv, axes=([1, 2], [1, 2]))   # (X,Z)

"""Noise channels and the task-owned unravelling registry.

A case declares site-uniform Lindblad rates over the canonical channel order
``minus, plus, x, y, z`` with collapse operators

    sqrt(g_minus) sigma^-,  sqrt(g_plus) sigma^+,
    sqrt(g_x) X,  sqrt(g_y) Y,  sqrt(g_z) Z.

An *unravelling plan* replaces the collapse operators of one site by another
set that leaves the one-site Lindblad **generator** invariant; only members of
this registry are legal:

``STD``
    the declared collapse operator itself.
``PAULI_PROJECTOR_a`` (a in x,y,z; only on the matching Pauli channel)
    ``P_{a,+-} = (I +- sigma_a)/2`` each carrying rate ``2*gamma``.
``ANALOG_TP_PI4_a`` (a in x,y,z; only on the matching Pauli channel)
    the unitary-mixture two-point law at ``theta = +-pi/4`` with equal weights
    and total rate ``lambda = 2*gamma``, i.e. ``sqrt(gamma) (I +- i sigma_a)/sqrt(2)``.
``HADAMARD_FIRST2`` (whole-site plan)
    mix the first two existing collapse vectors of the site with the fixed 2x2
    Hadamard unitary and leave the remaining channels ``STD``.

Every admitted plan is *verified*, not trusted: :func:`generator_error` rebuilds
the 4x4 one-site dissipator superoperator from the plan's operators and compares
it to the one built from the declared channels. Plans failing at 1e-12 relative
Frobenius error are rejected by the worker.
"""
from __future__ import annotations

import numpy as np

from .mps import I2, SM, SP, SX, SY, SZ

CANONICAL_CHANNELS = ("minus", "plus", "x", "y", "z")
_BASE_OP = {"minus": SM, "plus": SP, "x": SX, "y": SY, "z": SZ}
_PAULI_AXIS = {"x": SX, "y": SY, "z": SZ}

HADAMARD = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)

GENERATOR_TOL = 1e-12


def legal_ids(channel: str):
    """Registry ids compatible with ``channel``."""
    if channel in ("minus", "plus"):
        return ("STD",)
    return ("STD", f"PAULI_PROJECTOR_{channel}", f"ANALOG_TP_PI4_{channel}")


def active_channels(rates: dict):
    """Channel names with a nonzero rate, in canonical order."""
    return tuple(c for c in CANONICAL_CHANNELS if float(rates.get(c, 0.0)) > 0.0)


def _expand(channel: str, gamma: float, reg_id: str):
    """Collapse operators for one channel under one registry id."""
    if reg_id == "STD":
        return [np.sqrt(gamma) * _BASE_OP[channel]]
    if reg_id.startswith("PAULI_PROJECTOR_"):
        axis = reg_id[len("PAULI_PROJECTOR_"):]
        if axis != channel:
            raise ValueError(f"{reg_id} is not compatible with channel {channel}")
        s = _PAULI_AXIS[axis]
        amp = np.sqrt(2.0 * gamma)
        return [amp * (I2 + s) / 2.0, amp * (I2 - s) / 2.0]
    if reg_id.startswith("ANALOG_TP_PI4_"):
        axis = reg_id[len("ANALOG_TP_PI4_"):]
        if axis != channel:
            raise ValueError(f"{reg_id} is not compatible with channel {channel}")
        s = _PAULI_AXIS[axis]
        amp = np.sqrt(gamma)
        return [amp * (I2 + 1j * s) / np.sqrt(2.0),
                amp * (I2 - 1j * s) / np.sqrt(2.0)]
    raise ValueError(f"unknown registry id {reg_id!r}")


def build_site_operators(channels, rates: dict, plan):
    """Collapse operators of one site under ``plan``.

    ``plan`` is either ``{"kind": "HADAMARD_FIRST2"}`` or
    ``{"kind": "CHANNELWISE", "ids": [...]}`` with one id per active channel.
    Returns a list of 2x2 complex matrices in canonical channel order.
    """
    kind = plan.get("kind")
    if kind == "HADAMARD_FIRST2":
        if len(channels) < 2:
            raise ValueError("HADAMARD_FIRST2 needs at least two channels")
        base = [np.sqrt(float(rates[c])) * _BASE_OP[c] for c in channels]
        m0, m1 = base[0], base[1]
        mixed = [HADAMARD[0, 0] * m0 + HADAMARD[0, 1] * m1,
                 HADAMARD[1, 0] * m0 + HADAMARD[1, 1] * m1]
        return mixed + base[2:]
    if kind == "CHANNELWISE":
        ids = plan.get("ids")
        if not isinstance(ids, (list, tuple)) or len(ids) != len(channels):
            raise ValueError("CHANNELWISE must give exactly one id per channel")
        ops = []
        for channel, reg_id in zip(channels, ids):
            ops.extend(_expand(channel, float(rates[channel]), str(reg_id)))
        return ops
    raise ValueError(f"unknown unravelling plan kind {kind!r}")


def dissipator_superoperator(ops):
    """The 4x4 one-site Lindblad dissipator for collapse operators ``ops``."""
    d = np.zeros((4, 4), dtype=np.complex128)
    for m in ops:
        mdm = m.conj().T @ m
        d += np.kron(m, m.conj())
        d -= 0.5 * np.kron(mdm, I2)
        d -= 0.5 * np.kron(I2, mdm.T)
    return d


def generator_error(channels, rates: dict, ops) -> float:
    """Relative Frobenius error of ``ops`` against the declared channel set."""
    ref_ops = [np.sqrt(float(rates[c])) * _BASE_OP[c] for c in channels]
    ref = dissipator_superoperator(ref_ops)
    got = dissipator_superoperator(ops)
    denom = np.linalg.norm(ref)
    if denom == 0.0:
        return float(np.linalg.norm(got))
    return float(np.linalg.norm(got - ref) / denom)


def decay_generator(ops) -> np.ndarray:
    """``D = 0.5 * sum_k M_k^dagger M_k`` — the no-jump decay generator."""
    d = np.zeros((2, 2), dtype=np.complex128)
    for m in ops:
        d += 0.5 * (m.conj().T @ m)
    return d


def expm_hermitian(mat: np.ndarray, tau: float) -> np.ndarray:
    """``exp(-tau * mat)`` for Hermitian ``mat`` (2x2)."""
    evals, evecs = np.linalg.eigh(mat)
    return (evecs * np.exp(-tau * evals)[None, :]) @ evecs.conj().T


def pauli_decomposition(mat: np.ndarray):
    """``(c_I, c_x, c_y, c_z)`` with ``mat = c_I I + c_x X + c_y Y + c_z Z``."""
    return (float(np.real(np.trace(mat)) / 2.0),
            float(np.real(np.trace(mat @ SX)) / 2.0),
            float(np.real(np.trace(mat @ SY)) / 2.0),
            float(np.real(np.trace(mat @ SZ)) / 2.0))


class SiteRegistry:
    """Cached operator/decay construction for one case's site channel set."""

    def __init__(self, rates: dict, length: int):
        self.rates = {c: float(rates.get(c, 0.0)) for c in CANONICAL_CHANNELS}
        self.channels = active_channels(self.rates)
        self.length = length
        self._ops_cache = {}
        self._decay_cache = {}
        if not self.channels:
            raise ValueError("a case must declare at least one noise channel")

    def plan_key(self, plan):
        kind = plan.get("kind")
        if kind == "HADAMARD_FIRST2":
            return ("H2",)
        return ("CW",) + tuple(str(x) for x in plan.get("ids", ()))

    def operators(self, plan):
        key = self.plan_key(plan)
        cached = self._ops_cache.get(key)
        if cached is None:
            ops = build_site_operators(self.channels, self.rates, plan)
            err = generator_error(self.channels, self.rates, ops)
            if not np.isfinite(err) or err > GENERATOR_TOL:
                raise ValueError(
                    f"unravelling plan does not preserve the one-site generator "
                    f"(relative error {err:.3e} > {GENERATOR_TOL:g})")
            cached = ops
            self._ops_cache[key] = ops
        return cached

    def decay_matrix(self, plan, tau: float):
        key = (self.plan_key(plan), round(float(tau), 12))
        cached = self._decay_cache.get(key)
        if cached is None:
            cached = expm_hermitian(decay_generator(self.operators(plan)), tau)
            self._decay_cache[key] = cached
        return cached

    def validate_plan(self, plan) -> None:
        """Raise unless ``plan`` is a legal, generator-preserving site plan."""
        kind = plan.get("kind")
        if kind == "HADAMARD_FIRST2":
            if len(self.channels) < 2:
                raise ValueError("HADAMARD_FIRST2 needs at least two channels")
        elif kind == "CHANNELWISE":
            ids = plan.get("ids")
            if not isinstance(ids, (list, tuple)) or len(ids) != len(self.channels):
                raise ValueError("CHANNELWISE must be exhaustive and non-repeating")
            for channel, reg_id in zip(self.channels, ids):
                if str(reg_id) not in legal_ids(channel):
                    raise ValueError(
                        f"registry id {reg_id!r} is illegal for channel {channel!r}")
        else:
            raise ValueError(f"unknown unravelling plan kind {kind!r}")
        self.operators(plan)  # builds + verifies the generator

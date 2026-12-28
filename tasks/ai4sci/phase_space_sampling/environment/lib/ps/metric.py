"""FIXED - unweighting efficiency, the task metric.

Definition (PRL 137, 091902 (2026); arXiv:2506.18987):

    eps := <w> / w_max

with w_max the "effective maximum" w_max,eff, the smallest value such that the
events above it contribute at most a fraction delta of the integral:

    sum_{w_i > w_max_eff} (w_i - w_max_eff) / sum_i w_i  <=  delta

delta = 0.001 gives eps_0.001, the scored quantity; eps_0.01 and the effective
sample size are reported as diagnostics. Given a weight array the result is
deterministic; the grader recomputes it from weights IT evaluated.

Non-finite weights are never silently dropped from the efficiency denominator:
if any weight is NaN or +/-Inf, ``unweighting_efficiency`` and
``effective_sample_size_fraction`` return ``nan`` (fail closed).
"""
from __future__ import annotations

import numpy as np

from .pepper_bridge import BLOCK


def block_standard_error(values: np.ndarray, *, finite_mean: float | None = None) -> float:
    """Empirical SE for ordered BLOCK-event clusters, interpreted as independent.

    Nonfinite entries stay in their original blocks and contribute zero to sums.
    By default use std(block_sums / BLOCK, ddof=1) / sqrt(B). With finite_mean=mu,
    use sqrt(K/(K-1) * sum((s_b-c_b*mu)**2)) / sum(c_b), where c_b counts finite
    entries and K counts nonempty blocks. All-finite inputs use the block-mean
    formula. Signed and zero entries are retained. Incomplete blocks, fewer than
    two statistical blocks or nonfinite SEs raise ValueError. Arbitrary
    cross-block dependence is not estimated.
    """
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1 or v.size % BLOCK:
        raise ValueError(f"standard error requires complete ordered {BLOCK}-event blocks")
    n_blocks = v.size // BLOCK
    if n_blocks < 2:
        raise ValueError("standard error requires at least two blocks")
    blocks = v.reshape(n_blocks, BLOCK)
    finite = np.isfinite(blocks)
    with np.errstate(over="ignore", invalid="ignore"):
        sums = np.where(finite, blocks, 0.0).sum(axis=1)
        if finite_mean is None or finite.all():
            se = float((sums / BLOCK).std(ddof=1) / np.sqrt(n_blocks))
        else:
            counts = finite.sum(axis=1)
            nonempty = counts > 0
            k = int(nonempty.sum())
            if k < 2:
                raise ValueError("standard error requires at least two nonempty blocks")
            residuals = sums[nonempty] - counts[nonempty] * finite_mean
            se = float(np.sqrt(k / (k - 1) * np.square(residuals).sum()) / counts.sum())
    if not np.isfinite(se) or (finite_mean is not None and not np.isfinite(finite_mean)):
        raise ValueError("block standard error is not finite")
    return se


def w_max_eff(weights: np.ndarray, delta: float = 1e-3) -> float:
    """Smallest w_max_eff whose overweight excess is <= delta of the integral.

    The excess S(c) = sum_{w>c}(w-c) is continuous, non-increasing and piecewise
    linear in c, so it is located exactly on the sorted weights and solved
    linearly inside the bracket.
    """
    w = np.asarray(weights, dtype=np.float64)
    w = w[np.isfinite(w) & (w > 0.0)]
    if w.size == 0:
        return float("nan")
    total = w.sum()
    if total <= 0.0:
        return float("nan")
    budget = delta * total
    ws = np.sort(w)[::-1]
    csum = np.cumsum(ws)
    k = np.arange(ws.size)
    S_at = np.empty(ws.size, dtype=np.float64)
    S_at[0] = 0.0
    S_at[1:] = csum[:-1] - k[1:] * ws[1:]
    if S_at[-1] <= budget:
        return float(ws[-1])
    idx = int(np.searchsorted(S_at, budget, side="right"))
    if idx == 0:
        return float(ws[0])
    c = (csum[idx - 1] - budget) / idx
    lo, hi = float(ws[idx]), float(ws[idx - 1])
    return float(min(max(c, lo), hi))


def unweighting_efficiency(weights: np.ndarray, delta: float = 1e-3) -> float:
    """eps_delta = <w> / w_max_eff over all trials (zero weights count as trials).

    Fails closed (returns ``nan``) if any weight is non-finite.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.size == 0 or not np.isfinite(w).all():
        return float("nan")
    wm = w_max_eff(w, delta)
    if not np.isfinite(wm) or wm <= 0.0:
        return float("nan")
    return float(w[w > 0].mean() * (w > 0).mean() / wm) if (w > 0).any() else 0.0


def effective_sample_size_fraction(weights: np.ndarray) -> float:
    """ESS / N = (sum w)^2 / (N sum w^2), a tail-sensitivity diagnostic.

    Returns ``nan`` if any weight is non-finite.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.size == 0:
        return 0.0
    if not np.isfinite(w).all():
        return float("nan")
    with np.errstate(over="ignore", invalid="ignore"):
        s2 = float((w * w).sum())
        s1 = float(w.sum())
        if not (np.isfinite(s1) and np.isfinite(s2)):
            return float("nan")
    return float(s1 ** 2 / (w.size * s2)) if s2 > 0 else 0.0


def summarize(weights: np.ndarray) -> dict:
    """Diagnostics retaining the integral's original event-count denominator.

    Its SE uses original BLOCK-event sums, interpreting blocks as independent.
    When any weight is non-finite, efficiency and ESS fail closed to ``nan``.
    """
    w = np.asarray(weights, dtype=np.float64)
    all_finite = bool(np.isfinite(w).all())
    finite = w if all_finite else w[np.isfinite(w)]
    pos = finite[finite > 0]
    wm = w_max_eff(w, 1e-3) if all_finite else float("nan")
    return {
        "eps_0001": unweighting_efficiency(w, 1e-3),
        "eps_001": unweighting_efficiency(w, 1e-2),
        "ess_frac": effective_sample_size_fraction(w),
        "n_trials": int(w.size),
        "nonzero_frac": float(pos.size / max(w.size, 1)),
        "integral": float(finite.sum() / max(w.size, 1)) if finite.size else 0.0,
        "integral_stderr": block_standard_error(w),
        "w_max_eff_0001": float(wm) if np.isfinite(wm) else 0.0,
        "overweight_frac_0001": float((pos > wm).mean()) if pos.size and np.isfinite(wm) else 0.0,
    }

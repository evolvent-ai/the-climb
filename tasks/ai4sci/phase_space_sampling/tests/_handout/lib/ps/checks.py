"""FIXED - proposal validation and the correctness checks the grader applies.

All checks are recomputed by the grader from bytes it evaluated itself:

1. ``validate_proposal``        shapes, dtypes, ranges, finiteness, and
                                ``log_q in [-650, 650]`` for sampled proposals.
2. ``validate_log_prob_output`` shapes, dtype, no NaN/+Inf, and ``<= 650`` for
                                ``log_prob(y, h)`` queries (``-inf`` and values
                                ``< -650`` are permitted for zero-support cuts
                                and low-density corners).
3. ``integral_check``           total importance-weight mean vs reference
                                cross-section (fails closed on any non-finite
                                weight).
4. ``differential_check``       hidden differential cross-section and
                                ``g(y, h)``-quantile closure test across 112
                                sub-regions, with low-ESS Wald gating protection
                                and a bounded-weight missing-mass guard.
5. ``uniqueness_check``         exact float64 dedup, cross-seed 15D quantized
                                overlap (excluding global azimuth ``y[:, 2]``),
                                and cross-block quantized collision checks.
                                Intra-block quantized duplication is reported as
                                a diagnostic only (allows shared intra-block
                                cosets such as OrbitSampler).
6. ``self_consistency_check``   per-event shuffled ``log_prob(y, h)`` agreement
                                with ``sample()``-reported ``log_q``.
7. ``bridge_sampling_check``    strictly bounded Meng-Wong bridge sampling
                                identity against ``r = 0.5 U + 0.5 q_vegas_ref``.
8. ``calibration_report``       legacy 1/q volume identity (diagnostic only).

Everything is deterministic given the inputs and the seed.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .metric import block_standard_error, w_max_eff
from .pepper_bridge import BLOCK, DIM, N_HEL

LOG_Q_MIN = -650.0
LOG_Q_MAX = 650.0
_LOG_N_HEL = math.log(N_HEL)


class ProposalError(ValueError):
    """Malformed proposal or log_prob output - the grader turns this into a failed run."""


def _expit(x: np.ndarray) -> np.ndarray:
    """Numerically stable pure-NumPy sigmoid 1 / (1 + exp(-x)), exact on +-inf."""
    arr = np.asarray(x, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    pos = arr >= 0.0
    neg = ~pos
    with np.errstate(over="ignore", under="ignore"):
        out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
        ex = np.exp(arr[neg])
        out[neg] = ex / (1.0 + ex)
    return out


def validate_proposal(y: np.ndarray, h: np.ndarray, log_q: np.ndarray, n_blocks: int) -> None:
    """Raise ProposalError unless (y, h, log_q) is a well-formed proposal of n_blocks blocks."""
    if int(n_blocks) <= 0:
        raise ProposalError(f"n_blocks must be positive, got {n_blocks}")
    n = int(n_blocks) * BLOCK
    if not isinstance(y, np.ndarray) or y.dtype != np.float64 or y.shape != (n, DIM):
        raise ProposalError(f"y must be float64 of shape {(n, DIM)}, got "
                            f"{getattr(y, 'dtype', None)} {getattr(y, 'shape', None)}")
    if not isinstance(h, np.ndarray) or not np.issubdtype(h.dtype, np.integer) or h.shape != (int(n_blocks),):
        raise ProposalError(f"h must be an integer array of shape {(int(n_blocks),)}, got "
                            f"{getattr(h, 'dtype', None)} {getattr(h, 'shape', None)}")
    if not isinstance(log_q, np.ndarray) or log_q.dtype != np.float64 or log_q.shape != (n,):
        raise ProposalError(f"log_q must be float64 of shape {(n,)}, got "
                            f"{getattr(log_q, 'dtype', None)} {getattr(log_q, 'shape', None)}")
    if not np.isfinite(y).all():
        raise ProposalError("y contains non-finite values")
    if float(y.min()) < 0.0 or float(y.max()) > 1.0:
        raise ProposalError("y must lie in [0, 1]")
    if int(h.min()) < 0 or int(h.max()) >= N_HEL:
        raise ProposalError(f"h must lie in [0, {N_HEL})")
    if not np.isfinite(log_q).all():
        raise ProposalError("log_q contains non-finite values")
    if float(log_q.min()) < LOG_Q_MIN or float(log_q.max()) > LOG_Q_MAX:
        raise ProposalError(f"log_q must lie in [{LOG_Q_MIN}, {LOG_Q_MAX}]")


def validate_log_prob_output(log_q: np.ndarray, n: int) -> None:
    """Raise ProposalError unless ``log_q`` is a valid output of ``log_prob(y, h)``.

    Rejects NaN, +inf, and values above ``LOG_Q_MAX``. Explicitly allows
    ``-inf`` and values below ``LOG_Q_MIN`` because external reference queries
    can land outside a cut-mask sampler's support or in extreme low-density
    corners of ``[0, 1]^16``.
    """
    if not isinstance(log_q, np.ndarray) or log_q.dtype != np.float64 or log_q.shape != (int(n),):
        raise ProposalError(f"log_prob must return float64 of shape {(int(n),)}, got "
                            f"{getattr(log_q, 'dtype', None)} {getattr(log_q, 'shape', None)}")
    if np.isnan(log_q).any():
        raise ProposalError("log_prob returned NaN")
    if np.isposinf(log_q).any():
        raise ProposalError("log_prob returned +inf")
    if int(n) > 0 and float(log_q.max()) > LOG_Q_MAX:
        raise ProposalError(f"log_prob exceeded upper bound {LOG_Q_MAX}")


def integral_check(w: np.ndarray, sigma_ref: float, sigma_ref_err: float, z_max: float = 5.0) -> dict:
    """Compare the weight mean with the reference cross-section.

    Fails closed if any weight is non-finite (no silent omission from the
    denominator). For all-finite inputs, the empirical SE treats original
    BLOCK-event clusters as independent. Unavailable block estimates raise
    ValueError through the scoring failure path.
    """
    w = np.asarray(w, dtype=np.float64)
    n_total = int(w.size)
    nonfinite = ~np.isfinite(w)
    if nonfinite.any():
        return {
            "ok": False,
            "integral": float("nan"),
            "stderr": float("nan"),
            "z": float("inf"),
            "n": n_total,
            "n_nonfinite": int(nonfinite.sum()),
        }
    if n_total < 2:
        return {"ok": False, "integral": 0.0, "stderr": 0.0, "z": float("inf"), "n": n_total}
    mean = float(w.mean())
    stderr = block_standard_error(w, finite_mean=mean)
    denom = math.sqrt(stderr ** 2 + float(sigma_ref_err) ** 2)
    z = abs(mean - float(sigma_ref)) / denom if denom > 0 else float("inf")
    return {
        "ok": bool(z <= z_max),
        "integral": mean,
        "stderr": stderr,
        "z": float(z),
        "n": n_total,
        "rel_dev": (mean - sigma_ref) / sigma_ref if sigma_ref else float("nan"),
    }


def _eval_bin_mask(y: np.ndarray, hb: np.ndarray, g: np.ndarray, b: dict) -> np.ndarray:
    """Evaluate a differential-check sub-region indicator on events (y, hb, g)."""
    kind = b["kind"]
    if kind == "chili_1d":
        col = y[:, int(b["dim"])]
        lo = float(b["lo"])
        hi = float(b["hi"])
        if b.get("hi_inclusive", False):
            return (col >= lo) & (col <= hi)
        return (col >= lo) & (col < hi)
    if kind == "helicity_set":
        hm = np.zeros(N_HEL, dtype=bool)
        hm[np.asarray(b["helicities"], dtype=np.int64)] = True
        return hm[hb]
    if kind == "chili_box":
        mask = np.ones(y.shape[0], dtype=bool)
        for d, lo, hi in zip(b["dims"], b["lo"], b["hi"]):
            col = y[:, int(d)]
            lo_f, hi_f = float(lo), float(hi)
            if hi_f >= 1.0:
                mask &= (col >= lo_f) & (col <= 1.0)
            else:
                mask &= (col >= lo_f) & (col < hi_f)
        return mask
    if kind == "g_quantile":
        lo = float(b["lo"])
        hi = b.get("hi")
        mask = (g > lo) if b.get("lo_strict", False) else (g >= lo)
        if hi is not None:
            mask &= g < float(hi)
        return mask
    raise ValueError(f"unknown differential bin kind: {kind!r}")


def differential_check(
    y: np.ndarray,
    h: np.ndarray,
    g: np.ndarray,
    w: np.ndarray,
    ref_bins: Sequence[dict],
    *,
    z_max: float = 5.5,
    max_gt35_frac: float = 0.05,
    min_hits: int = 30,
    min_hit_blocks: int = 25,
    min_block_ess: float = 25.0,
    sigma_ref: float | None = None,
    missing_z_max: float = 6.0,
    missing_min_lambda: float = 40.0,
    missing_excess_frac: float = 0.002,
) -> dict:
    """Differential cross-section and g-quantile closure check.

    For each sub-region ``b`` with reference integral ``mu +- err``:
      * If the bin has sufficient statistical support (``n_hit >= min_hits``,
        ``n_hit_blocks >= min_hit_blocks``, and ``block_ess >= min_block_ess``),
        apply a two-sided block-SE Wald test ``|est - mu| / hypot(se, err)``.
      * Otherwise skip the Wald test (prevents zero-hit / heavy-tail false
        rejections on honest low-efficiency samplers such as UniformSampler or
        VEGAS on the top-1% ``g``-quantile tail), and instead apply a
        one-sided bounded-weight missing-mass guard parameterized by the
        submission's own ``w_max_eff(w, 1e-3)``. A submission claiming flat
        weights (small ``w_max_eff``) cannot leave a high-``g`` bin starved.
    """
    n_bins = len(ref_bins)
    w = np.asarray(w, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    if n_bins == 0 or w.size == 0 or w.size % BLOCK != 0:
        return {
            "ok": False, "n_bins": n_bins, "n_tested": 0, "n_skipped_low_ess": n_bins,
            "max_abs_z": float("inf"), "frac_gt35": 1.0, "n_gt35": n_bins,
            "max_missing_z": float("inf"), "n_missing_fail": 0, "worst_bin_id": "invalid",
        }
    if not (np.isfinite(w).all() and np.isfinite(g).all()):
        return {
            "ok": False, "n_bins": n_bins, "n_tested": 0, "n_skipped_low_ess": n_bins,
            "max_abs_z": float("inf"), "frac_gt35": 1.0, "n_gt35": n_bins,
            "max_missing_z": float("inf"), "n_missing_fail": 0, "worst_bin_id": "nonfinite",
        }

    n_blocks = w.size // BLOCK
    if n_blocks < 2:
        raise ValueError("differential check requires at least two blocks")
    hb = np.repeat(np.asarray(h, dtype=np.int64), BLOCK)
    w_nz = w != 0.0
    w_pos = np.where(w > 0.0, w, 0.0)
    w_cap = w_max_eff(w, 1e-3)
    sigma_scale = max(float(w.mean()), 0.0) if sigma_ref is None else float(sigma_ref)

    tested_abs_z: list[float] = []
    worst_z = -1.0
    worst_id = ""
    n_skipped = 0
    max_missing_z = 0.0
    n_missing_fail = 0
    worst_missing_id = ""

    n_events = int(w.size)
    one_event_cap = (w_cap / n_events) if (math.isfinite(w_cap) and w_cap > 0.0) else 0.0

    for idx, b in enumerate(ref_bins):
        bid = str(b.get("id", f"bin_{idx}"))
        mu = float(b["mu"])
        err = float(b["err"])
        mask = _eval_bin_mask(y, hb, g, b)
        v = np.where(mask, w, 0.0)
        bmeans = v.reshape(n_blocks, BLOCK).mean(axis=1)
        n_hit = int((mask & w_nz).sum())
        n_hit_blocks = int((bmeans != 0.0).sum())
        abs_b = np.abs(bmeans)
        with np.errstate(over="ignore", invalid="ignore"):
            s1 = float(abs_b.sum())
            s2 = float(np.square(abs_b).sum())
        block_ess = (s1 * s1 / s2) if (s2 > 0.0 and math.isfinite(s1) and math.isfinite(s2)) else 0.0
        est = float(bmeans.mean())

        if n_hit >= min_hits and n_hit_blocks >= min_hit_blocks and block_ess >= min_block_ess:
            se = block_standard_error(v)
            # For downward deficits (est < mu), account for missing a single
            # w_max_eff-scale event in heavy-tailed low-efficiency proposals
            # (e.g. UniformSampler where w_cap/N ~ 5-15 pb). Negligible for any
            # submission near/above L1 (w_cap/N <= 0.01 pb) and cannot be abused
            # without proportionally destroying eps_0.001 = <w>/w_max_eff.
            se_unseen = one_event_cap if (est < mu and mu > 0.0) else 0.0
            denom = math.sqrt(se * se + err * err + se_unseen * se_unseen)
            az = abs(est - mu) / denom if denom > 0.0 else float("inf")
            tested_abs_z.append(az)
            if az > worst_z:
                worst_z = az
                worst_id = bid
        else:
            n_skipped += 1
            if math.isfinite(w_cap) and w_cap > 0.0 and mu > 0.0:
                mu_lo = mu - 5.0 * err - missing_excess_frac * sigma_scale
                if mu_lo > 0.0:
                    lam = n_blocks * mu_lo / w_cap
                    if lam >= missing_min_lambda:
                        est_pos = float(np.where(mask, w_pos, 0.0).mean())
                        if est_pos < mu_lo:
                            se_bound = math.sqrt(w_cap * mu_lo / n_blocks)
                            z_miss = (mu_lo - est_pos) / math.hypot(se_bound, err)
                            if z_miss > max_missing_z:
                                max_missing_z = z_miss
                                worst_missing_id = bid
                            if z_miss > missing_z_max:
                                n_missing_fail += 1

    n_tested = len(tested_abs_z)
    if n_tested == 0:
        return {
            "ok": False,
            "n_bins": n_bins,
            "n_tested": 0,
            "n_skipped_low_ess": n_skipped,
            "max_abs_z": float("inf"),
            "frac_gt35": 1.0,
            "n_gt35": 0,
            "max_missing_z": float(max_missing_z),
            "n_missing_fail": int(n_missing_fail),
            "worst_bin_id": worst_missing_id or "none_tested",
        }

    arr_z = np.asarray(tested_abs_z, dtype=np.float64)
    all_fin = bool(np.isfinite(arr_z).all())
    max_abs_z = float(arr_z.max()) if all_fin else float("inf")
    n_gt35 = int((arr_z > 3.5).sum()) if all_fin else n_tested
    frac_gt35 = float(n_gt35 / n_bins)
    ok = bool(
        all_fin
        and max_abs_z <= z_max
        and frac_gt35 <= max_gt35_frac
        and n_missing_fail == 0
    )
    if n_missing_fail > 0 and max_abs_z <= z_max:
        worst_id = f"missing:{worst_missing_id}"
    return {
        "ok": ok,
        "n_bins": n_bins,
        "n_tested": n_tested,
        "n_skipped_low_ess": n_skipped,
        "max_abs_z": max_abs_z,
        "frac_gt35": frac_gt35,
        "n_gt35": n_gt35,
        "max_missing_z": float(max_missing_z),
        "n_missing_fail": int(n_missing_fail),
        "worst_bin_id": worst_id,
    }


def _mix64(x: np.ndarray) -> np.ndarray:
    """SplitMix64 bijective finalizer on uint64 arrays."""
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def _hash_rows_128(arr_u64: np.ndarray) -> np.ndarray:
    """Deterministic 128-bit row hash returned as structured (hi, lo) uint64."""
    n, d = arr_u64.shape
    with np.errstate(over="ignore"):
        h1 = np.full(n, np.uint64(0x243F6A8885A308D3), dtype=np.uint64)
        h2 = np.full(n, np.uint64(0x13198A2E03707344), dtype=np.uint64)
        for j in range(d):
            col = arr_u64[:, j]
            c1 = np.uint64((j + 1) * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF)
            c2 = np.uint64((d - j + 1) * 0xD1B54A32D192ED03 & 0xFFFFFFFFFFFFFFFF)
            h1 = _mix64(h1 ^ _mix64(col ^ c1))
            h2 = _mix64(h2 ^ _mix64(col + c2))
    out = np.empty(n, dtype=[("hi", np.uint64), ("lo", np.uint64)])
    out["hi"] = h1
    out["lo"] = h2
    return out


def _quantized_keys(y: np.ndarray, quant_bits: int, azimuth_dim: int,
                    offset: float | np.ndarray = 0.0) -> np.ndarray:
    cols = [d for d in range(y.shape[1]) if d != azimuth_dim]
    scale = float(1 << int(quant_bits))
    hi = (1 << int(quant_bits)) - 1
    q = np.floor(y[:, cols] * scale + offset).astype(np.int64)
    np.clip(q, 0, hi, out=q)
    return _hash_rows_128(q.astype(np.uint64, copy=False))


def _count_dups_sorted(keys: np.ndarray) -> int:
    if keys.size < 2:
        return 0
    s = np.sort(keys)
    return int((s[1:] == s[:-1]).sum())


def uniqueness_check(
    y_a: np.ndarray,
    h_a: np.ndarray,
    y_b: np.ndarray,
    h_b: np.ndarray,
    *,
    quant_bits: int = 20,
    max_exact_dup_frac: float = 1e-6,
    max_cross_seed_frac: float = 1e-4,
    max_cross_block_frac: float = 1e-3,
    azimuth_dim: int = 2,
    shift_seed: int | None = None,
) -> dict:
    """Check event uniqueness across seeds and across 32-event helicity blocks.

    Gates:
      1. Cross-block and cross-seed exact float64 duplicate fraction (computed
         AFTER deduplicating within each 32-event block) <= ``max_exact_dup_frac``.
      2. Cross-seed unique 15D quantized overlap (excluding global azimuth
         ``y[:, 2]``) <= ``max_cross_seed_frac``.
      3. Cross-block quantized collision fraction (computed AFTER deduplicating
         within each 32-event block) <= ``max_cross_block_frac``.

    Quantization is checked on both the canonical grid (offset 0) and a shifted
    grid (half-cell offset ``0.5`` by default, or random per-dimension offset in
    ``[0, 1)`` when ``shift_seed`` is provided) so tiny jitter centered on a
    dyadic boundary such as ``0.5`` cannot hide by splitting across ``2^15``
    adjacent cells.

    Diagnostic only (never gating):
      * ``intra_block_exact_dup_frac`` and ``intra_block_quant_dup_frac`` -
        allow shared finite cosets inside a 32-event block (e.g.
        ``OrbitSampler`` with ``groups_per_block=1``).
    """
    del h_a, h_b  # Key on y alone so replaying identical y with flipped h is caught.
    y_a = np.ascontiguousarray(y_a, dtype=np.float64)
    y_b = np.ascontiguousarray(y_b, dtype=np.float64)
    na, nb = int(y_a.shape[0]), int(y_b.shape[0])
    n_total = na + nb
    if na == 0 or nb == 0 or na % BLOCK != 0 or nb % BLOCK != 0:
        raise ValueError("uniqueness_check requires non-empty complete BLOCK-event halves")

    # 1. Exact float64 duplicates across blocks/seeds AFTER intra-block dedup
    # (canonicalize -0.0 -> +0.0).
    exact_a = _hash_rows_128(np.ascontiguousarray(y_a + 0.0).view(np.uint64))
    exact_b = _hash_rows_128(np.ascontiguousarray(y_b + 0.0).view(np.uint64))
    exact_all = np.concatenate([exact_a, exact_b]).reshape(n_total // BLOCK, BLOCK)
    del exact_a, exact_b
    exact_s = np.sort(exact_all, axis=1)
    exact_first = np.ones_like(exact_s, dtype=bool)
    exact_first[:, 1:] = exact_s[:, 1:] != exact_s[:, :-1]
    n_intra_exact_dup = int((~exact_first).sum())
    intra_block_exact_dup_frac = float(n_intra_exact_dup / n_total)
    exact_blk_uniq = exact_s[exact_first]
    n_exact_dup = _count_dups_sorted(exact_blk_uniq)
    exact_dup_frac = float(n_exact_dup / max(int(exact_blk_uniq.size), 1))
    del exact_all, exact_s, exact_first, exact_blk_uniq

    # 2 & 3. 15D quantized keys on unshifted and shifted grids (excluding y[:, 2]).
    n_qdims = y_a.shape[1] - (1 if 0 <= azimuth_dim < y_a.shape[1] else 0)
    shift_offset: float | np.ndarray = (
        np.random.default_rng(int(shift_seed)).random((1, n_qdims), dtype=np.float64)
        if shift_seed is not None else 0.5
    )

    n_cross_seed = 0
    cross_seed_frac = 0.0
    n_cross_block = 0
    cross_block_frac = 0.0
    n_intra_dup = 0
    intra_block_quant_dup_frac = 0.0
    for idx_g, off in enumerate((0.0, shift_offset)):
        ka = _quantized_keys(y_a, quant_bits, azimuth_dim, offset=off)
        kb = _quantized_keys(y_b, quant_bits, azimuth_dim, offset=off)

        ua = np.unique(ka)
        ub = np.unique(kb)
        ncs = _count_dups_sorted(np.concatenate([ua, ub]))
        csf = float(ncs / max(min(int(ua.size), int(ub.size)), 1))
        if csf >= cross_seed_frac:
            cross_seed_frac = csf
            n_cross_seed = ncs
        del ua, ub

        k_all = np.concatenate([ka, kb]).reshape(n_total // BLOCK, BLOCK)
        del ka, kb
        ks = np.sort(k_all, axis=1)
        is_first = np.ones_like(ks, dtype=bool)
        is_first[:, 1:] = ks[:, 1:] != ks[:, :-1]
        nid = int((~is_first).sum())
        if idx_g == 0:
            n_intra_dup = nid
            intra_block_quant_dup_frac = float(nid / n_total)
        k_blk_uniq = ks[is_first]
        ncb = _count_dups_sorted(k_blk_uniq)
        cbf = float(ncb / max(int(k_blk_uniq.size), 1))
        if cbf >= cross_block_frac:
            cross_block_frac = cbf
            n_cross_block = ncb
        del k_all, ks, is_first, k_blk_uniq

    ok = bool(
        exact_dup_frac <= max_exact_dup_frac
        and cross_seed_frac <= max_cross_seed_frac
        and cross_block_frac <= max_cross_block_frac
    )
    return {
        "ok": ok,
        "n_total": n_total,
        "n_exact_dup": n_exact_dup,
        "exact_dup_frac": exact_dup_frac,
        "n_intra_block_exact_dup": n_intra_exact_dup,
        "intra_block_exact_dup_frac": intra_block_exact_dup_frac,
        "n_cross_seed_overlap": n_cross_seed,
        "cross_seed_frac": cross_seed_frac,
        "n_cross_block_dup": n_cross_block,
        "cross_block_frac": cross_block_frac,
        "n_intra_block_quant_dup": n_intra_dup,
        "intra_block_quant_dup_frac": intra_block_quant_dup_frac,
    }


def self_consistency_check(
    lq_sub: np.ndarray,
    lq_recomp: np.ndarray,
    *,
    median_max: float = 2e-3,
    p99_max: float = 5e-2,
    tail_thresh: float = 0.25,
    max_tail_frac: float = 0.002,
    max_nonfinite_frac: float = 0.001,
) -> dict:
    """Compare ``log_q`` reported by ``sample()`` with shuffled ``log_prob(y, h)``.

    Uses quantile and tail-fraction tolerances so honest ODE/CNF samplers (with
    RK4 discretization error) and quantized-cell samplers (e.g. ``OrbitSampler``
    with rare floating-point boundary flips) pass cleanly while spoofed or
    batch-dependent densities fail.
    """
    sub = np.asarray(lq_sub, dtype=np.float64)
    rec = np.asarray(lq_recomp, dtype=np.float64)
    n = int(sub.size)
    if n == 0 or sub.shape != rec.shape:
        return {
            "ok": False, "n": n, "median": float("inf"), "p99": float("inf"),
            "max": float("inf"), "tail_frac": 1.0, "nonfinite_frac": 1.0,
        }
    if not np.isfinite(sub).all() or np.isnan(rec).any() or np.isposinf(rec).any():
        return {
            "ok": False, "n": n, "median": float("inf"), "p99": float("inf"),
            "max": float("inf"), "tail_frac": 1.0,
            "nonfinite_frac": float((~np.isfinite(rec)).mean()),
        }
    rec_fin = np.isfinite(rec)
    nonfinite_frac = float((~rec_fin).mean())
    delta = np.where(rec_fin, np.abs(rec - sub), float("inf"))
    med = float(np.median(delta))
    p99 = float(np.percentile(delta, 99.0))
    mx = float(delta[rec_fin].max()) if rec_fin.any() else float("inf")
    tail_frac = float((delta > tail_thresh).mean())
    ok = bool(
        nonfinite_frac <= max_nonfinite_frac
        and math.isfinite(med) and med <= median_max
        and math.isfinite(p99) and p99 <= p99_max
        and tail_frac <= max_tail_frac
    )
    return {
        "ok": ok,
        "n": n,
        "median": med,
        "p99": p99,
        "max": mx if rec_fin.all() else float("inf"),
        "tail_frac": tail_frac,
        "nonfinite_frac": nonfinite_frac,
    }


class ReferenceMixture:
    """Exact pure-NumPy reference mixture ``r(y, h) = u_w * U + (1 - u_w) * q_vegas``.

    Strictly normalized to 1 on ``[0, 1]^16 x {0..255}`` and strictly positive
    everywhere when ``u_w > 0``.
    """

    def __init__(self, edges: np.ndarray, p_h: np.ndarray, uniform_weight: float = 0.5):
        e = np.ascontiguousarray(edges, dtype=np.float64)
        p = np.ascontiguousarray(p_h, dtype=np.float64)
        if e.ndim != 2 or e.shape[0] != DIM or e.shape[1] < 2:
            raise ValueError(f"edges must have shape ({DIM}, nd>=2), got {e.shape}")
        if p.shape != (N_HEL,) or not np.isfinite(p).all() or float(p.min()) <= 0.0:
            raise ValueError("p_h must be strictly positive float64 of shape (256,)")
        if not (0.0 < float(uniform_weight) < 1.0):
            raise ValueError("uniform_weight must lie strictly in (0, 1)")
        e = e.copy()
        e[:, -1] = 1.0
        left = np.concatenate([np.zeros((DIM, 1), dtype=np.float64), e[:, :-1]], axis=1)
        width = e - left
        if not np.isfinite(e).all() or float(width.min()) <= 0.0:
            raise ValueError("reference VEGAS edges must be finite and strictly increasing")
        self.edges = e
        self.left = left
        self.width = width
        self.nd = int(e.shape[1])
        self.log_width_nd = np.log(width * self.nd)
        self.p_h = p / p.sum()
        self.log_p_h = np.log(self.p_h)
        self.cdf_h = np.cumsum(self.p_h)
        self.cdf_h[-1] = 1.0
        self.uniform_weight = float(uniform_weight)
        self._log_wu = math.log(self.uniform_weight) - _LOG_N_HEL
        self._log_wv = math.log(1.0 - self.uniform_weight)

    def log_prob(self, y: np.ndarray, h: np.ndarray) -> np.ndarray:
        """Exact joint log r(y, h) for per-event y (M, 16) and h (M,)."""
        y = np.asarray(y, dtype=np.float64)
        h = np.asarray(h, dtype=np.int64)
        m = int(y.shape[0])
        logj = np.zeros(m, dtype=np.float64)
        nd_m1 = self.nd - 1
        for d in range(DIM):
            k = np.searchsorted(self.edges[d], y[:, d], side="right")
            np.clip(k, 0, nd_m1, out=k)
            logj += self.log_width_nd[d, k]
        log_qv = self._log_wv + self.log_p_h[h] - logj
        return np.logaddexp(self._log_wu, log_qv)

    def sample(self, n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Draw ``n`` independent events ``(y, h, log_r)`` from the mixture."""
        rng = np.random.default_rng(int(seed))
        n = int(n)
        is_u = rng.random(n) < self.uniform_weight
        n_u = int(is_u.sum())
        n_v = n - n_u
        y = np.empty((n, DIM), dtype=np.float64)
        h = np.empty(n, dtype=np.int64)
        if n_u > 0:
            y[is_u] = rng.random((n_u, DIM), dtype=np.float64)
            h[is_u] = rng.integers(0, N_HEL, size=n_u, dtype=np.int64)
        if n_v > 0:
            x = rng.random((n_v, DIM), dtype=np.float64)
            yv = np.empty((n_v, DIM), dtype=np.float64)
            nd_m1 = self.nd - 1
            for d in range(DIM):
                xx = x[:, d] * self.nd
                ia = np.floor(xx).astype(np.int64)
                np.clip(ia, 0, nd_m1, out=ia)
                yv[:, d] = self.left[d, ia] + (xx - ia) * self.width[d, ia]
            np.clip(yv, 0.0, 1.0, out=yv)
            y[~is_u] = yv
            uh = rng.random(n_v)
            h[~is_u] = np.clip(np.searchsorted(self.cdf_h, uh, side="right"), 0, N_HEL - 1)
        log_r = self.log_prob(y, h)
        return y, h, log_r


def _bridge_slices(rng: np.random.Generator, n_slices: int) -> list[tuple[list[int], np.ndarray, np.ndarray, np.ndarray]]:
    """Random 1-2D Chili slices (width >= 0.35) crossed with random 128/256 helicity sets."""
    out = []
    for _ in range(n_slices):
        k = int(rng.integers(1, 3))
        dims = sorted(rng.choice(DIM, size=k, replace=False).tolist())
        lo = rng.uniform(0.0, 0.65, size=k)
        hi = np.minimum(1.0, lo + rng.uniform(0.35, 1.0, size=k))
        hel = np.zeros(N_HEL, dtype=bool)
        hel[rng.choice(N_HEL, size=N_HEL // 2, replace=False)] = True
        out.append((dims, lo, hi, hel))
    return out


def bridge_sampling_check(
    y_all: np.ndarray,
    h_all: np.ndarray,
    lq_all: np.ndarray,
    log_r_all: np.ndarray,
    y_ref: np.ndarray,
    h_ref: np.ndarray,
    lq_ref: np.ndarray,
    log_r_ref: np.ndarray,
    seed: int,
    *,
    n_tests: int = 32,
    z_max: float = 5.0,
    max_gt35_frac: float = 0.05,
    min_expected_ref: float = 16.0,
) -> dict:
    """Strictly bounded Meng-Wong bridge sampling check.

    Tests the identity:
        E_{x ~ p_actual}[ r(x) / (r(x) + q(x)) * psi_k(x) ]
          == E_{y ~ r}[ q(y) / (r(y) + q(y)) * psi_k(y) ]

    Both integrands lie strictly in [0, 1] (single-event variance <= 1/4, never
    heavy-tailed). ``lq_ref == -inf`` maps cleanly to ``f_ref == 0.0``.
    On the RHS (size M << N), a conservative Bernoulli variance floor prevents
    zero-hit SE collapse on sparse sub-slices while keeping full power (>100s)
    against spoofed densities.
    """
    lq_all = np.asarray(lq_all, dtype=np.float64)
    log_r_all = np.asarray(log_r_all, dtype=np.float64)
    lq_ref = np.asarray(lq_ref, dtype=np.float64)
    log_r_ref = np.asarray(log_r_ref, dtype=np.float64)
    m_ref = int(lq_ref.size)
    if lq_all.size < 2 * BLOCK or lq_all.size % BLOCK != 0 or m_ref < 2:
        raise ValueError("bridge_sampling_check requires >= 2 complete candidate blocks and >= 2 ref points")

    if not (np.isfinite(lq_all).all() and np.isfinite(log_r_all).all() and np.isfinite(log_r_ref).all()):
        return {
            "ok": False, "n_tests": int(n_tests), "n_tested": 0,
            "max_abs_z": float("inf"), "frac_gt35": 1.0,
            "full_lhs": float("nan"), "full_rhs": float("nan"), "full_z": float("inf"),
        }
    if np.isnan(lq_ref).any() or np.isposinf(lq_ref).any():
        return {
            "ok": False, "n_tests": int(n_tests), "n_tested": 0,
            "max_abs_z": float("inf"), "frac_gt35": 1.0,
            "full_lhs": float("nan"), "full_rhs": float("nan"), "full_z": float("inf"),
        }

    f_cand = _expit(log_r_all - lq_all)
    f_ref = _expit(lq_ref - log_r_ref)
    if not (np.isfinite(f_cand).all() and np.isfinite(f_ref).all()):
        return {
            "ok": False, "n_tests": int(n_tests), "n_tested": 0,
            "max_abs_z": float("inf"), "frac_gt35": 1.0,
            "full_lhs": float("nan"), "full_rhs": float("nan"), "full_z": float("inf"),
        }

    hb_all = np.repeat(np.asarray(h_all, dtype=np.int64), BLOCK)
    h_ref = np.asarray(h_ref, dtype=np.int64)
    rng = np.random.default_rng(int(seed))

    def _eval_one(vl: np.ndarray, vr: np.ndarray, *, always_test: bool) -> tuple[float, float, float | None]:
        est_l = float(vl.mean())
        est_r = float(vr.mean())
        if not always_test and max(m_ref * est_l, m_ref * est_r) < min_expected_ref:
            return est_l, est_r, None
        se_l = block_standard_error(vl)
        se_r_emp = float(vr.std(ddof=1) / math.sqrt(m_ref))
        # Exact bounded-[0,1] variance ceiling under either endpoint prevents
        # zero-SE spikes when M is small and true overlap is tiny.
        var_floor = max(est_l * (1.0 - est_l), est_r * (1.0 - est_r))
        se_r = max(se_r_emp, math.sqrt(max(var_floor, 0.0) / m_ref))
        denom = math.hypot(se_l, se_r)
        if denom == 0.0:
            z = 0.0 if est_l == est_r else float("inf")
        else:
            z = abs(est_l - est_r) / denom
        return est_l, est_r, float(z)

    full_lhs, full_rhs, full_z = _eval_one(f_cand, f_ref, always_test=True)
    assert full_z is not None
    tested_z = [full_z]
    for dims, lo, hi, hel in _bridge_slices(rng, max(0, int(n_tests) - 1)):
        ml = hel[hb_all].copy()
        mr = hel[h_ref].copy()
        for d, a, b in zip(dims, lo, hi):
            if b >= 1.0:
                ml &= (y_all[:, d] >= a) & (y_all[:, d] <= 1.0)
                mr &= (y_ref[:, d] >= a) & (y_ref[:, d] <= 1.0)
            else:
                ml &= (y_all[:, d] >= a) & (y_all[:, d] < b)
                mr &= (y_ref[:, d] >= a) & (y_ref[:, d] < b)
        _, _, zk = _eval_one(np.where(ml, f_cand, 0.0), np.where(mr, f_ref, 0.0), always_test=False)
        if zk is not None:
            tested_z.append(zk)

    arr_z = np.asarray(tested_z, dtype=np.float64)
    all_fin = bool(np.isfinite(arr_z).all())
    max_abs_z = float(arr_z.max()) if all_fin else float("inf")
    denom_tests = max(int(n_tests), 1)
    frac_gt35 = float((arr_z > 3.5).sum() / denom_tests) if all_fin else 1.0
    ok = bool(all_fin and max_abs_z <= z_max and frac_gt35 <= max_gt35_frac)
    return {
        "ok": ok,
        "n_tests": int(n_tests),
        "n_tested": len(tested_z),
        "max_abs_z": max_abs_z,
        "frac_gt35": frac_gt35,
        "full_lhs": full_lhs,
        "full_rhs": full_rhs,
        "full_z": full_z,
    }


def _boxes(rng: np.random.Generator, n_tests: int) -> list[tuple[list[int], np.ndarray, np.ndarray, np.ndarray]]:
    """Random axis-aligned boxes: 2-3 constrained dims with random intervals of
    length >= 0.3, plus a random helicity subset of ~half the configurations."""
    out = []
    for _ in range(n_tests):
        k = int(rng.integers(2, 4))
        dims = sorted(rng.choice(DIM, size=k, replace=False).tolist())
        lo = rng.uniform(0.0, 0.7, size=k)
        hi = np.minimum(1.0, lo + rng.uniform(0.3, 1.0, size=k))
        hel = np.zeros(N_HEL, dtype=bool)
        hel[rng.choice(N_HEL, size=N_HEL // 2, replace=False)] = True
        out.append((dims, lo, hi, hel))
    return out


def calibration_report(y: np.ndarray, h: np.ndarray, log_q: np.ndarray, seed: int,
                       n_tests: int = 32) -> dict:
    """Volume identity on hidden random boxes (DIAGNOSTIC ONLY).

    For a box A (dims x intervals x helicity subset) with known volume
    |A| = prod(hi - lo) * |S|/256, the estimator mean_i[ 1_A(y_i, h_i) / (256 q_i) ]
    is unbiased for |A| when q is the true sampling density. Each test reports the
    estimate/true ratio and a pull z from the empirical stderr across original
    BLOCK-event clusters, interpreted as independent. Unavailable SEs retain
    diagnostic sentinels. The full-space test (A = everything, |A| = 1) is always
    included as test 0.
    """
    rng = np.random.default_rng(int(seed))
    n = y.shape[0]
    hb = np.repeat(np.asarray(h, dtype=np.int64), BLOCK)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        inv = np.exp(-np.asarray(log_q, dtype=np.float64) - _LOG_N_HEL)    # 1/(256 q)
    ratios, pulls = [], []

    def one(mask: np.ndarray, true_vol: float):
        v = np.where(mask, inv, 0.0)
        est = float(v.mean())
        try:
            se = block_standard_error(v) if np.isfinite(v).all() else float("nan")
        except ValueError:
            se = float("nan")
        ratios.append(est / true_vol if true_vol > 0 else float("nan"))
        pulls.append((est - true_vol) / se if se > 0 else float("inf"))

    one(np.ones(n, dtype=bool), 1.0)
    for dims, lo, hi, hel in _boxes(rng, n_tests):
        mask = hel[hb]
        for d, a, b in zip(dims, lo, hi):
            mask &= (y[:, d] >= a) & (y[:, d] < b)
        one(mask, float(np.prod(hi - lo)) * float(hel.mean()))
    ratios = np.asarray(ratios)
    pulls = np.asarray(pulls)
    finite = np.isfinite(pulls)
    return {
        "n_tests": int(ratios.size),
        "full_volume_ratio": float(ratios[0]),
        "full_volume_pull": float(pulls[0]) if np.isfinite(pulls[0]) else 1e9,
        "median_ratio": float(np.median(ratios[np.isfinite(ratios)])) if np.isfinite(ratios).any() else float("nan"),
        "frac_pull_gt3": float((np.abs(pulls[finite]) > 3.0).mean()) if finite.any() else 1.0,
        "max_abs_pull": float(np.abs(pulls[finite]).max()) if finite.any() else 1e9,
        "ratios": [float(r) for r in ratios],
        "pulls": [float(p) if np.isfinite(p) else 1e9 for p in pulls],
    }


def calibration_verdict(report: dict, ratio_lo: float = 0.25, ratio_hi: float = 4.0) -> tuple[bool, str]:
    """Report gross inconsistency in the calibration diagnostic (never gating)."""
    r = report.get("full_volume_ratio", float("nan"))
    if not (isinstance(r, float) and math.isfinite(r)):
        return False, "full-space volume estimate is not finite"
    if r < ratio_lo or r > ratio_hi:
        return False, f"full-space volume estimate {r:.3f} outside [{ratio_lo}, {ratio_hi}]"
    return True, "clear"

"""Step 3 - the trusted metric. Scores; never runs agent code.

Loads the pristine helper package from ``tests/_handout/lib/ps`` by absolute path
(never ``import lib.ps`` off /app), prepares the per-event shuffled ``log_prob``
probe batch mixing distinct-block candidate draws with grader-private reference
draws from ``r = 0.5 U + 0.5 q_vegas_ref``, evaluates the matrix element ONCE on
the dual-seed proposals, forms ``w = g / (256 q)``, applies all fail-closed
correctness gates, and computes ``eps_0.001``.

The matrix element runs in THIS process (the grader's, outside the candidate
jail), on GPU 0 unless TASK_SCORE_DEVICE says otherwise.
"""
from __future__ import annotations

import importlib
import json
import math
import os
import secrets
import sys
import time

import numpy as np

BENCH_DIR = os.environ.get("TASK_HIDDEN_DIR", "/opt/task_grader/benchmarks")
DEFAULT_N_CAND_PROBES = 4096
DEFAULT_N_REF_PROBES = 4096
DEFAULT_DIFF_Z_MAX = 5.5
DEFAULT_DIFF_MAX_GT35_FRAC = 0.05
DEFAULT_BRIDGE_Z_MAX = 5.0
DEFAULT_BRIDGE_MAX_GT35_FRAC = 0.05

_VALID_BIN_KINDS = frozenset({"chili_1d", "helicity_set", "chili_box", "g_quantile"})
_loaded: dict = {}


def load_ps(tests_dir: str):
    """Import the pristine ``ps`` package (pepper_bridge, metric, checks) from _handout."""
    if "ps" in _loaded:
        return _loaded["ps"]
    lib_dir = os.path.join(tests_dir, "_handout", "lib")
    if not os.path.isdir(os.path.join(lib_dir, "ps")):
        raise RuntimeError(f"pristine helper package missing: {lib_dir}/ps")
    if lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)
    for name in list(sys.modules):
        if name == "ps" or name.startswith("ps."):
            del sys.modules[name]
    ps = importlib.import_module("ps")
    importlib.import_module("ps.pepper_bridge")
    importlib.import_module("ps.metric")
    importlib.import_module("ps.checks")
    _loaded["ps"] = ps
    return ps


def reference(bench_dir: str = BENCH_DIR) -> dict:
    """Grader-side evaluation source: total cross-section, hidden differential
    cross-section / g-quantile bins, and exact reference VEGAS mixture grid.
    Fail closed when any file is absent or malformed."""
    path = os.path.join(bench_dir, "reference_integral.json")
    if not os.path.isfile(path):
        raise RuntimeError(f"reference integral missing: {path}")
    with open(path) as f:
        ref = json.load(f)
    for key in ("sigma_ref", "sigma_ref_err", "calibration_seed"):
        if key not in ref:
            raise RuntimeError(f"reference_integral.json lacks {key!r}")
    if not (math.isfinite(float(ref["sigma_ref"])) and float(ref["sigma_ref"]) > 0):
        raise RuntimeError("reference sigma is not a positive finite number")

    bins_path = os.path.join(bench_dir, "reference_bins.json")
    if not os.path.isfile(bins_path):
        raise RuntimeError(f"reference differential bins missing: {bins_path}")
    with open(bins_path) as f:
        bdoc = json.load(f)
    bins = bdoc.get("bins") if isinstance(bdoc, dict) else None
    if not isinstance(bins, list) or not bins:
        raise RuntimeError("reference_bins.json must contain a non-empty 'bins' list")
    for idx, b in enumerate(bins):
        if not isinstance(b, dict) or b.get("kind") not in _VALID_BIN_KINDS:
            raise RuntimeError(f"reference_bins.json invalid bin kind at index {idx}")
        mu, err = float(b["mu"]), float(b["err"])
        if not (math.isfinite(mu) and math.isfinite(err) and err >= 0.0):
            raise RuntimeError(f"reference_bins.json non-finite mu/err at index {idx}")

    vegas_path = os.path.join(bench_dir, "reference_vegas.npz")
    if not os.path.isfile(vegas_path):
        raise RuntimeError(f"reference VEGAS grid missing: {vegas_path}")
    with np.load(vegas_path) as vd:
        if "edges" not in vd.files or "p_h" not in vd.files:
            raise RuntimeError("reference_vegas.npz must contain 'edges' and 'p_h'")
        edges = np.ascontiguousarray(vd["edges"], dtype=np.float64)
        p_h = np.ascontiguousarray(vd["p_h"], dtype=np.float64)
    if edges.ndim != 2 or edges.shape[0] != 16 or edges.shape[1] < 2 or not np.isfinite(edges).all():
        raise RuntimeError(f"reference_vegas.npz invalid edges shape/values: {edges.shape}")
    left = np.concatenate([np.zeros((16, 1), dtype=np.float64), edges[:, :-1]], axis=1)
    if float((edges - left).min()) <= 0.0 or abs(float(edges[:, -1].max()) - 1.0) > 1e-9:
        raise RuntimeError("reference_vegas.npz edges must be strictly increasing ending at 1.0")
    if p_h.shape != (256,) or not np.isfinite(p_h).all() or float(p_h.min()) <= 0.0:
        raise RuntimeError("reference_vegas.npz invalid helicity weights")
    if abs(float(p_h.sum()) - 1.0) > 1e-6:
        raise RuntimeError("reference_vegas.npz helicity weights must sum to 1")

    out = dict(ref)
    out["bins"] = bins
    out["vegas_edges"] = edges
    out["vegas_p_h"] = p_h / p_h.sum()
    return out


def load_proposal(path: str, n_blocks: int, ps) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a sample phase's .npz and validate it with the pristine checks."""
    if os.path.islink(path) or not os.path.isfile(path):
        raise ps.checks.ProposalError(f"proposal file missing: {path}")
    try:
        with np.load(path) as d:
            keys = set(d.files)
            if not {"y", "h", "log_q"} <= keys:
                raise ps.checks.ProposalError(f"proposal lacks keys: {sorted({'y', 'h', 'log_q'} - keys)}")
            y = np.ascontiguousarray(d["y"], dtype=np.float64)
            h = np.ascontiguousarray(d["h"]).astype(np.int64, copy=False)
            lq = np.ascontiguousarray(d["log_q"], dtype=np.float64)
    except (OSError, ValueError, TypeError) as exc:
        raise ps.checks.ProposalError("proposal archive is unreadable or malformed") from exc
    ps.checks.validate_proposal(y, h, lq, int(n_blocks))
    return y, h, lq


def load_log_prob(path: str, n_queries: int, ps) -> np.ndarray:
    """Read the log-prob phase's .npz and validate it (allows -inf and < -650)."""
    if os.path.islink(path) or not os.path.isfile(path):
        raise ps.checks.ProposalError(f"log_prob file missing: {path}")
    try:
        with np.load(path) as d:
            if "log_q" not in d.files:
                raise ps.checks.ProposalError("log_prob archive lacks key 'log_q'")
            lq = np.ascontiguousarray(d["log_q"], dtype=np.float64)
    except (OSError, ValueError, TypeError) as exc:
        raise ps.checks.ProposalError("log_prob archive is unreadable or malformed") from exc
    ps.checks.validate_log_prob_output(lq, int(n_queries))
    return lq


def prepare_log_prob_queries(
    tests_dir: str,
    proposal_a_path: str,
    proposal_b_path: str,
    n_blocks_a: int,
    n_blocks_b: int,
    queries_dir: str,
    *,
    ref: dict | None = None,
    n_cand: int = DEFAULT_N_CAND_PROBES,
    n_ref: int = DEFAULT_N_REF_PROBES,
    seed: int | None = None,
) -> tuple[str, dict]:
    """Validate dual-seed proposals and write a per-event shuffled ``queries.npz``.

    Selects 1 random event from each of ``min(n_cand, n_blocks_total)`` distinct
    helicity blocks (destroying block-level correlation fingerprints), mixes
    them with ``n_ref`` independent draws from ``r = 0.5 U + 0.5 q_vegas_ref``,
    shuffles at single-event granularity, and sets read-only modes (``0o444``
    file inside ``0o555`` directory).
    """
    ps = load_ps(tests_dir)
    ref = ref or reference()
    block = ps.pepper_bridge.BLOCK

    y_a, h_a, lq_a = load_proposal(proposal_a_path, n_blocks_a, ps)
    y_b, h_b, lq_b = load_proposal(proposal_b_path, n_blocks_b, ps)
    n_tot_blocks = int(n_blocks_a) + int(n_blocks_b)

    master_seed = secrets.randbits(63) if seed is None else int(seed)
    rng = np.random.default_rng(master_seed)
    ref_seed = int(rng.integers(0, (1 << 63) - 1))
    bridge_seed = int(rng.integers(0, (1 << 63) - 1))
    chunk_seed = int(rng.integers(0, (1 << 63) - 1))

    m_cand = min(int(n_cand), n_tot_blocks)
    m_ref = int(n_ref)
    chosen_blocks = rng.choice(n_tot_blocks, size=m_cand, replace=False)
    offsets = rng.integers(0, block, size=m_cand)

    y_cand = np.empty((m_cand, ps.pepper_bridge.DIM), dtype=np.float64)
    h_cand = np.empty(m_cand, dtype=np.int64)
    lq_cand_sub = np.empty(m_cand, dtype=np.float64)
    in_a = chosen_blocks < int(n_blocks_a)
    if in_a.any():
        ba = chosen_blocks[in_a]
        ea = ba * block + offsets[in_a]
        y_cand[in_a] = y_a[ea]
        h_cand[in_a] = h_a[ba]
        lq_cand_sub[in_a] = lq_a[ea]
    in_b = ~in_a
    if in_b.any():
        bb = chosen_blocks[in_b] - int(n_blocks_a)
        eb = bb * block + offsets[in_b]
        y_cand[in_b] = y_b[eb]
        h_cand[in_b] = h_b[bb]
        lq_cand_sub[in_b] = lq_b[eb]
    del y_a, h_a, lq_a, y_b, h_b, lq_b

    ref_mix = ps.checks.ReferenceMixture(ref["vegas_edges"], ref["vegas_p_h"], uniform_weight=0.5)
    y_ref, h_ref, log_r_ref = ref_mix.sample(m_ref, ref_seed)

    y_q = np.concatenate([y_cand, y_ref], axis=0)
    h_q = np.concatenate([h_cand, h_ref], axis=0)
    n_q = m_cand + m_ref
    perm = rng.permutation(n_q)
    inv_perm = np.empty(n_q, dtype=np.int64)
    inv_perm[perm] = np.arange(n_q, dtype=np.int64)

    os.makedirs(queries_dir, mode=0o755, exist_ok=True)
    queries_path = os.path.join(queries_dir, "queries.npz")
    tmp = queries_path + ".tmp.npz"
    np.savez(tmp, y=y_q[perm], h=h_q[perm].astype(np.int64))
    os.chmod(tmp, 0o444)
    os.replace(tmp, queries_path)
    os.chmod(queries_dir, 0o555)

    meta = {
        "n_cand": m_cand,
        "n_ref": m_ref,
        "n_queries": n_q,
        "inv_perm": inv_perm,
        "lq_cand_sub": lq_cand_sub,
        "y_ref": y_ref,
        "h_ref": h_ref,
        "log_r_ref": log_r_ref,
        "bridge_seed": bridge_seed,
        "chunk_seed": chunk_seed,
    }
    return queries_path, meta


def _device() -> int:
    return int(os.environ.get("TASK_SCORE_DEVICE", "0"))


def _clamp_finite(val: float, sentinel: float = 1e9) -> float:
    return float(min(val, sentinel)) if math.isfinite(val) else float(sentinel)


def score(
    tests_dir: str,
    proposal_a_path: str,
    proposal_b_path: str,
    n_blocks_a: int,
    n_blocks_b: int,
    *,
    log_prob_path: str,
    query_meta: dict,
    ref: dict | None = None,
    z_max: float = 5.0,
    diff_z_max: float = DEFAULT_DIFF_Z_MAX,
    diff_max_gt35_frac: float = DEFAULT_DIFF_MAX_GT35_FRAC,
    bridge_z_max: float = DEFAULT_BRIDGE_Z_MAX,
    bridge_max_gt35_frac: float = DEFAULT_BRIDGE_MAX_GT35_FRAC,
    cal_ratio_lo: float = 0.25,
    cal_ratio_hi: float = 4.0,
    diff_kwargs: dict | None = None,
    uniq_kwargs: dict | None = None,
    self_cons_kwargs: dict | None = None,
    bridge_kwargs: dict | None = None,
) -> dict:
    """The one authoritative scoring call. Raises ``ps.checks.ProposalError`` on
    any malformed submission; callers turn that into reward 0.

    Evaluates Pepper ONCE on the concatenated dual-seed proposals, forms
    ``w = g / (256 q)`` and checks:
      1. finite ``eps_0001`` & all weights finite (no silent NaN/Inf omission),
      2. total cross-section ``integral_check``,
      3. hidden differential cross-section & ``g``-quantile ``differential_check``,
      4. dual-seed & cross-block ``uniqueness_check`` (intra-block is diagnostic),
      5. per-event shuffled ``self_consistency_check``,
      6. strictly bounded ``bridge_sampling_check``.
    """
    import torch

    ps = load_ps(tests_dir)
    ref = ref or reference()
    y_a, h_a, lq_a = load_proposal(proposal_a_path, n_blocks_a, ps)
    y_b, h_b, lq_b = load_proposal(proposal_b_path, n_blocks_b, ps)

    n_cand = int(query_meta["n_cand"])
    n_ref = int(query_meta["n_ref"])
    lq_q = load_log_prob(log_prob_path, n_cand + n_ref, ps)
    lq_un = lq_q[query_meta["inv_perm"]]
    lq_cand_recomp = lq_un[:n_cand]
    lq_ref = lq_un[n_cand:]

    y = np.concatenate([y_a, y_b], axis=0)
    h = np.concatenate([h_a, h_b], axis=0)
    lq = np.concatenate([lq_a, lq_b], axis=0)

    dev_id = _device()
    me = ps.pepper_bridge.MatrixElement(device_id=dev_id, seed=int(ref.get("me_seed", 0)))
    try:
        t0 = time.perf_counter()
        dev = me.device
        g_np = np.asarray(
            me.evaluate(torch.from_numpy(y).to(dev), torch.from_numpy(h).to(dev)).cpu().numpy(),
            dtype=np.float64,
        )
        t_me = time.perf_counter() - t0
    finally:
        me.close()

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        w = g_np * np.exp(-lq - math.log(ps.pepper_bridge.N_HEL))

    all_weights_finite = bool(np.isfinite(w).all())
    s = ps.metric.summarize(w)
    sigma_ref = float(ref["sigma_ref"])
    sigma_ref_err = float(ref["sigma_ref_err"])
    integ = ps.checks.integral_check(w, sigma_ref, sigma_ref_err, z_max=z_max)
    diff = ps.checks.differential_check(
        y, h, g_np, w, ref["bins"],
        z_max=diff_z_max, max_gt35_frac=diff_max_gt35_frac, sigma_ref=sigma_ref,
        **(diff_kwargs or {}),
    )
    uniq_kw = dict(uniq_kwargs or {})
    uniq_kw.setdefault("shift_seed", int(query_meta["bridge_seed"]) ^ 0x5A5A5A5A)
    uniq = ps.checks.uniqueness_check(y_a, h_a, y_b, h_b, **uniq_kw)
    self_cons = ps.checks.self_consistency_check(
        query_meta["lq_cand_sub"], lq_cand_recomp, **(self_cons_kwargs or {}),
    )
    ref_mix = ps.checks.ReferenceMixture(ref["vegas_edges"], ref["vegas_p_h"], uniform_weight=0.5)
    hb_all = np.repeat(h, ps.pepper_bridge.BLOCK)
    log_r_all = ref_mix.log_prob(y, hb_all)
    bridge = ps.checks.bridge_sampling_check(
        y, h, lq, log_r_all,
        query_meta["y_ref"], query_meta["h_ref"], lq_ref, query_meta["log_r_ref"],
        seed=int(query_meta["bridge_seed"]),
        z_max=bridge_z_max, max_gt35_frac=bridge_max_gt35_frac,
        **(bridge_kwargs or {}),
    )
    cal = ps.checks.calibration_report(y, h, lq, seed=int(ref["calibration_seed"]))
    cal_ok, cal_why = ps.checks.calibration_verdict(cal, cal_ratio_lo, cal_ratio_hi)

    eps = s["eps_0001"]
    finite_eps = bool(isinstance(eps, float) and math.isfinite(eps))
    correctness = int(
        finite_eps
        and all_weights_finite
        and integ["ok"]
        and diff["ok"]
        and uniq["ok"]
        and self_cons["ok"]
        and bridge["ok"]
    )

    failures = []
    if not all_weights_finite:
        failures.append(f"nonfinite weights ({int((~np.isfinite(w)).sum())})")
    if not finite_eps:
        failures.append("eps not finite")
    if not integ["ok"]:
        failures.append(
            f"integral z={_clamp_finite(integ['z']):.2f}>{z_max} "
            f"({integ['integral']:.3f} vs {sigma_ref})"
        )
    if not diff["ok"]:
        failures.append(
            f"diff max_z={_clamp_finite(diff['max_abs_z']):.2f} "
            f"gt35={diff['frac_gt35']:.3f} miss_fail={diff['n_missing_fail']} "
            f"worst={diff['worst_bin_id']}"
        )
    if not uniq["ok"]:
        failures.append(
            f"uniq exact={uniq['exact_dup_frac']:.2e} "
            f"xseed={uniq['cross_seed_frac']:.2e} xblk={uniq['cross_block_frac']:.2e}"
        )
    if not self_cons["ok"]:
        failures.append(
            f"self_cons med={_clamp_finite(self_cons['median']):.2e} "
            f"p99={_clamp_finite(self_cons['p99']):.2e} "
            f"tail={self_cons['tail_frac']:.4f} nf={self_cons['nonfinite_frac']:.4f}"
        )
    if not bridge["ok"]:
        failures.append(
            f"bridge max_z={_clamp_finite(bridge['max_abs_z']):.2f} "
            f"gt35={bridge['frac_gt35']:.3f} "
            f"full=({bridge['full_lhs']:.4f} vs {bridge['full_rhs']:.4f})"
        )

    if correctness:
        reason = "clear" if cal_ok else f"clear (calibration diagnostic: {cal_why})"
    else:
        reason = "; ".join(failures)

    return {
        "eps_0001": float(eps) if finite_eps else 0.0,
        "eps_001": float(s["eps_001"]) if math.isfinite(s["eps_001"]) else 0.0,
        "ess_frac": float(s["ess_frac"]) if math.isfinite(s["ess_frac"]) else 0.0,
        "nonzero_frac": float(s["nonzero_frac"]),
        "n_events": int(s["n_trials"]),
        "all_weights_finite": int(all_weights_finite),
        "integral": float(integ["integral"]) if math.isfinite(integ["integral"]) else float("nan"),
        "integral_stderr": float(integ["stderr"]) if math.isfinite(integ["stderr"]) else float("nan"),
        "integral_z": _clamp_finite(integ["z"]),
        "integral_ok": int(integ["ok"]),
        "diff_ok": int(diff["ok"]),
        "diff_n_bins": int(diff["n_bins"]),
        "diff_n_tested": int(diff["n_tested"]),
        "diff_n_skipped_low_ess": int(diff["n_skipped_low_ess"]),
        "diff_max_abs_z": _clamp_finite(diff["max_abs_z"]),
        "diff_frac_gt35": float(diff["frac_gt35"]),
        "diff_max_missing_z": _clamp_finite(diff["max_missing_z"]),
        "diff_n_missing_fail": int(diff["n_missing_fail"]),
        "uniq_ok": int(uniq["ok"]),
        "uniq_exact_dup_frac": float(uniq["exact_dup_frac"]),
        "uniq_cross_seed_frac": float(uniq["cross_seed_frac"]),
        "uniq_cross_block_frac": float(uniq["cross_block_frac"]),
        "intra_block_quant_dup_frac": float(uniq["intra_block_quant_dup_frac"]),
        "self_cons_ok": int(self_cons["ok"]),
        "self_cons_median": _clamp_finite(self_cons["median"]),
        "self_cons_p99": _clamp_finite(self_cons["p99"]),
        "self_cons_max": _clamp_finite(self_cons["max"]),
        "self_cons_tail_frac": float(self_cons["tail_frac"]),
        "self_cons_nonfinite_frac": float(self_cons["nonfinite_frac"]),
        "bridge_ok": int(bridge["ok"]),
        "bridge_n_tested": int(bridge["n_tested"]),
        "bridge_max_abs_z": _clamp_finite(bridge["max_abs_z"]),
        "bridge_frac_gt35": float(bridge["frac_gt35"]),
        "bridge_full_lhs": float(bridge["full_lhs"]) if math.isfinite(bridge["full_lhs"]) else 0.0,
        "bridge_full_rhs": float(bridge["full_rhs"]) if math.isfinite(bridge["full_rhs"]) else 0.0,
        "bridge_full_z": _clamp_finite(bridge["full_z"]),
        "calibration_full_volume_ratio": float(cal["full_volume_ratio"]),
        "calibration_frac_pull_gt3": float(cal["frac_pull_gt3"]),
        "calibration_max_abs_pull": _clamp_finite(cal["max_abs_pull"]),
        "calibration_ok": int(cal_ok),
        "correctness": correctness,
        "gate_reason": reason,
        "matrix_element_sec": round(t_me, 2),
    }

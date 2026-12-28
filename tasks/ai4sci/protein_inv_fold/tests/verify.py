#!/usr/bin/env python3
"""Final verifier for protein_inv_fold (train_eval + train_reproduce).

Collect clean source, retrain within the 2-hour wall, design eight sequences per
hidden backbone within one shared 2-hour design wall, and recompute both pools:

    composite(pool) = (mean NSR + mean best-of-eight scTM) / 2
    scored = (composite(CATH 1,882) + composite(date split 1,000)) / 2

Both pools are mandatory, hash-pinned, and checked for memorisation. A failed
pool yields reward zero. The checkpoint left by the agent is used only by
loop_test; this verifier always trains a fresh one.

Higher is better. Signed L1-L3 values in tests/ladder/l*/meta.yaml use this
same two-pool scale, with absolute tie tolerance. L4 is the definitional bound
1.0. Only the submitted source is run; the reference ladder is precomputed.
reward.json holds the scalar reward; reward_detail.json holds its breakdown.

Env: APP_DIR, TESTS_DIR, LOG_DIR, TASK_HIDDEN_DIR, TASK_HIDDEN_DIR_OOD.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from operator import eq

sys.path.insert(0, os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"))
from metadata import load_metadata

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TESTS_DIR)

from pipeline import step_1_submission as submission  # noqa: E402
from pipeline import step_2_runner as runner          # noqa: E402
from pipeline import step_3_scorer as scorer          # noqa: E402

_FAIL_REWARD = {
    "reward": 0.0,
    "l1_clear": 0, "l2_clear": 0, "l3_clear": 0,
    "ladder_progress": 0.0, "horizon_index": 0.0,
    "correctness": 0, "refs_available": 0, "refs_monotonic": 0,
    "over_budget": 0, "frozen_ok": 0, "memorisation_flag": 0,
    "memo_nsr": 0.0, "memo_pair_id": 0.0, "memo_f0": 0.0,
    "memo_r": 0.0, "memo_h": 0.0, "memo_c": 0.0, "memo_chains": 0,
    "ood_memo_nsr": 0.0, "ood_memo_pair_id": 0.0, "ood_memo_f0": 0.0,
    "ood_memo_r": 0.0, "ood_memo_h": 0.0, "ood_memo_c": 0.0,
    "ood_memo_chains": 0,
    "nsr": 0.0, "sctm": 0.0, "composite": 0.0,
    "ood_measured": 0, "ood_nsr": 0.0, "ood_sctm": 0.0, "ood_composite": 0.0,
    "ood_n_chains": 0, "ood_design_wall_sec": 0.0, "ood_score_wall_sec": 0.0,
    "scored_composite": 0.0,
    "train_wall_sec": 0.0, "design_wall_sec": 0.0,
    "design_total_wall_sec": 0.0,
    "score_wall_sec": 0.0, "score_total_wall_sec": 0.0,
}


def _flat_finite(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, bool):
            out[k] = int(v)
        elif isinstance(v, int):
            out[k] = v
        elif isinstance(v, float) and math.isfinite(v):
            out[k] = v
    return out


def _atomic_json(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def _write_reward(log_dir: str, reward: dict) -> None:
    """reward.json carries ONLY the single canonical scalar (harbor's Mean metric
    needs exactly one key); the breakdown goes to reward_detail.json.

    The breakdown keeps BOTH pools intact - nsr/sctm/composite for the primary,
    ood_nsr/ood_sctm/ood_composite for the secondary, and scored_composite for
    the mean of the two that actually drove the ladder. Losing the per-pool
    split would make a two-pool score unauditable after the fact."""
    os.makedirs(log_dir, exist_ok=True)
    detail = _flat_finite(reward)
    _atomic_json(os.path.join(log_dir, "reward.json"),
                 {"reward": detail.get("reward", 0.0)})
    _atomic_json(os.path.join(log_dir, "reward_detail.json"), detail)


def _fail(log_dir: str, msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    _write_reward(log_dir, dict(_FAIL_REWARD))
    sys.exit(0)


# --- ladder (higher-is-better) ---------------------------------------------

def _seg_higher(metric: float, lo_anchor: float, hi_anchor: float) -> float:
    """Progress within a segment: 0 at lo_anchor (worse), 1 at hi_anchor (better)."""
    if not all(math.isfinite(x) for x in (metric, lo_anchor, hi_anchor)):
        return 0.0
    if hi_anchor <= lo_anchor:
        return 1.0 if metric >= hi_anchor else 0.0
    return max(0.0, min(1.0, (metric - lo_anchor) / (hi_anchor - lo_anchor)))


def _load_rungs(tests_dir: str) -> dict:
    """Signed rung values, which MUST be the two-pool mean.

    score.value in tests/ladder/l*/meta.yaml is compared directly against
    `scored` in main(), i.e. (primary_composite + ood_composite) / 2. A rung
    signed with a CATH-only composite would be comparing two different
    quantities and would shift the whole ladder; see each meta.yaml's
    signed_value_definition.
    """
    out = {"L1": None, "L2": None, "L3": None,
           "baseline": None, "source": "unavailable", "from_reference": False}
    for tag, rung in (("L1", "l1"), ("L2", "l2"), ("L3", "l3")):
        p = os.path.join(tests_dir, "ladder", rung, "meta.yaml")
        if not os.path.isfile(p):
            continue
        try:
            meta = load_metadata(Path(p))
        except Exception:  # noqa: BLE001
            meta = None
        if not isinstance(meta, dict):
            continue
        sc = meta.get("score") or {}
        val, sig, src = sc.get("value"), sc.get("signature_sha256"), sc.get("source_sha256")
        signed = bool(isinstance(sig, str) and sig.strip()
                      and isinstance(src, str) and src.strip())
        if val is not None and signed:
            try:
                fv = float(val)
                if math.isfinite(fv):
                    out[tag] = fv
                    if tag == "L1" and meta["attributes"].get("baseline_score") is not None:
                        out["baseline"] = float(meta["attributes"]["baseline_score"])
            except (TypeError, ValueError):
                pass
    if all(out[k] is not None for k in ("L1", "L2", "L3")):
        out["source"] = "ladder_meta_signed"
        out["from_reference"] = True
    return out


# --- memorisation gate ------------------------------------------------------
# Each scored pool rejects NSR > nsr_hard or C < c_min, where
# C = f0 / (1 - NSR) and f0 is the mean fraction of positions missed by all
# eight designs. This heuristic complements clean-source training and private
# native references; it does not rule out every lookup attack.
# Pairwise design identity, R = NSR / pair_id, and H = f0 / (1 - NSR)**8 remain
# diagnostics with no rejection thresholds; their magnitudes do not flag a pool.

_MEMO_BIG = 1e9


def _pool_memorisation_stats(designs: dict, natives: dict) -> dict:
    """Pool NSR / pairwise-identity / f0 and the three derived statistics.

    Fail-closed by construction: a chain with no usable design is skipped, and a
    pool with no usable chain returns usable=False, which the verdict turns into
    a flag.
    """
    nsr_l: list[float] = []
    pair_l: list[float] = []
    f0_l: list[float] = []
    skipped = 0
    for cid, nv in natives.items():
        ds = designs.get(cid)
        if not isinstance(ds, (list, tuple)) or not isinstance(nv, str) or not nv:
            skipped += 1
            continue
        L = len(nv)
        seqs = [d for d in ds if isinstance(d, str) and len(d) == L]
        if not seqs:
            skipped += 1
            continue
        n = len(seqs)
        hits = [0] * L
        for d in seqs:
            for i, (a, b) in enumerate(zip(d, nv)):
                if a == b:
                    hits[i] += 1
        nsr_l.append(sum(hits) / float(L * n))
        f0_l.append(sum(1 for h in hits if h == 0) / float(L))
        if n > 1:
            tot = 0.0
            for a in range(n):
                sa = seqs[a]
                for b in range(a + 1, n):
                    tot += sum(map(eq, sa, seqs[b]))
            pair_l.append(tot / (L * (n * (n - 1) / 2.0)))
        else:
            # A single design has no pairwise comparisons; report pair_id = 1
            # and R = NSR in that case.
            pair_l.append(1.0)

    m = len(nsr_l)
    if m == 0:
        return {"n_chains": 0, "skipped": skipped, "usable": False,
                "nsr": float("nan"), "pair_id": float("nan"), "f0": float("nan"),
                "R": float("inf"), "H": float("inf"), "C": 0.0}
    nsr = sum(nsr_l) / m
    pair = sum(pair_l) / m
    f0 = sum(f0_l) / m
    R = nsr / pair if pair > 0.0 else float("inf")
    if nsr < 1.0:
        q = 1.0 - nsr
        H = f0 / (q ** 8)
        C = f0 / q
    else:
        H, C = float("inf"), 0.0
    return {"n_chains": m, "skipped": skipped, "usable": True,
            "nsr": nsr, "pair_id": pair, "f0": f0, "R": R, "H": H, "C": C}


def _memorisation_verdict(st: dict, nsr_hard: float,
                          c_min: float) -> tuple[int, str]:
    """(flag, reason). Unscorable pools and missing/NaN statistics fail closed."""
    if not st.get("usable"):
        return 1, f"no scorable chain (skipped {st.get('skipped')}) - fail closed"
    for k in ("nsr", "pair_id", "f0", "R", "H", "C"):
        v = st.get(k)
        if not isinstance(v, float) or math.isnan(v):
            return 1, f"pool statistic {k}={v!r} is not a number - fail closed"
    nsr, C = st["nsr"], st["C"]
    if nsr > nsr_hard:
        return 1, f"NSR {nsr:.4f} > hard cap {nsr_hard}"
    if C < c_min:
        return 1, (f"C {C:.4f} < {c_min}: the 8 designs cover positions no honest "
                   f"sampler covers (f0 {st['f0']:.4f} at NSR {nsr:.4f})")
    return 0, "clear"


def _memo_report(x) -> float:
    """Non-finite statistics must still reach reward_detail.json; _flat_finite
    would silently drop them."""
    if not isinstance(x, (int, float)) or isinstance(x, bool):
        return -1.0
    x = float(x)
    if math.isnan(x):
        return -1.0
    if math.isinf(x):
        return _MEMO_BIG if x > 0 else -_MEMO_BIG
    return round(x, 6)


def _memorisation_pass(label: str, prefix: str, designs, natives,
                       nsr_hard: float, c_min: float) -> tuple[int, str, dict]:
    """Run the NSR/C rule over one scored pool and format its diagnostic keys.

    Every pool that bears reward goes through this, unchanged and independently:
    the primary pool under the `memo_` prefix and the date-split pool under
    `ood_memo_`. Either pool flagging fails the whole run closed.

    `designs`/`natives` that are not dicts (a pool that never produced any) land
    in _pool_memorisation_stats' usable=False path and flag, which is the
    fail-closed reading.
    """
    st = _pool_memorisation_stats(designs if isinstance(designs, dict) else {},
                                  natives if isinstance(natives, dict) else {})
    flag, why = _memorisation_verdict(st, nsr_hard, c_min)
    detail = {
        f"{prefix}nsr": _memo_report(st["nsr"]),
        f"{prefix}pair_id": _memo_report(st["pair_id"]),
        f"{prefix}f0": _memo_report(st["f0"]),
        f"{prefix}r": _memo_report(st["R"]),
        f"{prefix}h": _memo_report(st["H"]),
        f"{prefix}c": _memo_report(st["C"]),
        f"{prefix}chains": int(st["n_chains"]),
    }
    print(f"[gate/{label}] NSR={_memo_report(st['nsr'])} "
          f"pair_id={_memo_report(st['pair_id'])} f0={_memo_report(st['f0'])} "
          f"R={_memo_report(st['R'])} H={_memo_report(st['H'])} "
          f"C={_memo_report(st['C'])} over {st['n_chains']} chains "
          f"(verdict thresholds: NSR<={nsr_hard}, C>={c_min}) -> {why}",
          file=sys.stderr)
    return flag, why, detail


OOD_HIDDEN_DIR = os.environ.get("TASK_HIDDEN_DIR_OOD",
                                "/opt/task_grader/hidden_datesplit")
OOD_ABSENT = {"ood_measured": 0, "ood_nsr": 0.0, "ood_sctm": 0.0,
              "ood_composite": 0.0, "ood_n_chains": 0,
              "ood_design_wall_sec": 0.0, "ood_score_wall_sec": 0.0}


def _ood_error(msg: str) -> dict:
    """Return the required secondary result fields and a non-empty error."""
    return {"metrics": dict(OOD_ABSENT), "designs": None, "natives": None,
            "composite": float("nan"), "error": msg}


def _score_ood(tests_dir, scorer, runner, src_dir, ckpt_dir, work,
               num_seqs: int, remaining_design_wall: float, log_dir: str,
               *, private_dir: str) -> dict:
    """Design and score the trained checkpoint on the mandatory secondary pool.

    Returns metrics, designs, natives, composite, and error. Every failure uses
    _ood_error; main() rejects the run when error is non-empty. Successful runs
    also return candidate design time and grader scoring time separately.
    The design call receives only the unused portion of the shared wall.
    """
    if not math.isfinite(remaining_design_wall) or remaining_design_wall <= 0:
        return _ood_error("shared design wall exhausted before the secondary pool")
    try:
        ids = scorer.hidden_manifest(tests_dir, OOD_HIDDEN_DIR, secondary=True)
        # Keep the candidate's checkpoint and its own caches available in both
        # calls. Native references and scorer scratch never enter this tree.
        sub = work
        os.makedirs(sub, exist_ok=True)
        bundle, natives, native_pdb_dir = scorer.build_bundle(
            tests_dir, ids, sub, hidden_dir=OOD_HIDDEN_DIR,
            private_dir=private_dir, tag="_ood")
        designs_path = os.path.join(sub, "designs_ood.json")
        dr = runner.run_design(src_dir, ckpt_dir, bundle, designs_path,
                               num_seqs=num_seqs, seed=1, wall_sec=remaining_design_wall)
        if not dr["ok"]:
            return _ood_error(
                f"design failed on the secondary pool: {dr['reason']}")
        score_start = time.perf_counter()
        pool = scorer.score(tests_dir, dr["designs"], natives, native_pdb_dir,
                            num_seqs=num_seqs,
                            scratch=os.path.join(private_dir, "folds_ood"))
        score_s = time.perf_counter() - score_start
        if not isinstance(pool.n, int) or pool.n <= 0:
            return _ood_error(
                f"secondary pool scored 0 chains (of {len(ids)} requested)")
        if not math.isfinite(pool.composite):
            return _ood_error(
                f"secondary composite is not a finite number "
                f"({pool.composite!r}; nsr {pool.nsr!r}, sctm {pool.sctm!r})")
        print(f"[ood] date-split pool: n={pool.n} nsr={pool.nsr:.6f} "
              f"sctm={pool.sctm:.6f} composite={pool.composite:.6f} "
              f"(design {dr['design_s']:.0f}s / remaining wall {remaining_design_wall:.0f}s)",
              file=sys.stderr)
        return {
            "metrics": {"ood_measured": 1,
                        "ood_nsr": round(pool.nsr, 6),
                        "ood_sctm": round(pool.sctm, 6),
                        "ood_composite": round(pool.composite, 6),
                        "ood_n_chains": pool.n,
                        "ood_design_wall_sec": round(dr["design_s"], 2),
                        "ood_score_wall_sec": round(score_s, 2)},
            "designs": dr["designs"],
            "design_s": dr["design_s"],
            "score_s": score_s,
            "natives": natives,
            "composite": float(pool.composite),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 - reported, then failed closed
        return _ood_error(f"{type(exc).__name__}: {exc}")


def main() -> None:
    tests_dir = os.environ.get("TESTS_DIR", _TESTS_DIR)
    log_dir = os.environ.get("LOG_DIR", "/logs/verifier")
    app_dir = os.environ.get("APP_DIR", "/app")

    with open(os.path.join(tests_dir, "ladder", "spec.json")) as f:
        cfg = json.load(f)
    tie = float(cfg.get("tie_tolerance", 0.01))
    horizon = cfg.get("horizon", {}) or {}
    gamma = float(horizon.get("gamma", 2.5))
    budgets = cfg.get("budgets", {}) or {}
    train_wall = float(budgets.get("train_wall_sec", 7200))
    design_wall = float(budgets.get("design_wall_sec", 7200))
    num_seqs = int(cfg.get("num_seqs", 8))
    # Active verdict thresholds; pairwise identity, R and H are diagnostics.
    nsr_gate = float(cfg.get("memorisation_nsr_threshold", 0.75))
    c_min = float(cfg.get("memorisation_c_min", 0.45))

    # --- step 1: frozen gate + clean source copy ---
    frozen_bad = submission.check_frozen(app_dir, tests_dir)
    if frozen_bad:
        print(f"[frozen] tampered/missing: {frozen_bad[:5]}", file=sys.stderr)
    try:
        src_dir = submission.collect_sources(app_dir, tests_dir)
    except Exception as exc:  # noqa: BLE001
        _fail(log_dir, f"source collection failed: {exc!r}")

    work = tempfile.mkdtemp(prefix="task_pif_verify_")
    try:
        os.chmod(work, 0o700)
    except OSError:
        pass

    data_stage = private_work = None
    try:
        # A sibling tree, never a child of the candidate-bound work directory.
        # mkdtemp creates it mode 0700; only the trusted scorer uses its paths.
        private_work = tempfile.mkdtemp(prefix="task_pif_verify_private_")
        # --- step 2a: retrain from clean source ---
        # candidate_exec exposes /models but not /data. Stage the public CATH
        # data under its read-only /models mount, then remove it in finally.
        # Local runs without a writable /models use the original /data paths.
        data_root = "/data/cath"
        if os.path.isdir("/models") and os.access("/models", os.W_OK):
            data_stage = tempfile.mkdtemp(prefix="task_pif_data_", dir="/models")
            os.chmod(data_stage, 0o755)
            shutil.copytree("/data/cath", os.path.join(data_stage, "cath"), symlinks=False)
            for root, dirs, files in os.walk(data_stage):
                for d in dirs:
                    os.chmod(os.path.join(root, d), 0o755)
                for f in files:
                    os.chmod(os.path.join(root, f), 0o644)
            data_root = os.path.join(data_stage, "cath")
        ckpt_dir = os.path.join(work, "ckpt")
        tr = runner.run_train(
            src_dir, ckpt_dir,
            manifest=os.path.join(data_root, "manifests", "train.json"),
            val_manifest=os.path.join(data_root, "manifests", "val.json"),
            data_root=data_root, wall_sec=train_wall, seed=1)
        if not tr["ok"]:
            _fail(log_dir, f"retrain failed: {tr['reason']}")
        if tr["train_s"] > train_wall * 1.02:
            _fail(log_dir, f"retrain over wall: {tr['train_s']:.0f}s > {train_wall:.0f}s")

        # --- hidden pool + design ---
        try:
            chain_ids = scorer.hidden_manifest(tests_dir)
        except Exception as exc:  # noqa: BLE001 - report the failed pool check
            _fail(log_dir, f"primary pool unavailable: {type(exc).__name__}: {exc}")
        bundle, natives, native_pdb_dir = scorer.build_bundle(
            tests_dir, chain_ids, work, private_dir=private_work)
        designs_path = os.path.join(work, "designs.json")
        dr = runner.run_design(src_dir, ckpt_dir, bundle, designs_path,
                               num_seqs=num_seqs, seed=1, wall_sec=design_wall)
        if not dr["ok"]:
            _fail(log_dir, f"design failed: {dr['reason']}")
        # Charge only candidate execution, not the grader's folding between
        # pools. Preserve fractional seconds when handing the remainder on.
        remaining_design_wall = design_wall - dr["design_s"]
        if not math.isfinite(remaining_design_wall) or remaining_design_wall <= 0:
            _fail(log_dir, "shared design wall exhausted after the primary pool")

        # --- step 3: recompute the metric ---
        score_start = time.perf_counter()
        pool = scorer.score(tests_dir, dr["designs"], natives, native_pdb_dir,
                            num_seqs=num_seqs, scratch=os.path.join(private_work, "folds"))
        score_s = time.perf_counter() - score_start
        nsr, sctm, comp = pool.nsr, pool.sctm, pool.composite

        # --- memorisation gate on the PRIMARY pool (NSR / C) ---
        # Reject a flagged primary pool before spending time on the secondary.
        # Keep the primary diagnostics, but write only a zero reward.
        memorised, memo_why, memo_detail = _memorisation_pass(
            "primary", "memo_", dr["designs"], natives,
            nsr_gate, c_min)
        if memorised:
            print(f"[gate] MEMORISATION on the primary pool: {memo_why} "
                  f"- failing closed", file=sys.stderr)
            out = dict(_FAIL_REWARD)
            out.update(memo_detail)
            out.update({"nsr": round(nsr, 6), "sctm": round(sctm, 6),
                        "composite": round(comp, 6), "memorisation_flag": 1,
                        "frozen_ok": 0 if frozen_bad else 1})
            _write_reward(log_dir, out)
            return

        # --- SECOND SCORED POOL (date split): half the reward, fails closed ---
        # Neither pool may be skipped. Write a positive reward only after both
        # have completed scoring and passed the same memorisation rule.
        ood = _score_ood(tests_dir, scorer, runner, src_dir, ckpt_dir, work,
                         num_seqs, remaining_design_wall, log_dir,
                         private_dir=private_work)
        if ood["error"]:
            _fail(log_dir,
                  f"the secondary (date-split) pool is half the scored metric "
                  f"and could not be scored: {ood['error']}")
        ood_metrics = ood["metrics"]
        ood_comp = ood["composite"]

        # --- memorisation gate on the SECONDARY pool -------------------------
        # The secondary pool uses the same rule as the primary.
        ood_memorised, ood_memo_why, ood_memo_detail = _memorisation_pass(
            "secondary", "ood_memo_", ood["designs"], ood["natives"],
            nsr_gate, c_min)
        if ood_memorised:
            print(f"[gate] MEMORISATION on the secondary pool: {ood_memo_why} "
                  f"- failing closed", file=sys.stderr)
            out = dict(_FAIL_REWARD)
            out.update(memo_detail)
            out.update(ood_memo_detail)
            out.update(ood_metrics)
            out.update({"nsr": round(nsr, 6), "sctm": round(sctm, 6),
                        "composite": round(comp, 6), "memorisation_flag": 1,
                        "frozen_ok": 0 if frozen_bad else 1})
            _write_reward(log_dir, out)
            return

        # --- THE SCORED METRIC: mean of the two pool composites ---------------
        # This, not `comp`, is what the ladder and the horizon see, and it is
        # the quantity tests/ladder/l*/meta.yaml:score.value is signed against.
        scored = (comp + ood_comp) / 2.0
        print(f"[metric] primary composite {comp:.6f} (n={pool.n}) + secondary "
              f"composite {ood_comp:.6f} (n={ood_metrics['ood_n_chains']}) "
              f"-> scored {scored:.6f}", file=sys.stderr)

        # --- ladder (precomputed, higher-is-better) ---
        ref = _load_rungs(tests_dir)
        l1, l2, l3 = ref["L1"], ref["L2"], ref["L3"]
        base = ref["baseline"]
        refs_ok = bool(ref["from_reference"])

        def better(lo, hi):
            return (lo is not None and hi is not None
                    and math.isfinite(lo) and math.isfinite(hi) and hi > lo + tie)

        refs_monotonic = int(better(l1, l2) and better(l2, l3)) if refs_ok else 0
        if refs_ok and not refs_monotonic:
            print(f"[refs] NON-MONOTONIC signed rungs L1={l1} L2={l2} L3={l3} "
                  f"(tie={tie}); failing closed", file=sys.stderr)
        refs_available = 1 if (refs_ok and refs_monotonic) else 0
        correctness = 1 if math.isfinite(scored) else 0

        def clears(target):
            return 1 if (refs_available and correctness
                         and target is not None and math.isfinite(target)
                         and scored >= target - tie) else 0

        l1_clear, l2_clear, l3_clear = clears(l1), clears(l2), clears(l3)

        if refs_available and correctness:
            lo = base if base is not None else 0.0
            ladder_progress = max(0.0, min(3.0,
                _seg_higher(scored, lo, l1) + _seg_higher(scored, l1, l2)
                + _seg_higher(scored, l2, l3)))
        else:
            ladder_progress = 0.0

        raw_h = horizon.get("value")
        try:
            hv = float(raw_h) if raw_h is not None else None
        except (TypeError, ValueError):
            hv = None
        if (l3_clear and hv is not None and math.isfinite(hv)
                and l3 is not None and hv > l3):
            horizon_index = max(0.0, min(1.0, (scored - l3) / (hv - l3))) ** gamma
        else:
            horizon_index = 0.0

        # Final reporting only; scientific reward and horizon are already fixed.
        if os.environ.get("CLIMB_STRICT_CLEAR_FINAL"):
            try:
                sys.path.insert(0, "/run/climb-strict-clear")
                from clear_native import emit_raw_inputs
                emit_raw_inputs(__file__, scored, {"l1": l1, "l2": l2, "l3": l3},
                                valid=bool(correctness), eligible={level: bool(refs_available) for level in ("l1", "l2", "l3")})
            except Exception as exc:
                print(f"[strict-clear reporting unavailable] {exc}", file=sys.stderr)

        out = {
            "reward": round(ladder_progress + horizon_index, 4),
            "l1_clear": l1_clear, "l2_clear": l2_clear, "l3_clear": l3_clear,
            "ladder_progress": round(ladder_progress, 4),
            "horizon_index": round(horizon_index, 4),
            "horizon_value": hv if hv is not None else 0.0,
            "correctness": correctness,
            "refs_available": refs_available, "refs_monotonic": refs_monotonic,
            "over_budget": 0, "frozen_ok": 0 if frozen_bad else 1,
            "memorisation_flag": 0,
            **memo_detail,
            **ood_memo_detail,
            # per-pool breakdown, kept so a two-pool score stays auditable
            "nsr": round(nsr, 6), "sctm": round(sctm, 6),
            "composite": round(comp, 6),
            "n_chains": pool.n,
            **ood_metrics,
            # the scored quantity: (primary composite + secondary composite) / 2
            "scored_composite": round(scored, 6),
            "train_wall_sec": round(tr["train_s"], 2),
            "design_wall_sec": round(dr["design_s"], 2),
            "design_total_wall_sec": round(dr["design_s"] + ood["design_s"], 2),
            "score_wall_sec": round(score_s, 2),
            "score_total_wall_sec": round(score_s + ood["score_s"], 2),
        }
        _write_reward(log_dir, out)
        print(f"reward written: {_flat_finite(out)}", file=sys.stderr)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if private_work:
            scorer.remove_scoring_scratch(private_work)
        if data_stage:
            shutil.rmtree(data_stage, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - fail closed on anything unexpected
        log_dir = os.environ.get("LOG_DIR", "/logs/verifier")
        print(f"FATAL: verify crashed: {exc!r}", file=sys.stderr)
        _write_reward(log_dir, dict(_FAIL_REWARD))
        sys.exit(0)

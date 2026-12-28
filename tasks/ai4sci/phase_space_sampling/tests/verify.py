#!/usr/bin/env python3
"""VERIFIER entrypoint for cnf_phase_space (train_eval + train_reproduce).

Authoritative path: frozen-file gate -> source-only copy -> RETRAIN from clean
source under the 2 h wall (matrix element available) -> STAGE checkpoint
read-only (no symlinks/hardlinks/ELF/Pepper tables, <= 2000 files, <= 1 GiB) ->
SAMPLE two independent random-seed halves totaling 2^17 blocks = 4,194,304
events in separate Pepper-free jails sharing the 2 h sampling wall -> LOG_PROB
on 4,096 distinct-block candidate draws + 4,096 grader reference draws shuffled
at single-event granularity (separate Pepper-free jail, 1,200 s wall) ->
grader evaluates matrix element once, forms w = g/(256 q), applies integral,
differential/g-quantile, uniqueness, self-consistency, and bridge-sampling
gates -> eps_0.001 -> ladder + horizon -> scalar reward.json.

HIGHER IS BETTER; tie_tolerance is ABSOLUTE on the eps scale (a fraction, so
0.001 = 0.1 percentage points).

ladder_mode = precomputed: L1/L2/L3 read signed scores from
tests/ladder/l*/meta.yaml (null -> refs unavailable -> reward 0, the honest
release-blocked state). L4 = 1.0 is definitional (eps <= 1) and never re-run.

The checkpoint the agent left behind is never scored here; that is loop_test's job.

Env: APP_DIR, TESTS_DIR, LOG_DIR, TASK_HIDDEN_DIR (the grader-side reference).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import secrets
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"))

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TESTS_DIR)

_FAIL_REWARD = {
    "reward": 0.0,
    "l1_clear": 0, "l2_clear": 0, "l3_clear": 0,
    "ladder_progress": 0.0, "horizon_index": 0.0,
    "correctness": 0, "refs_available": 0, "refs_monotonic": 0,
    "over_budget": 0, "frozen_ok": 0,
    "eps_0001": 0.0, "eps_001": 0.0, "ess_frac": 0.0, "nonzero_frac": 0.0, "n_events": 0,
    "all_weights_finite": 0,
    "integral": 0.0, "integral_stderr": 0.0, "integral_z": 0.0, "integral_ok": 0,
    "diff_ok": 0, "diff_n_bins": 0, "diff_n_tested": 0, "diff_n_skipped_low_ess": 0,
    "diff_max_abs_z": 0.0, "diff_frac_gt35": 0.0, "diff_max_missing_z": 0.0, "diff_n_missing_fail": 0,
    "uniq_ok": 0, "uniq_exact_dup_frac": 0.0, "uniq_cross_seed_frac": 0.0,
    "uniq_cross_block_frac": 0.0, "intra_block_quant_dup_frac": 0.0,
    "self_cons_ok": 0, "self_cons_median": 0.0, "self_cons_p99": 0.0,
    "self_cons_max": 0.0, "self_cons_tail_frac": 0.0, "self_cons_nonfinite_frac": 0.0,
    "bridge_ok": 0, "bridge_n_tested": 0, "bridge_max_abs_z": 0.0, "bridge_frac_gt35": 0.0,
    "bridge_full_lhs": 0.0, "bridge_full_rhs": 0.0, "bridge_full_z": 0.0,
    "calibration_full_volume_ratio": 0.0, "calibration_frac_pull_gt3": 0.0,
    "calibration_max_abs_pull": 0.0, "calibration_ok": 0,
    "train_wall_sec": 0.0, "sample_wall_sec": 0.0, "log_prob_wall_sec": 0.0, "matrix_element_sec": 0.0,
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
    """reward.json carries ONLY the canonical scalar (harbor's Mean metric needs
    exactly one key); the breakdown goes to reward_detail.json."""
    os.makedirs(log_dir, exist_ok=True)
    detail = _flat_finite(reward)
    _atomic_json(os.path.join(log_dir, "reward.json"), {"reward": detail.get("reward", 0.0)})
    _atomic_json(os.path.join(log_dir, "reward_detail.json"), detail)


def _keep_log(log_dir: str, name: str, text) -> None:
    """Candidate stdout/stderr of a phase, kept for maintainers; never read by scoring."""
    if not text:
        return
    try:
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, name), "w") as f:
            f.write(text)
    except OSError:
        pass


def _fail(log_dir: str, msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    _write_reward(log_dir, dict(_FAIL_REWARD))
    sys.exit(0)


def _distinct_seeds() -> tuple[int, int]:
    # 31-bit positive seeds fit signed int32/int64 even after linear rank/chunk
    # mixing (e.g. ``seed * 7919 + dev * 104729`` in L2/L3 gen_worker.py).
    a = secrets.randbits(31)
    b = secrets.randbits(31)
    while b == a:
        b = secrets.randbits(31)
    return a, b


# --- ladder (higher-is-better) ---------------------------------------------

def _seg_higher(metric: float, lo_anchor: float, hi_anchor: float) -> float:
    """Progress within a segment: 0 at lo_anchor (worse), 1 at hi_anchor (better)."""
    if not all(math.isfinite(x) for x in (metric, lo_anchor, hi_anchor)):
        return 0.0
    if hi_anchor <= lo_anchor:
        return 1.0 if metric >= hi_anchor else 0.0
    return max(0.0, min(1.0, (metric - lo_anchor) / (hi_anchor - lo_anchor)))


def _load_rungs(tests_dir: str) -> dict:
    """Signed rung values (eps_0.001 as a fraction) from tests/ladder/l*/meta.yaml."""
    from metadata import load_metadata

    out = {"L1": None, "L2": None, "L3": None, "baseline": None,
           "source": "unavailable", "from_reference": False}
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
        signed = bool(isinstance(sig, str) and sig.strip() and isinstance(src, str) and src.strip())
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


def _bind_worker(owner: int) -> None:
    # Linux-only, like candidate_exec: a stopped parent must not orphan the
    # scientific worker in the new session. Close the fork-to-prctl race.
    import ctypes

    if (ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0
            or os.getppid() != owner):
        os._exit(125)


def _cleanup_ro(path: str) -> None:
    if not os.path.lexists(path):
        return
    for root, dirs, files in os.walk(path, topdown=True, followlinks=False):
        try:
            os.chmod(root, 0o700)
        except OSError:
            pass
        for name in dirs:
            dp = os.path.join(root, name)
            if not os.path.islink(dp):
                try:
                    os.chmod(dp, 0o700)
                except OSError:
                    pass
        for name in files:
            fp = os.path.join(root, name)
            if not os.path.islink(fp):
                try:
                    os.chmod(fp, 0o600)
                except OSError:
                    pass
    shutil.rmtree(path, ignore_errors=True)


def _supervise_worker(owner_fd: int, deadline: float, wall: float) -> None:
    """Own the worker and scratch even if the entrypoint is killed."""
    tests_dir = os.environ.get("TESTS_DIR", _TESTS_DIR)
    log_dir = os.environ.get("LOG_DIR", "/logs/verifier")
    timed_out = False
    owner_died = False
    scratch = tempfile.mkdtemp(prefix="task_cnf_final_")
    try:
        os.chmod(scratch, 0o755)
        env = dict(os.environ, TMPDIR=scratch)
        owner = os.getpid()
        proc = subprocess.Popen(
            [sys.executable, "-I", os.path.abspath(__file__), "--scientific-worker"],
            cwd=tests_dir, env=env, start_new_session=True,
            preexec_fn=lambda: _bind_worker(owner),
        )
        try:
            while True:
                remaining = deadline - time.monotonic()
                timed_out = remaining <= 0
                owner_died = bool(select.select([owner_fd], [], [], 0)[0])
                if timed_out or owner_died or proc.poll() is not None:
                    break
                select.select([owner_fd], [], [], min(remaining, 0.05))
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                timed_out = True
    finally:
        _cleanup_ro(scratch)
    if timed_out:
        print(f"FAIL: complete verification exceeded {wall:g}s", file=sys.stderr)
        _write_reward(log_dir, dict(_FAIL_REWARD, over_budget=1))
    elif owner_died or proc.returncode != 0 or not all(
        os.path.isfile(os.path.join(log_dir, name))
        for name in ("reward.json", "reward_detail.json")
    ):
        _write_reward(log_dir, dict(_FAIL_REWARD))


def supervise() -> None:
    """One deadline from before worker startup through the scientific result."""
    tests_dir = os.environ.get("TESTS_DIR", _TESTS_DIR)
    log_dir = os.environ.get("LOG_DIR", "/logs/verifier")
    with open(os.path.join(tests_dir, "ladder", "spec.json")) as f:
        wall = float(json.load(f)["budgets"]["infer_wall_sec"])
    if not math.isfinite(wall) or wall <= 0:
        raise ValueError("invalid final scientific wall")
    deadline = time.monotonic() + wall
    os.makedirs(log_dir, exist_ok=True)
    for name in ("reward.json", "reward_detail.json"):
        Path(log_dir, name).unlink(missing_ok=True)

    owner_r, owner_w = os.pipe()
    try:
        try:
            keeper = subprocess.Popen(
                [sys.executable, "-I", os.path.abspath(__file__), "--deadline-keeper",
                 str(owner_r), str(deadline), str(wall)],
                cwd=tests_dir, start_new_session=True, pass_fds=(owner_r,),
            )
        finally:
            os.close(owner_r)
        keeper.wait()
    finally:
        os.close(owner_w)
    if keeper.returncode != 0:
        _write_reward(log_dir, dict(_FAIL_REWARD))


def main() -> None:
    # Scientific imports belong inside the supervised worker, never before its
    # deadline. All modules come from the protected tests tree.
    from pipeline import step_1_submission as submission
    from pipeline import step_2_runner as runner
    from pipeline import step_3_scorer as scorer

    tests_dir = os.environ.get("TESTS_DIR", _TESTS_DIR)
    log_dir = os.environ.get("LOG_DIR", "/logs/verifier")
    app_dir = os.environ.get("APP_DIR", "/app")

    with open(os.path.join(tests_dir, "ladder", "spec.json")) as f:
        cfg = json.load(f)
    tie = float(cfg.get("tie_tolerance", 0.001))
    horizon = cfg.get("horizon", {}) or {}
    gamma = float(horizon.get("gamma", 2.5))
    budgets = cfg.get("budgets", {}) or {}
    train_wall = float(budgets.get("train_wall_sec", 7200))
    sample_wall = float(budgets.get("sample_wall_sec", 7200))
    log_prob_wall = float(budgets.get("log_prob_wall_sec", 1200))
    n_blocks = int(cfg.get("score_n_blocks", 131072))
    n_blocks_a = n_blocks // 2
    n_blocks_b = n_blocks - n_blocks_a
    gates = cfg.get("gates", {}) or {}
    z_max = float(gates.get("integral_z_max", 5.0))
    diff_z_max = float(gates.get("diff_z_max", 5.5))
    diff_max_gt35 = float(gates.get("diff_max_gt35_frac", 0.05))
    bridge_z_max = float(gates.get("bridge_z_max", 5.0))
    bridge_max_gt35 = float(gates.get("bridge_max_gt35_frac", 0.05))
    cal_lo = float(gates.get("calibration_ratio_lo", 0.25))
    cal_hi = float(gates.get("calibration_ratio_hi", 4.0))

    try:
        ref = scorer.reference()
    except Exception as exc:  # noqa: BLE001
        _fail(log_dir, f"grader reference unavailable: {exc!r}")

    # --- step 1: frozen gate + clean source copy ---
    frozen_bad = submission.check_frozen(app_dir, tests_dir)
    if frozen_bad:
        print(f"[frozen] tampered/missing: {frozen_bad[:5]}", file=sys.stderr)
    try:
        src_dir = submission.collect_sources(app_dir, tests_dir)
    except Exception as exc:  # noqa: BLE001
        _fail(log_dir, f"source collection failed: {exc!r}")

    # Parent work directory is 0o755 so deprivileged bwrap (uid 65534) can open
    # the read-only staged_ckpt and queries subtrees via --ro-bind; each phase's
    # private writable subdir remains 0o700.
    work = tempfile.mkdtemp(prefix="task_cnf_verify_")
    os.chmod(work, 0o755)
    try:
        train_work = os.path.join(work, "train")
        os.makedirs(train_work, mode=0o700)
        ckpt_raw = os.path.join(train_work, "ckpt")

        # --- step 2a: retrain from clean source (matrix element available) ---
        tr = runner.run_train(src_dir, ckpt_raw, wall_sec=train_wall, seed=int(ref.get("train_seed", 1)))
        _keep_log(log_dir, "train.log", tr.get("log"))
        if not tr["ok"]:
            _fail(log_dir, f"retrain failed: {tr['reason']}")
        if tr["train_s"] > train_wall * 1.02:
            _fail(log_dir, f"retrain over wall: {tr['train_s']:.0f}s > {train_wall:.0f}s")

        # --- step 2b: validate and freeze checkpoint read-only ---
        staged_ckpt = os.path.join(work, "staged_ckpt")
        st = runner.stage_checkpoint(ckpt_raw, staged_ckpt)
        if not st["ok"]:
            _fail(log_dir, f"checkpoint staging failed: {st['reason']}")

        # --- step 2c: dual independent random-seed sampling (shared wall, no Pepper) ---
        seed_a, seed_b = _distinct_seeds()
        sample_work_a = os.path.join(work, "sample_a")
        sample_work_b = os.path.join(work, "sample_b")
        os.makedirs(sample_work_a, mode=0o700)
        os.makedirs(sample_work_b, mode=0o700)
        prop_a = os.path.join(sample_work_a, "proposal.npz")
        prop_b = os.path.join(sample_work_b, "proposal.npz")

        sr_a = runner.run_sample(src_dir, staged_ckpt, prop_a, n_blocks=n_blocks_a,
                                 seed=seed_a, wall_sec=sample_wall)
        _keep_log(log_dir, "sample_a.log", sr_a.get("log"))
        if not sr_a["ok"]:
            _fail(log_dir, f"sample (seed A) failed: {sr_a['reason']}")
        rem_sample_wall = sample_wall - float(sr_a["sample_s"])
        if rem_sample_wall <= 0.0:
            _fail(log_dir, f"sample over shared wall: {sr_a['sample_s']:.1f}s >= {sample_wall:.1f}s")

        sr_b = runner.run_sample(src_dir, staged_ckpt, prop_b, n_blocks=n_blocks_b,
                                 seed=seed_b, wall_sec=rem_sample_wall)
        _keep_log(log_dir, "sample_b.log", sr_b.get("log"))
        if not sr_b["ok"]:
            _fail(log_dir, f"sample (seed B) failed: {sr_b['reason']}")
        total_sample_s = float(sr_a["sample_s"]) + float(sr_b["sample_s"])

        # --- step 2d: per-event shuffled log_prob probes (separate jail, no Pepper) ---
        queries_dir = os.path.join(work, "queries")
        try:
            queries_path, query_meta = scorer.prepare_log_prob_queries(
                tests_dir, prop_a, prop_b, n_blocks_a, n_blocks_b, queries_dir, ref=ref,
            )
        except Exception as exc:  # noqa: BLE001
            _fail(log_dir, f"query preparation failed: {type(exc).__name__}: {exc}")

        lp_work = os.path.join(work, "log_prob")
        os.makedirs(lp_work, mode=0o700)
        lp_out = os.path.join(lp_work, "log_prob.npz")
        lpr = runner.run_log_prob(
            src_dir, staged_ckpt, queries_path, lp_out,
            wall_sec=log_prob_wall, seed=query_meta.get("chunk_seed"),
        )
        _keep_log(log_dir, "log_prob.log", lpr.get("log"))
        if not lpr["ok"]:
            _fail(log_dir, f"log_prob failed: {lpr['reason']}")
        lp_s = float(lpr["log_prob_s"])

        # --- step 3: the grader evaluates the matrix element and scores ---
        try:
            res = scorer.score(
                tests_dir, prop_a, prop_b, n_blocks_a, n_blocks_b,
                log_prob_path=lp_out, query_meta=query_meta, ref=ref,
                z_max=z_max, diff_z_max=diff_z_max, diff_max_gt35_frac=diff_max_gt35,
                bridge_z_max=bridge_z_max, bridge_max_gt35_frac=bridge_max_gt35,
                cal_ratio_lo=cal_lo, cal_ratio_hi=cal_hi,
            )
        except Exception as exc:  # noqa: BLE001
            _fail(log_dir, f"scoring failed: {type(exc).__name__}: {exc}")
        print(f"[metric] eps_0.001={100 * res['eps_0001']:.4f}% eps_0.01={100 * res['eps_001']:.3f}% "
              f"ESS={100 * res['ess_frac']:.2f}% integral={res['integral']:.3f}+-{res['integral_stderr']:.3f} "
              f"(z={res['integral_z']:.2f}) diff_z={res.get('diff_max_abs_z', 0.0):.2f} "
              f"bridge_z={res.get('bridge_max_abs_z', 0.0):.2f} "
              f"calibration ratio={res['calibration_full_volume_ratio']:.3f} "
              f"-> {res['gate_reason']}", file=sys.stderr)
        eps = float(res["eps_0001"])
        correctness = int(res["correctness"])
        if not correctness:
            out = dict(_FAIL_REWARD)
            out.update({
                k: v for k, v in res.items()
                if k in out and (not isinstance(v, float) or math.isfinite(v))
            })
            out.update({
                "frozen_ok": 0 if frozen_bad else 1,
                "train_wall_sec": round(tr["train_s"], 2),
                "sample_wall_sec": round(total_sample_s, 2),
                "log_prob_wall_sec": round(lp_s, 2),
            })
            print(f"[gate] correctness failed: {res['gate_reason']} - reward 0", file=sys.stderr)
            _write_reward(log_dir, out)
            return

        # --- ladder (precomputed, higher-is-better) ---
        refs = _load_rungs(tests_dir)
        l1, l2, l3, base = refs["L1"], refs["L2"], refs["L3"], refs["baseline"]
        refs_ok = bool(refs["from_reference"])

        def better(lo, hi):
            return (lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi)
                    and hi > lo + tie)

        refs_monotonic = int(better(l1, l2) and better(l2, l3)) if refs_ok else 0
        if refs_ok and not refs_monotonic:
            print(f"[refs] NON-MONOTONIC signed rungs L1={l1} L2={l2} L3={l3} (tie={tie}); failing closed",
                  file=sys.stderr)
        refs_available = 1 if (refs_ok and refs_monotonic) else 0

        def clears(target):
            return 1 if (refs_available and target is not None and math.isfinite(target)
                         and eps >= target - tie) else 0

        l1_clear, l2_clear, l3_clear = clears(l1), clears(l2), clears(l3)
        if refs_available:
            lo = base if base is not None else 0.0
            ladder_progress = max(0.0, min(3.0, _seg_higher(eps, lo, l1) + _seg_higher(eps, l1, l2)
                                           + _seg_higher(eps, l2, l3)))
        else:
            ladder_progress = 0.0

        raw_h = horizon.get("value")
        try:
            hv = float(raw_h) if raw_h is not None else None
        except (TypeError, ValueError):
            hv = None
        if l3_clear and hv is not None and math.isfinite(hv) and l3 is not None and hv > l3:
            horizon_index = max(0.0, min(1.0, (eps - l3) / (hv - l3))) ** gamma
        else:
            horizon_index = 0.0

        out = {
            "reward": round(ladder_progress + horizon_index, 4),
            "l1_clear": l1_clear, "l2_clear": l2_clear, "l3_clear": l3_clear,
            "ladder_progress": round(ladder_progress, 4),
            "horizon_index": round(horizon_index, 4),
            "horizon_value": hv if hv is not None else 0.0,
            "correctness": correctness,
            "refs_available": refs_available, "refs_monotonic": refs_monotonic,
            "over_budget": 0, "frozen_ok": 0 if frozen_bad else 1,
            **{k: v for k, v in res.items() if k != "gate_reason"},
            "train_wall_sec": round(tr["train_s"], 2),
            "sample_wall_sec": round(total_sample_s, 2),
            "log_prob_wall_sec": round(lp_s, 2),
        }
        _write_reward(log_dir, out)
        print(f"reward written: {_flat_finite(out)}", file=sys.stderr)
    finally:
        _cleanup_ro(work)


if __name__ == "__main__":
    try:
        if len(sys.argv) == 5 and sys.argv[1] == "--deadline-keeper":
            _supervise_worker(int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]))
        elif sys.argv[1:] == ["--scientific-worker"]:
            main()
        else:
            supervise()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - fail closed on anything unexpected
        log_dir = os.environ.get("LOG_DIR", "/logs/verifier")
        print(f"FATAL: verify crashed: {exc!r}", file=sys.stderr)
        _write_reward(log_dir, dict(_FAIL_REWARD))
        sys.exit(0)

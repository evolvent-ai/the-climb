#!/usr/bin/env python3
"""loop_test backend - coarse mid-run feedback. NO RETRAIN.

Scores the checkpoint the agent currently has (default /app/runs/latest) through
the SAME stage_checkpoint -> dual-seed sample -> shuffled log_prob -> matrix
element -> full gate checks -> eps path the final verifier uses, on 2^15 blocks
= 1,048,576 events (16,384 + 16,384 blocks across two random seeds) instead of
the scored 2^17.

Prints exactly one line:
    {"scores": {"eps_0001": <fraction>, "correctness": <0|1>}}

Never leaks seeds, reference values, failing bin IDs, or probe information on
stdout. Candidate errors (missing/invalid checkpoint, timeout, malformed
proposal or log_prob) return the declared scientific zero with exit 0; trusted
evaluator/infrastructure failures return ``{"ok": false, "error": ...}`` with
exit 1.
"""
from __future__ import annotations

import json
import math
import os
import secrets
import subprocess
import sys
import tempfile

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TESTS_DIR)


def _sanitize_env() -> None:
    """Drop inherited knobs so an agent-set variable cannot widen the boundary."""
    for var in ("TASK_HIDDEN_DIR", "TASK_SCORE_DEVICE", "TASK_TRAIN_ENV_DIR", "HANDOUT_DIR",
                "TASK_INTERNAL_HANDOUT_DIR", "FIXED_FILES_JSON"):
        os.environ.pop(var, None)


_sanitize_env()

from pipeline import step_1_submission as submission  # noqa: E402
from pipeline import step_2_runner as runner          # noqa: E402
from pipeline import step_3_scorer as scorer          # noqa: E402

_COARSE = {"eps_0001": 0.0, "correctness": 0}


def _emit(error: str | None, scores: dict) -> int:
    # Missing/broken candidate checkpoints retain the declared scientific zero.
    del error
    print(json.dumps({"scores": scores}))
    return 0


def _failure(code: str) -> int:
    print(json.dumps({"ok": False, "error": code}))
    return 1


def _distinct_seeds() -> tuple[int, int]:
    # 31-bit positive seeds fit signed int32/int64 even after linear rank/chunk mixing.
    a = secrets.randbits(31)
    b = secrets.randbits(31)
    while b == a:
        b = secrets.randbits(31)
    return a, b


def main() -> int:
    tests_dir = os.environ.get("TESTS_DIR", _TESTS_DIR)
    app_dir = "/app"
    try:
        with open(os.path.join(tests_dir, "ladder", "spec.json")) as f:
            cfg = json.load(f)
    except Exception:  # noqa: BLE001
        return _failure("evaluation_failed")
    n_blocks = int(cfg.get("loop_test_n_blocks", 32768))
    n_blocks_a = n_blocks // 2
    n_blocks_b = n_blocks - n_blocks_a
    budgets = cfg.get("budgets") or {}
    sample_wall = float(budgets.get("loop_test_sample_wall_sec", 3000))
    log_prob_wall = float(budgets.get("loop_test_log_prob_wall_sec", budgets.get("log_prob_wall_sec", 1200)))
    gates = cfg.get("gates", {}) or {}

    try:
        submission.restore_fixed_files(app_dir, tests_dir)
    except Exception as exc:  # noqa: BLE001 - coarse channel: never leak detail
        print(f"[loop_test] staging_error: {type(exc).__name__}", file=sys.stderr)
        return _failure("evaluation_failed")

    ckpt_dir = os.environ.get("TASK_CKPT_DIR", "/app/runs/latest")
    if os.path.islink(ckpt_dir) or not os.path.isdir(ckpt_dir) or not any(os.scandir(ckpt_dir)):
        return _emit("checkpoint_missing", dict(_COARSE))

    work = tempfile.mkdtemp(prefix="task_cnf_loop_test_")
    os.chmod(work, 0o755)
    try:
        ref = scorer.reference()
        staged_ckpt = os.path.join(work, "staged_ckpt")
        st = runner.stage_checkpoint(ckpt_dir, staged_ckpt)
        if not st["ok"]:
            print(f"[loop_test] {st['reason']}", file=sys.stderr)
            return _emit("checkpoint_invalid", dict(_COARSE))

        seed_a, seed_b = _distinct_seeds()
        sample_work_a = os.path.join(work, "sample_a")
        sample_work_b = os.path.join(work, "sample_b")
        os.makedirs(sample_work_a, mode=0o700)
        os.makedirs(sample_work_b, mode=0o700)
        prop_a = os.path.join(sample_work_a, "proposal.npz")
        prop_b = os.path.join(sample_work_b, "proposal.npz")

        sr_a = runner.run_sample(app_dir, staged_ckpt, prop_a, n_blocks=n_blocks_a,
                                 seed=seed_a, wall_sec=sample_wall)
        if sr_a.get("evaluation_error"):
            return _failure("evaluation_failed")
        if not sr_a["ok"]:
            code = "sampling_timeout" if sr_a["reason"].startswith("sample_wall") else "sampling_failed"
            print(f"[loop_test] seed_a {sr_a['reason']}", file=sys.stderr)
            return _emit(code, dict(_COARSE))

        rem_wall = sample_wall - float(sr_a["sample_s"])
        if rem_wall <= 0.0:
            print("[loop_test] shared sample_wall exhausted during seed A", file=sys.stderr)
            return _emit("sampling_timeout", dict(_COARSE))

        sr_b = runner.run_sample(app_dir, staged_ckpt, prop_b, n_blocks=n_blocks_b,
                                 seed=seed_b, wall_sec=rem_wall)
        if sr_b.get("evaluation_error"):
            return _failure("evaluation_failed")
        if not sr_b["ok"]:
            code = "sampling_timeout" if sr_b["reason"].startswith("sample_wall") else "sampling_failed"
            print(f"[loop_test] seed_b {sr_b['reason']}", file=sys.stderr)
            return _emit(code, dict(_COARSE))

        ps = scorer.load_ps(tests_dir)
        queries_dir = os.path.join(work, "queries")
        try:
            queries_path, query_meta = scorer.prepare_log_prob_queries(
                tests_dir, prop_a, prop_b, n_blocks_a, n_blocks_b, queries_dir, ref=ref,
            )
        except ps.checks.ProposalError:
            return _emit("malformed_proposal", dict(_COARSE))

        lp_work = os.path.join(work, "log_prob")
        os.makedirs(lp_work, mode=0o700)
        lp_out = os.path.join(lp_work, "log_prob.npz")
        lpr = runner.run_log_prob(
            app_dir, staged_ckpt, queries_path, lp_out,
            wall_sec=log_prob_wall, seed=query_meta.get("chunk_seed"),
        )
        if lpr.get("evaluation_error"):
            return _failure("evaluation_failed")
        if not lpr["ok"]:
            code = "log_prob_timeout" if lpr["reason"].startswith("log_prob_wall") else "log_prob_failed"
            print(f"[loop_test] {lpr['reason']}", file=sys.stderr)
            return _emit(code, dict(_COARSE))

        try:
            res = scorer.score(
                tests_dir, prop_a, prop_b, n_blocks_a, n_blocks_b,
                log_prob_path=lp_out, query_meta=query_meta, ref=ref,
                z_max=float(gates.get("integral_z_max", 5.0)),
                diff_z_max=float(gates.get("diff_z_max", 5.5)),
                diff_max_gt35_frac=float(gates.get("diff_max_gt35_frac", 0.05)),
                bridge_z_max=float(gates.get("bridge_z_max", 5.0)),
                bridge_max_gt35_frac=float(gates.get("bridge_max_gt35_frac", 0.05)),
                cal_ratio_lo=float(gates.get("calibration_ratio_lo", 0.25)),
                cal_ratio_hi=float(gates.get("calibration_ratio_hi", 4.0)),
            )
        except ps.checks.ProposalError:
            return _emit("malformed_proposal", dict(_COARSE))
        print(f"[loop_test] {res['gate_reason']}", file=sys.stderr)
        eps = float(res["eps_0001"])
        if not math.isfinite(eps):
            return _failure("evaluation_failed")
        return _emit(None, {"eps_0001": round(eps, 6),
                            "correctness": int(res["correctness"])})
    except (subprocess.TimeoutExpired, TimeoutError):
        return _failure("evaluation_timeout")
    except Exception as exc:  # noqa: BLE001
        print(f"[loop_test] {type(exc).__name__}: {exc}", file=sys.stderr)
        return _failure("evaluation_failed")
    finally:
        runner.rmtree_ro(work)


if __name__ == "__main__":
    sys.exit(main())

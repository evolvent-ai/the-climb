#!/usr/bin/env python3
"""loop-test backend for mlp (coarse mid-run feedback).

Run by the co-resident oracle daemon as root against the agent's /app
(TASK_APP_DIR, default /app; the max_tests=10 budget lives in the daemon).
Pipeline (shared steps — same machine as verify.py with a different last
step):
  step_1  hash-gate the frozen backbone files (task.toml [files].fixed)
          against the pristine copies in tests/_handout/;
  step_2a probe the DECLARED design against the mechanical MLP-block
          contract (position-wise, block-local, deterministic, train==eval;
          pipeline/contract_probe.py) -> `contract` rejection;
  step_3  enforce the caps recorded in the submitted run's harness-written
          meta.json / log.jsonl, then score the SUBMITTED checkpoint on the
          hidden test slice via the frozen climb.eval_bpb (plain subprocess,
          offline).

Deliberate asymmetry with verify.py: loop-test scores the submitted artifact
DIRECTLY — no rebuild — because the Design-B rebuild is a multi-hour 8-GPU
pretraining run. loop-test is the fast iteration signal; the final verifier
retrains the declared recipe from scratch and is the only authoritative,
anti-memorization path.

Coarse output contract: stdout carries EXACTLY one JSON line (the last line is
what the daemon parses):
    pass:      {"scores": {"bpb_test": <float>}}            lower is better
    failure:   {"ok": false, "error": "<fixed code>"}      exit 1
Known submission rejections use invalid_submission; typed deadlines use
evaluation_timeout. Other incomplete evaluations, including missing or
nonfinite declared metrics, use evaluation_failed. Private rejection details
stay on stderr; the call is charged by the daemon in every case.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TESTS_DIR)

from pipeline import step_1_submission as submission  # noqa: E402
from pipeline import step_2_runner as runner  # noqa: E402
from pipeline import step_3_scorer as scorer  # noqa: E402


def _sanitize_env() -> None:
    """Drop the eval-dir override inherited from the daemon env unless the
    internal selfcheck flag is set, so it can never redirect scoring."""
    if os.environ.get("TASK_INTERNAL_ALLOW_ALT_EVAL") != "1":
        os.environ.pop("TASK_HIDDEN_EVAL_DIR", None)


def _emit(bpb: float | None, reason: str = "") -> int:
    if bpb is None:
        print(f"[loop-test] rejected: {reason}", file=sys.stderr)
        if reason == "infer_wall":
            error_code = "evaluation_timeout"
        elif reason in {"backbone_hash", "budget", "params", "contract", "declaration",
                        "no_submission", "no_checkpoint"}:
            error_code = "invalid_submission"
        else:
            error_code = "evaluation_failed"
        print(json.dumps({"ok": False, "error": error_code}))
        return 1
    if type(bpb) not in (int, float) or not math.isfinite(bpb):
        print("[loop-test] missing or nonfinite feedback metric", file=sys.stderr)
        print(json.dumps({"ok": False, "error": "evaluation_failed"}))
        return 1
    print(json.dumps({"scores": {"bpb_test": round(bpb, 5)}}, allow_nan=False))
    return 0


def main() -> int:
    _sanitize_env()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    tests_dir = os.environ.get("TESTS_DIR", _TESTS_DIR)
    app_dir = os.environ.get("TASK_APP_DIR") or os.environ.get("APP_DIR") or "/app"

    try:
        bad = submission.check_frozen(app_dir, tests_dir)
        if bad:
            return _emit(None, "backbone_hash")
        run_dir = scorer.find_run_dir(app_dir)
        if run_dir is None:
            return _emit(None, "no_submission")
        code = scorer.check_caps(run_dir, tests_dir)
        if code:
            return _emit(None, code)
        # mechanical MLP-block contract on the DECLARED design (same probe
        # as verify.py; the agent's own /app tree is the import root here)
        meta = scorer.read_json(os.path.join(run_dir, "meta.json")) or {}
        cfg = meta.get("config") if isinstance(meta.get("config"), dict) else {}
        model_cfg = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
        try:
            mlp_spec, mlp_json = runner.resolve_design(model_cfg)
        except RuntimeError:
            return _emit(None, "declaration")
        try:
            seed = int(cfg.get("seed", 1))
        except (TypeError, ValueError):
            seed = 1
        src_dir = submission.collect_sources(app_dir, tests_dir)
        ok, code, detail = runner.run_contract(src_dir, tests_dir, mlp=mlp_spec,
                                               mlp_json=mlp_json, seed=seed)
        if not ok:
            print(f"[loop-test] probe rejected ({code or 'contract'}): {detail}", file=sys.stderr)
            return _emit(None, code or "contract")
        bpb, reason = scorer.score_bpb(run_dir, src_dir, tests_dir)
    except (TimeoutError, subprocess.TimeoutExpired) as exc:
        print(f"[loop-test] grader error: {type(exc).__name__}", file=sys.stderr)
        print(json.dumps({"ok": False, "error": "evaluation_timeout"}))
        return 1
    except Exception as exc:  # noqa: BLE001 — coarse channel: never surface detail
        print(f"[loop-test] grader error: {type(exc).__name__}", file=sys.stderr)
        return _emit(None, "grader_error")
    if bpb is None:
        return _emit(None, reason or "eval_failed")
    return _emit(bpb)


if __name__ == "__main__":
    sys.exit(main())

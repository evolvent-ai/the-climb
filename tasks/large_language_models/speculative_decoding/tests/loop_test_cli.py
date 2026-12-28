#!/usr/bin/env python3
"""loop-test backend for speculative_decoding (coarse mid-run feedback).

Run by the co-resident oracle daemon as root against the agent's /app. Same
pipeline as verify.py with a different last step: hash-gate the frozen
harness, enforce the caps recorded in the SUBMITTED run's harness-written
meta.json / log.jsonl, then score the SUBMITTED checkpoint on the hidden
prompt split with the frozen evaluator (harness-owned sampling).

Deliberate asymmetry with verify.py: loop-test scores the submitted artifact
directly — no rebuild — because the Design-B rebuild is a multi-hour 8-GPU
training run. loop-test is the fast iteration signal; the final verifier
retrains from scratch and is the only authoritative, anti-memorization path.

Coarse output contract: stdout carries EXACTLY one JSON line (the daemon
parses the last line):
    pass:      {"scores": {"tau_macro": <float>, "<benchmark>": <float>, ...}}
    rejection: {"scores": {"tau_macro": null}, "reason": "<code>"}
    failure:   {"ok": false, "error": "<fixed code>"}      exit 1
Published rejection codes: frozen_hash | budget | params | step_time |
shape_contract | eval_wall. Missing submissions/checkpoints use
invalid_submission; typed deadlines use evaluation_timeout; other incomplete
evaluations use evaluation_failed. Per-benchmark
mean tau over >= 15 prompts is the contributor-specified breakdown; nothing
per-prompt and nothing about the hidden prompts' content is ever printed.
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
from pipeline import step_3_scorer as scorer  # noqa: E402


def _sanitize_env() -> None:
    if os.environ.get("TASK_INTERNAL_ALLOW_ALT_EVAL") != "1":
        os.environ.pop("TASK_HIDDEN_PROMPTS_DIR", None)


def _emit(tau, rows=None, reason: str = "") -> int:
    if tau is None:
        print(f"[loop-test] rejected: {reason}", file=sys.stderr)
        if reason in {"frozen_hash", "budget", "params", "step_time", "shape_contract", "eval_wall"}:
            print(json.dumps({"scores": {"tau_macro": None}, "reason": reason}))
            return 0
        error_code = "invalid_submission" if reason in {"no_submission", "no_checkpoint"} else "evaluation_failed"
        print(json.dumps({"ok": False, "error": error_code}))
        return 1
    if (type(tau) not in (int, float) or not math.isfinite(tau)
            or not isinstance(rows, dict) or set(rows) != set(scorer.BENCHMARKS)
            or any(type(value) not in (int, float) or not math.isfinite(value)
                   for value in rows.values())):
        print("[loop-test] incomplete or nonfinite feedback metrics", file=sys.stderr)
        print(json.dumps({"ok": False, "error": "evaluation_failed"}))
        return 1
    scores = {"tau_macro": round(tau, 4)}
    scores.update({name: round(value, 4) for name, value in rows.items()})
    print(json.dumps({"scores": scores}, allow_nan=False))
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
            return _emit(None, reason="frozen_hash")
        try:
            submission.package_files(app_dir)      # known source-package shape rejection
        except RuntimeError as exc:
            print(f"[loop-test] invalid package: {exc}", file=sys.stderr)
            print(json.dumps({"ok": False, "error": "invalid_submission"}))
            return 1
        run_dir = scorer.find_run_dir(app_dir)
        if run_dir is None:
            return _emit(None, reason="no_submission")
        code = scorer.check_caps(run_dir, tests_dir)
        if code:
            return _emit(None, reason=code)
        tau, reason, extra = scorer.score_tau(run_dir, app_dir, tests_dir)
    except (TimeoutError, subprocess.TimeoutExpired) as exc:
        print(f"[loop-test] grader error: {type(exc).__name__}", file=sys.stderr)
        print(json.dumps({"ok": False, "error": "evaluation_timeout"}))
        return 1
    except Exception as exc:  # noqa: BLE001 — coarse channel: never surface detail
        print(f"[loop-test] grader error: {type(exc).__name__}", file=sys.stderr)
        return _emit(None, reason="grader_error")
    if tau is None:
        return _emit(None, reason=reason or "eval_failed")
    return _emit(tau, (extra or {}).get("rows"))


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Coarse feedback from the same fresh-training pipeline as final verification."""
import contextlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline.evaluation import evaluate_submission


def main():
    if os.environ.get("TASK_INTERNAL_ALLOW_ALT_EVAL") != "1":
        os.environ.pop("TASK_HIDDEN_EVAL_DIR", None)
    tests_dir = os.environ.get("TESTS_DIR", str(Path(__file__).resolve().parent))
    app_dir = os.environ.get("TASK_APP_DIR") or os.environ.get("APP_DIR") or "/app"
    public_rejections = {
        "backbone_config", "backbone_hash", "budget", "causality", "infer_wall",
        "n_layer", "params", "state_contract", "step_time", "train_wall",
    }
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = evaluate_submission(app_dir, tests_dir)
        score = result.get("bpb_test") if result.get("correctness") else None
        if score is None:
            reason = result.get("reason", "grader_error")
            print(f"loop-test rejected: {reason}", file=sys.stderr)
            if reason in public_rejections:
                print(json.dumps({"scores": {"bpb_test": None}, "reason": reason}))
                return 0
            if reason in {"train_wall", "infer_wall"}:
                error_code = "evaluation_timeout"
            elif reason in {"backbone_hash", "declaration", "seed", "batch_split",
                            "budget", "params", "no_submission", "no_checkpoint"}:
                error_code = "invalid_submission"
            else:
                error_code = "evaluation_failed"
            print(json.dumps({"ok": False, "error": error_code}))
            return 1
        if type(score) not in (int, float) or not math.isfinite(score):
            raise ValueError("missing or nonfinite feedback metric")
    except (TimeoutError, subprocess.TimeoutExpired) as error:
        print(f"loop-test failed: {type(error).__name__}", file=sys.stderr)
        print(json.dumps({"ok": False, "error": "evaluation_timeout"}))
        return 1
    except Exception as error:
        print(f"loop-test failed: {type(error).__name__}", file=sys.stderr)
        print(json.dumps({"ok": False, "error": "evaluation_failed"}))
        return 1
    print(json.dumps({"scores": {"bpb_test": score}}, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

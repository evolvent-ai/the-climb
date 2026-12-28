#!/usr/bin/env python3
"""Final train_reproduce verifier: the shared pipeline retrains captured source
under the fixed task protocol, then maps its fresh score to signed references.
The submitted checkpoint is never used. loop-test runs the identical pipeline.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import traceback

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TESTS_DIR)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pipeline import step_1_submission as submission  # noqa: E402
from pipeline import step_2_runner as runner  # noqa: E402
from pipeline import step_3_scorer as scorer  # noqa: E402

_FAIL = {
    "reward": 0.0, "correctness": 0,
    "refs_available": 0, "refs_monotonic": 0,
    "l1_clear": 0, "l2_clear": 0, "l3_clear": 0,
    "ladder_progress": 0.0, "horizon_index": 0.0,
}


def _atomic_json(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _write_reward(log_dir: str, detail: dict) -> None:
    """reward.json carries ONLY the scalar (harbor's Mean metric needs exactly
    one key); the breakdown + rejection reason go to reward_detail.json."""
    os.makedirs(log_dir, exist_ok=True)
    out = {}
    for k, v in detail.items():
        if isinstance(v, bool):
            out[k] = int(v)
        elif isinstance(v, int):
            out[k] = v
        elif isinstance(v, float) and math.isfinite(v):
            out[k] = v
    if isinstance(detail.get("reason"), str) and detail["reason"]:
        out["reason"] = detail["reason"][:64]
    _atomic_json(os.path.join(log_dir, "reward.json"),
                 {"reward": float(out.get("reward", 0.0))})
    _atomic_json(os.path.join(log_dir, "reward_detail.json"), out)


def _fail(log_dir: str, reason: str, **extra) -> None:
    """Write the all-zero reward with the fail-closed reason and exit 0."""
    print(f"FAIL: {reason}", file=sys.stderr)
    detail = dict(_FAIL)
    detail["reason"] = reason
    detail.update(extra)
    _write_reward(log_dir, detail)
    sys.exit(0)


def _load_rungs(tests_dir: str) -> dict:
    """Return only explicitly eligible records from the uniform ladder schema."""
    sys.path.insert(0, os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"))
    from metadata import load_metadata

    out = {rung: None for rung in ("l1", "l2", "l3", "l4")}
    for rung in out:
        try:
            meta = load_metadata(Path(tests_dir) / "ladder" / rung / "meta.yaml")
            score = meta["score"]
            if score["eligible"]:
                out[rung] = float(score["value"])
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return out


def _ladder_reward(bpb: float, spec: dict, rungs: dict) -> dict:
    """Map bpb_test onto the precomputed ladder. direction="lower": an
    artifact reaches a rung when bpb <= rung_value + tie_tolerance."""
    tau_raw = spec.get("tie_tolerance")
    tau = None
    if isinstance(tau_raw, (int, float)) and math.isfinite(float(tau_raw)) and float(tau_raw) >= 0:
        tau = float(tau_raw)
    direction_ok = spec.get("direction") == "lower"
    l1, l2, l3, l4 = rungs["l1"], rungs["l2"], rungs["l3"], rungs["l4"]

    signed3 = all(v is not None for v in (l1, l2, l3))
    # Monotonic for lower-is-better: strictly decreasing bpb beyond tau.
    monotonic = bool(signed3 and tau is not None
                     and (l1 - l2) > tau and (l2 - l3) > tau)
    refs_available = bool(signed3 and tau is not None and monotonic and direction_ok
                          and not spec.get("release_blocked", False))

    def _clear(rung_val) -> int:
        return 1 if (refs_available and bpb <= rung_val + tau) else 0

    l1c = _clear(l1) if refs_available else 0
    l2c = _clear(l2) if refs_available else 0
    l3c = _clear(l3) if refs_available else 0
    ladder_progress = float(l1c + l2c + l3c)

    horizon_index = 0.0
    if l3c and l4 is not None and l3 is not None and l4 < l3:
        gamma_raw = (spec.get("horizon") or {}).get("gamma")
        gamma = 1.0
        if isinstance(gamma_raw, (int, float)) and math.isfinite(float(gamma_raw)) and float(gamma_raw) > 0:
            gamma = float(gamma_raw)
        frac = (l3 - bpb) / (l3 - l4)
        horizon_index = max(0.0, min(1.0, frac)) ** gamma

    reward = ladder_progress + horizon_index

    def _r(x):
        return round(float(x), 5) if isinstance(x, (int, float)) and math.isfinite(float(x)) else None

    out = {
        "reward": round(reward, 4),
        "l1_clear": l1c, "l2_clear": l2c, "l3_clear": l3c,
        "ladder_progress": round(ladder_progress, 4),
        "horizon_index": round(horizon_index, 4),
        "refs_available": int(refs_available),
        "refs_monotonic": int(monotonic),
    }
    for key, val in (("l1_metric", l1), ("l2_metric", l2),
                     ("l3_metric", l3), ("l4_metric", l4),
                     ("tie_tolerance", tau)):
        r = _r(val)
        if r is not None:
            out[key] = r
    return out


def main() -> None:
    from pipeline.evaluation import evaluate_submission
    tests_dir = os.environ.get("TESTS_DIR", _TESTS_DIR)
    log_dir = os.environ.get("LOG_DIR", "/logs/verifier")
    app_dir = os.environ.get("APP_DIR") or os.environ.get("TASK_APP_DIR") or "/app"
    spec = scorer.load_spec(tests_dir)
    if spec.get("release_blocked", False):
        _fail(log_dir, "release_blocked")
    result = evaluate_submission(app_dir, tests_dir, diagnostic_log_dir=log_dir)
    if not result.get("correctness"):
        _fail(log_dir, result.get("reason", "grader_error"), train_wall_sec=result.get("train_wall_sec", 0.))
    detail = _ladder_reward(result["bpb_test"], spec, _load_rungs(tests_dir))
    detail.update(result)
    _write_reward(log_dir, detail)
    print(f"reward written: {detail['reward']}, bpb_test={detail['bpb_test']}", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 — fail closed on any unexpected error
        log_dir = os.environ.get("LOG_DIR", "/logs/verifier")
        print(f"FATAL: verify crashed: {exc!r}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        detail = dict(_FAIL)
        detail["reason"] = "verify_crash"
        _write_reward(log_dir, detail)
        sys.exit(0)

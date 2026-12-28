#!/usr/bin/env python3
"""Fail-closed final verifier for adaptive conformal discovery."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path


_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TESTS_DIR)

import time
from evaluator import TESTS, evaluate_candidate, summary, atomic_json
from release import load_release, reference_sources


def segment(value: float, left: float, right: float) -> float:
    if not right > left:
        raise ValueError("non-monotone reference interval")
    return max(0.0, min(1.0, (value - left) / (right - left)))


def reward_curve(metric: float, references: dict, spec: dict) -> tuple[float, float]:
    baseline, l1, l2, l3 = (references[rung] for rung in ("baseline", "L1", "L2", "L3"))
    if metric < l1:
        progress = segment(metric, baseline, l1)
    elif metric < l2:
        progress = 1 + segment(metric, l1, l2)
    elif metric < l3:
        progress = 2 + segment(metric, l2, l3)
    else:
        progress = 3.0
    horizon = segment(metric, l3, spec["horizon"]["value"]) ** spec["horizon"]["gamma"]
    return progress, horizon


def write_result(directory: Path, detail: dict, receipt=None, groups: dict | None = None):
    payload = {key: value for key, value in detail.items()
               if isinstance(value, (int, float)) and math.isfinite(float(value))}
    if groups:
        payload["cell_summary"] = {
            cell: {
                key: value[key]
                for key in ("n", "fdr", "fdr_upper", "power", "rejected")
                if key in value
            }
            for cell, value in sorted(groups.items())
        }
    atomic_json(directory / "reward.json", {"reward": payload.get("reward", 0.0)}, private=False)
    atomic_json(directory / "reward_detail.json", payload, private=False)
    if receipt is not None:
        atomic_json(directory / "evaluation_receipt.json", receipt, private=False)


def main() -> None:
    started = time.monotonic()
    log = Path(os.environ.get("LOG_DIR", "/logs/verifier"))
    references_ready = False
    try:
        import subprocess
        if Path("/usr/local/bin/loop-test").exists():
            subprocess.run(["/usr/local/bin/loop-test", "drain"], check=True, timeout=120)
        spec = json.loads((TESTS / "ladder/spec.json").read_text())
        try:
            release = load_release(TESTS, spec, reference_sources(TESTS))
        except ValueError:
            if not spec.get("release_blocked"):
                raise
            release = None
        if release is not None:
            atomic_json(log / "reference_binding.json", release["reference_binding"], private=False)
            references_ready = True
        result = evaluate_candidate(audit_path=str(TESTS / "private/final-evaluation.json"), phase="final")
        score = result["score"]
        metric = score["metric"]
        detail = {"agent_metric": metric,
                  "validity": score["validity"], "power": score["power"], "worst_power": score["worst_power"],
                  "stability": score["stability"], "nominal_upper_certified": score["nominal_upper_certified"],
                  "correctness": 1, "complete_evaluation_wall_sec": result["receipt"]["complete_evaluation_wall_sec"],
                  "complete_verifier_wall_sec": time.monotonic() - started, "cases": score["executions"]}
        if release is None:
            detail.update(reward=0.0, refs_available=0, refs_monotonic=0, reference_failed=1,
                          release_blocked=1, l1_clear=0, l2_clear=0, l3_clear=0)
            write_result(log, detail, result["receipt"], groups=score.get("groups"))
            print(json.dumps(detail, sort_keys=True), file=sys.stderr)
            return
        references = release["scores"]
        if summary(result)["input_fingerprint_sha256"] != release["formal_input_fingerprint_sha256"]:
            raise RuntimeError("candidate inputs differ from the signed reference panel")
        progress, horizon = reward_curve(metric, references, spec)
        detail.update({"reward": round(progress + horizon, 6),
                       "baseline_metric": references["baseline"], "l1_metric": references["L1"],
                       "l2_metric": references["L2"], "l3_metric": references["L3"],
                       "ladder_progress": progress, "horizon_index": horizon,
                       "refs_available": 1, "refs_monotonic": 1, "reference_failed": 0,
                       "release_blocked": 0,
                       **{f"{rung.lower()}_clear": int(metric > references[rung] + spec["tie_tolerance"])
                          for rung in ("L1", "L2", "L3")}})
        write_result(log, detail, result["receipt"], groups=score.get("groups"))
        atomic_json(log / "ladder_receipt.json", {"mode": "precomputed", "scores": references,
                    "signature_sha256": spec["signing"]["sha256"]}, private=False)
        print(json.dumps(detail, sort_keys=True), file=sys.stderr)
    except Exception as exc:
        elapsed = time.monotonic() - started
        failure = {"status": "failed", "error_type": type(exc).__name__}
        audit = TESTS / "private/final-evaluation.json"
        if not audit.exists():
            atomic_json(audit, {**failure, "wall_sec": elapsed,
                                "wall_scope": "complete_verifier"})
        write_result(log, {"reward": 0.0, "reference_failed": int(not references_ready), "correctness": 0,
                           "complete_verifier_wall_sec": elapsed}, failure)
        print(f"verification failed: {type(exc).__name__}: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()

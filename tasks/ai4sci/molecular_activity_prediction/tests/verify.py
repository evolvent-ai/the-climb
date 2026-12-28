#!/usr/bin/env python3
"""Reproduce training from source and score the new model on the frozen pool."""
from pathlib import Path
import sys

GRADER = Path(__file__).resolve().parent
sys.path.insert(0, str(GRADER))

from common import EvaluationError, json_write
from ladder_reward import reward_for
from pipeline.workflow import evaluate


def main(*, logs: Path = Path("/logs/verifier")) -> int:
    logs.mkdir(parents=True, exist_ok=True)
    receipt = GRADER / "last_final_receipt.json"
    receipt.unlink(missing_ok=True)
    (GRADER / "last_failure.json").unlink(missing_ok=True)
    (GRADER / "last_reward_details.json").unlink(missing_ok=True)
    json_write(logs / "reward.json", {"reward": 0.0})
    try:
        result = evaluate(Path("/app"), mode="final", grader_dir=GRADER, receipt_path=receipt)
        reward = reward_for(result["metrics"]["r2"], GRADER)
        json_write(GRADER / "last_reward_details.json", reward)
        json_write(logs / "reward.json", {
            "reward": reward["reward"],
            "r2": result["metrics"]["r2"],
            "ladder_progress": reward["ladder_progress"],
            "horizon_index": reward["horizon_index"],
            "l1_clear": int(reward["l1_clear"]),
            "l2_clear": int(reward["l2_clear"]),
            "l3_clear": int(reward["l3_clear"]),
        })
        print(f"[ionizable_tp] final status: {reward['status']}")
        return 0
    except EvaluationError as exc:
        receipt.unlink(missing_ok=True)
        json_write(GRADER / "last_failure.json", {"status": exc.code})
        print(f"[ionizable_tp] {exc.code}", file=sys.stderr)
    except Exception:
        receipt.unlink(missing_ok=True)
        json_write(GRADER / "last_failure.json", {"status": "verification_error"})
        print("[ionizable_tp] verification_error", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Reproduce training from source and score the new model on the frozen pool."""
from pathlib import Path
import sys

GRADER = Path(__file__).resolve().parent
sys.path.insert(0, str(GRADER))
sys.path.insert(0, "/opt/task_infra")
from ladder_scoring import score_detail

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
        json_write(logs / "reward_detail.json", {
            **reward, "r2": result["metrics"]["r2"], "correctness": 1,
        })
        json_write(logs / "reward.json", {"reward": reward["reward"]})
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
    json_write(logs / "reward_detail.json", score_detail({"reward": 0.0, "correctness": 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

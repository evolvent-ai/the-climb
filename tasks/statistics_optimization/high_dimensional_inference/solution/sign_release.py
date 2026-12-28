#!/usr/bin/env python3
"""Sign source-rerun references with the shared release validator."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> None:
    task = Path(__file__).resolve().parents[1]
    signer = task.parents[2] / "infra" / "sign_rerun_ladder.py"
    plan = task / "tests" / "ladder" / "artifacts" / (
        "quality-v2-hd-cpu16-repaired-nodewise-catoni-v1-plan-v1.json"
    )
    os.execv(
        sys.executable,
        [sys.executable, str(signer), str(task), "--audit-plan", str(plan), *sys.argv[1:]],
    )


if __name__ == "__main__":
    main()

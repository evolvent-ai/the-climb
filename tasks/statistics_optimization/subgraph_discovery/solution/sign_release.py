#!/usr/bin/env python3
"""Forward Subgraph release signing with the current frozen audit plan."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]


def main() -> None:
    arguments = sys.argv[1:]
    if not any(
        argument == "--audit-plan" or argument.startswith("--audit-plan=")
        for argument in arguments
    ):
        spec = json.loads((TASK / "tests" / "ladder" / "spec.json").read_text(encoding="utf-8"))
        plan = TASK / "tests" / spec["release_evidence"]["plan"]["file"]
        arguments = ["--audit-plan", str(plan), *arguments]
    signer = TASK.parents[2] / "infra" / "sign_rerun_ladder.py"
    os.execv(sys.executable, [sys.executable, str(signer), str(TASK), *arguments])


if __name__ == "__main__":
    main()

"""Editable solution module for the ConStellaration task.

Contract (see the fixed interface.py):

    def solve(config: dict) -> dict

Return the full submission document {"p2_boundary": ..., "p3_boundaries": [...]}.
The fixed interface strictly normalizes whatever you return (all-or-nothing)
and writes the canonical /app/submission.json.

This starter just loads the JSON file named by config["submission_path"]
(default: submission.json beside this file), so hand-editing
/app/submission.json keeps working exactly as before. Replace this file with
your own boundary-design pipeline; put its parameters in /app/config.yaml.
"""
from __future__ import annotations

import os
from typing import Any

from interface import load_and_normalize

_APP_DIR = os.path.dirname(os.path.abspath(__file__))


def solve(config: dict[str, Any]) -> dict:
    path = str(config.get("submission_path") or "submission.json")
    if not os.path.isabs(path):
        path = os.path.join(_APP_DIR, path)
    return load_and_normalize(path)

#!/usr/bin/env python3
"""Provision one high-entropy private final-panel root for a new release."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK / "tests"))

import final_panel  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=TASK / "tests" / "private" / final_panel.PANEL_FILENAME,
    )
    parser.add_argument("--acknowledge-new-panel-version", action="store_true")
    args = parser.parse_args()
    if not args.acknowledge_new_panel_version:
        parser.error(
            "refusing to replace a declared panel; restore it from the secret "
            "store or acknowledge a new version"
        )
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    output.parent.chmod(0o700)
    record = final_panel.panel_record(secrets.token_hex(32))
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
    descriptor = os.open(output, flags, 0o600)
    try:
        encoded = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("ascii")
        os.write(descriptor, encoded)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    print(
        f"provisioned {record['panel_version']} at {output}; "
        f"fingerprint={record['fingerprint_sha256']}"
    )
    print("back up this exact JSON and update every pinned fingerprint")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

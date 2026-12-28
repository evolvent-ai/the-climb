#!/usr/bin/env python3
"""Provision private release-audit roots and their public fingerprints."""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
from pathlib import Path

SCHEMA_VERSION = 1
AUDIT_VERSION = "frontierstats-covariate-shift-cit-l2-audit-v4-independent-seeds"
AUDIT_MANIFEST_FILENAME = "audit_roots_v4.json"
DOMAIN = b"frontierstats-covariate-shift-cit-l2-audit-root-v4-independent-seeds\0"
ROOT_COUNT = 5


def _fingerprint(root: str) -> str:
    return hashlib.sha256(DOMAIN + bytes.fromhex(root)).hexdigest()


def _write_new(path: Path, value: dict, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to replace {path}")
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="ascii",
    )
    path.chmod(mode)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--private-output", type=Path, required=True)
    parser.add_argument("--public-output", type=Path, required=True)
    args = parser.parse_args()
    roots = [secrets.token_hex(16) for _ in range(ROOT_COUNT)]
    private = {
        "schema_version": SCHEMA_VERSION,
        "audit_version": AUDIT_VERSION,
        "roots": roots,
    }
    public = {
        "schema_version": SCHEMA_VERSION,
        "audit_version": AUDIT_VERSION,
        "root_fingerprints_sha256": [_fingerprint(root) for root in roots],
    }
    _write_new(args.private_output.resolve(), private, 0o600)
    _write_new(args.public_output.resolve(), public, 0o644)
    print(f"provisioned {ROOT_COUNT} private audit roots")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Merge independently executed one-root calibration reports."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
AUDIT_MANIFEST = TASK / "solution" / "audit_roots_v11_r2.json"

HEADER_KEYS = {
    "schema_version",
    "task",
    "execution_protocol",
    "scoring_mode",
    "complete",
    "image_digest_sha256",
    "generator_revision_sha256",
    "validity_reference_sha256",
    "handout_tree_sha256",
    "scoring_tree_sha256",
    "final_panel_loader_sha256",
    "protocol_sha256",
    "calibration_runner_sha256",
    "baseline_source_sha256",
    "l1_source_sha256",
    "l2_source_sha256",
    "l3_source_sha256",
    "baseline_bundle_sha256",
    "l1_bundle_sha256",
    "l2_bundle_sha256",
    "l3_bundle_sha256",
}


def _read(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain one JSON object")
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.inputs) != 5:
        parser.error("exactly five one-root reports are required")
    reports = [_read(path) for path in args.inputs]
    header = {key: reports[0].get(key) for key in HEADER_KEYS}
    if (
        header["schema_version"] != 1
        or header["task"] != "frontierstats-shift-robust-cit"
        or header["execution_protocol"] != "production_jailed_reference_calibration"
        or header["scoring_mode"] != "strict_reference"
    ):
        raise ValueError("unsupported calibration report header")
    rows = []
    for report in reports:
        if {key: report.get(key) for key in HEADER_KEYS} != header:
            raise ValueError("calibration report headers do not match")
        report_rows = report.get("rows")
        if not isinstance(report_rows, list) or len(report_rows) != 1:
            raise ValueError("each input must contain exactly one root")
        row = report_rows[0]
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("audit_root_index"), int)
            or not isinstance(row.get("audit_root_fingerprint_sha256"), str)
        ):
            raise ValueError("audit row is missing its root fingerprint")
        rows.append(row)
    manifest = _read(AUDIT_MANIFEST)
    expected = manifest.get("root_fingerprints_sha256")
    rows.sort(key=lambda row: row["audit_root_index"])
    if (
        manifest.get("schema_version") != 1
        or manifest.get("audit_version") != "frontierstats-cit-v5-audit-v2"
        or [row["audit_root_index"] for row in rows] != list(range(5))
        or [row["audit_root_fingerprint_sha256"] for row in rows] != expected
    ):
        raise ValueError("audit roots do not match the frozen public manifest")
    merged = {
        **header,
        "audit_version": manifest["audit_version"],
        "audit_manifest_sha256": hashlib.sha256(
            AUDIT_MANIFEST.read_bytes()
        ).hexdigest(),
        "rows": rows,
    }
    encoded = json.dumps(merged, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

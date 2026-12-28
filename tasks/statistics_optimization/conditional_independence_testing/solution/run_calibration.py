#!/usr/bin/env python3
"""Measure frozen references through the complete production candidate jail."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import uuid

TASK = Path(__file__).resolve().parents[1]
DEFAULT_TESTS = (
    Path(__file__).resolve().parent
    if (Path(__file__).resolve().parent / "final_panel.py").exists()
    else TASK / "tests"
)
TESTS = Path(os.environ.get("TASK_CALIBRATION_TESTS_DIR", DEFAULT_TESTS)).resolve()
sys.path.insert(0, str(TESTS))

import final_panel
from evaluation_contract import protocol_binding, sha256
from evaluator import evaluate_candidate, write_receipt
from reference_artifacts import install_reference, reference_manifest

AUDIT_VERSION = "frontierstats-cit-v5-audit-v2"
AUDIT_FINGERPRINT_DOMAIN = b"frontierstats-cit-audit-root-v11\0"
METHODS = ("baseline", "L1", "L2", "L3")


def _tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    ):
        relative = path.relative_to(root).as_posix().encode()
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _load_audit_roots(path: Path) -> list[tuple[int, str, int]]:
    value = json.loads(path.read_text())
    roots = value.get("roots", [])
    if (
        value.get("schema_version") != 1
        or value.get("audit_version") != AUDIT_VERSION
        or len(roots) != 5
    ):
        raise ValueError("private audit-root artifact has the wrong schema")
    rows = []
    for index, root in enumerate(roots):
        if not isinstance(root, str) or len(root) != 32:
            raise ValueError("audit roots require 128-bit hex")
        fingerprint = hashlib.sha256(
            AUDIT_FINGERPRINT_DOMAIN + bytes.fromhex(root)
        ).hexdigest()
        rows.append((index, fingerprint, int(root, 16)))
    if len({r[1] for r in rows}) != 5:
        raise ValueError("audit roots must be distinct")
    return rows


def _app(method: str) -> tempfile.TemporaryDirectory:
    app = tempfile.TemporaryDirectory(prefix="frontierstats_reference_")
    Path(app.name).chmod(0o755)
    install_reference(TESTS, method, Path(app.name))
    return app


def current_hashes() -> dict:
    spec = json.loads((TESTS / "ladder/spec.json").read_text())
    result = {
        "protocol_sha256": protocol_binding(TESTS, spec)["sha256"],
        "generator_revision_sha256": sha256(TESTS / "hidden_generator.py"),
        "validity_reference_sha256": sha256(TESTS / "validity_reference.json"),
        "handout_tree_sha256": _tree_sha256(TESTS / "_handout"),
        "scoring_tree_sha256": _tree_sha256(TESTS / "pipeline"),
        "final_panel_loader_sha256": sha256(TESTS / "final_panel.py"),
        "calibration_runner_sha256": sha256(Path(__file__)),
        "baseline_source_sha256": sha256(TESTS / "_handout/candidate.py"),
    }
    result.update(
        {
            f"{r.lower()}_source_sha256": sha256(
                TESTS / "_solution" / r / "candidate.py"
            )
            for r in METHODS[1:]
        }
    )
    result.update(
        {
            f"{r.lower()}_bundle_sha256": reference_manifest(TESTS, r)["source_sha256"]
            for r in METHODS
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-panel-file", type=Path)
    parser.add_argument("--private-audit-roots-file", type=Path)
    parser.add_argument("--audit-index", type=int)
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--timeout", type=float, default=5400.0)
    parser.add_argument("--image-digest-sha256", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = TESTS / "private/calibration" / (uuid.uuid4().hex + ".json")
    if os.geteuid() != 0:
        raise PermissionError(
            "release calibration requires the production candidate jail"
        )
    spec = json.loads((TESTS / "ladder/spec.json").read_text())
    if args.timeout != spec["time_limit_sec"]:
        raise ValueError("reference and candidate wall budgets must match")
    methods = args.methods.split(",")
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise ValueError("invalid reference selection")
    panels = []
    if bool(args.private_panel_file) == bool(args.private_audit_roots_file):
        raise ValueError("choose exactly one fixed panel or audit root artifact")
    if args.private_panel_file:
        panel = final_panel.load_release_panel(args.private_panel_file.resolve())
        panels.append(
            (
                {
                    "panel_version": panel.version,
                    "panel_fingerprint_sha256": panel.fingerprint_sha256,
                },
                panel,
            )
        )
    else:
        roots = _load_audit_roots(args.private_audit_roots_file.resolve())
        if args.audit_index is not None:
            if args.audit_index not in range(5):
                raise ValueError("invalid audit index")
            roots = [roots[args.audit_index]]
        for index, fingerprint, seed in roots:
            panel = final_panel.ReleasePanel(
                AUDIT_VERSION,
                final_panel.SUITE_VERSION,
                seed.to_bytes(32, "big"),
                fingerprint,
            )
            panels.append(
                (
                    {
                        "audit_version": AUDIT_VERSION,
                        "audit_root_index": index,
                        "audit_root_fingerprint_sha256": fingerprint,
                    },
                    panel,
                )
            )
    report = {
        "schema_version": 1,
        "task": "frontierstats-shift-robust-cit",
        "execution_protocol": "production_jailed_reference_calibration",
        "scoring_mode": "strict_reference",
        "image_digest_sha256": args.image_digest_sha256,
        **current_hashes(),
        "rows": [],
    }
    for panel_index, (identity, panel) in enumerate(panels):
        row = dict(identity)
        for name in methods:
            with _app(name) as app:
                receipt = evaluate_candidate(
                    app,
                    sys.executable,
                    panel=panel,
                    receipt_path=args.output.with_name(
                        f"{args.output.stem}.{panel_index}.{name}.json"
                    ),
                )
            row[name] = {
                **receipt["score"],
                "elapsed_s": receipt["wall_sec"],
                "run_ok": 1,
                "output_count": receipt["completed_cases"],
                "source_sha256": receipt["source_sha256"],
                "source_files": receipt["source_files"],
                "protocol_sha256": receipt["protocol_sha256"],
                "source_archive_sha256": receipt["source_archive_sha256"],
                "input_sha256": receipt["input_sha256"],
                "output_sha256": receipt["output_sha256"],
                "resources": receipt["resources"],
            }
            write_receipt(
                args.output,
                {**report, "rows": [*report["rows"], row], "complete": False},
            )
            print(
                json.dumps(
                    {
                        "method": name,
                        "panel": panel_index,
                        "score": row[name]["metric"],
                        "validity": row[name]["validity"],
                        "wall_sec": receipt["wall_sec"],
                    }
                ),
                file=sys.stderr,
                flush=True,
            )
        report["rows"].append(row)
    report["complete"] = True
    write_receipt(args.output, report)
    print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

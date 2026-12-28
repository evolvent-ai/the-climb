#!/usr/bin/env python3
"""Run signer-compatible CIT calibration on one immutable release image."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import modal


METHODS = ("baseline", "L1", "L2", "L3")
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
    "ladder_spec_sha256",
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
IMAGE_REF = os.environ.get("TASK_CALIBRATION_IMAGE", "")
match = re.fullmatch(r"ghcr\.io/[^@]+@sha256:([0-9a-f]{64})", IMAGE_REF)
if match is None:
    raise RuntimeError("TASK_CALIBRATION_IMAGE must be an immutable GHCR sha256 digest")
IMAGE_DIGEST = match.group(1)
REMOTE_PANEL_FILE = os.environ.get(
    "TASK_CALIBRATION_PRIVATE_PANEL_REMOTE",
    "",
)
if (
    re.fullmatch(
        r"/opt/task_grader/private/release_panel_v[0-9]+\.json", REMOTE_PANEL_FILE
    )
    is None
):
    raise RuntimeError(
        "TASK_CALIBRATION_PRIVATE_PANEL_REMOTE must name the versioned in-image panel"
    )

image = modal.Image.from_registry(
    IMAGE_REF,
    secret=modal.Secret.from_name(os.environ.get("TASK_GHCR_SECRET", "task-ghcr")),
).env({"TASK_CALIBRATION_IMAGE": IMAGE_REF})
app = modal.App("frontierstats-cit-release-calibration")


@app.function(
    image=image,
    cpu=(4, 4),
    memory=(16384, 16384),
    timeout=28_000,
    max_containers=6,
    retries=modal.Retries(max_retries=1, initial_delay=2.0),
    block_network=True,
    single_use_containers=True,
)
def run_calibration_job(job: dict) -> dict:
    command = [
        "/opt/frontierstats-venv/bin/python",
        "-I",
        "/opt/task_grader/calibrate_ladder.py",
        "--timeout",
        str(job["timeout"]),
        "--methods",
        ",".join(job["methods"]),
        "--image-digest-sha256",
        IMAGE_DIGEST,
    ]
    temporary = None
    if job["kind"] == "fixed_panel":
        command.extend(
            [
                "--private-panel-file",
                REMOTE_PANEL_FILE,
            ]
        )
    else:
        temporary = tempfile.TemporaryDirectory(prefix="cit_audit_roots_")
        directory = Path(temporary.name)
        directory.chmod(0o700)
        private_path = directory / "audit_roots.json"
        private_path.write_text(job["private_audit_payload"] + "\n", encoding="ascii")
        private_path.chmod(0o600)
        command.extend(
            [
                "--private-audit-roots-file",
                str(private_path),
                "--audit-index",
                str(job["audit_index"]),
            ]
        )
    try:
        completed = subprocess.run(
            command,
            cwd="/opt/task_grader",
            env={
                **os.environ,
                "TASK_CALIBRATION_TESTS_DIR": "/opt/task_grader",
            },
            check=False,
            capture_output=True,
            text=True,
        )
    finally:
        if temporary is not None:
            temporary.cleanup()
    if completed.returncode != 0:
        raise RuntimeError(
            "in-image CIT calibration failed"
        )
    report = json.loads(completed.stdout)
    rows = report.get("rows")
    if not isinstance(rows, list) or len(rows) != 1:
        raise RuntimeError("CIT calibration job did not return exactly one suite")
    if job["kind"] == "audit_root":
        encoded = json.dumps(report, sort_keys=True)
        private = json.loads(job["private_audit_payload"])
        if any(
            root in encoded or str(int(root, 16)) in encoded
            for root in private["roots"]
        ):
            raise RuntimeError("CIT calibration report leaked a private audit root")
    return report


def _load_private_roots(
    path: Path, manifest: dict, audit_version: str, audit_domain: bytes
) -> dict:
    path = path.expanduser().resolve()
    parent = path.parent.stat()
    info = path.stat()
    if parent.st_mode & 0o022 or info.st_mode & 0o077 or not stat.S_ISREG(info.st_mode):
        raise PermissionError(
            "private audit roots must be in a protected mode-0600 file"
        )
    private = json.loads(path.read_text(encoding="ascii"))
    roots = private.get("roots")
    if (
        private.get("schema_version") != 1
        or private.get("audit_version") != audit_version
        or not isinstance(roots, list)
        or len(roots) != 5
        or len(set(roots)) != 5
        or any(
            not isinstance(root, str) or not re.fullmatch(r"[0-9a-f]{32}", root)
            for root in roots
        )
    ):
        raise ValueError("private CIT audit roots are malformed")
    fingerprints = [
        hashlib.sha256(audit_domain + bytes.fromhex(root)).hexdigest() for root in roots
    ]
    if fingerprints != manifest.get("root_fingerprints_sha256"):
        raise ValueError("private CIT audit roots do not match the public manifest")
    return private


def _load_panel(task: Path, private_panel_file: Path):
    source = task / "tests" / "final_panel.py"
    spec = importlib.util.spec_from_file_location(
        "frontierstats_cit_modal_panel", source
    )
    if spec is None or spec.loader is None:
        raise OSError("cannot load CIT fixed-panel contract")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.load_release_panel(private_panel_file.expanduser().resolve())


def _load_audit_contract(task: Path) -> tuple[str, bytes, str]:
    source = task / "solution" / "provision_audit_roots.py"
    spec = importlib.util.spec_from_file_location(
        "frontierstats_cit_modal_audit_contract", source
    )
    if spec is None or spec.loader is None:
        raise OSError("cannot load CIT audit-root contract")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    version = getattr(module, "AUDIT_VERSION", None)
    domain = getattr(module, "DOMAIN", None)
    manifest_filename = getattr(module, "AUDIT_MANIFEST_FILENAME", None)
    if (
        not isinstance(version, str)
        or not isinstance(domain, bytes)
        or not isinstance(manifest_filename, str)
        or Path(manifest_filename).name != manifest_filename
    ):
        raise ValueError("task audit-root contract is malformed")
    return version, domain, manifest_filename


def _merge_audit_reports(
    reports: list[dict], manifest: dict, manifest_path: Path, audit_version: str
) -> dict:
    header = {key: reports[0].get(key) for key in HEADER_KEYS}
    rows = []
    for report in reports:
        if {key: report.get(key) for key in HEADER_KEYS} != header:
            raise ValueError("CIT audit calibration headers do not match")
        report_rows = report.get("rows")
        if not isinstance(report_rows, list) or len(report_rows) != 1:
            raise ValueError("each CIT audit job must contain exactly one row")
        rows.append(report_rows[0])
    rows.sort(key=lambda row: row["audit_root_index"])
    if [row.get("audit_root_index") for row in rows] != list(range(5)) or [
        row.get("audit_root_fingerprint_sha256") for row in rows
    ] != manifest["root_fingerprints_sha256"]:
        raise ValueError("CIT audit results do not match the frozen manifest")
    return {
        **header,
        "audit_version": audit_version,
        "audit_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "rows": rows,
    }


@app.local_entrypoint()
def main(
    task_dir: str,
    private_panel_file: str,
    private_audit_roots_file: str,
    fixed_output: str,
    audit_output: str,
    timeout: float = 5400.0,
    methods: str = ",".join(METHODS),
    audit_only: bool = False,
) -> None:
    task = Path(task_dir).expanduser().resolve()
    panel = _load_panel(task, Path(private_panel_file))
    audit_version, audit_domain, manifest_filename = _load_audit_contract(task)
    manifest_path = task / "solution" / manifest_filename
    manifest = json.loads(manifest_path.read_text(encoding="ascii"))
    if (
        manifest.get("schema_version") != 1
        or manifest.get("audit_version") != audit_version
        or len(manifest.get("root_fingerprints_sha256", [])) != 5
    ):
        raise ValueError("public CIT audit manifest is malformed")
    private = _load_private_roots(
        Path(private_audit_roots_file), manifest, audit_version, audit_domain
    )
    requested = tuple(value.strip() for value in methods.split(",") if value.strip())
    if not requested or set(requested) - set(METHODS):
        raise ValueError("unknown CIT calibration method")
    if requested != METHODS:
        raise ValueError("formal CIT calibration requires baseline,L1,L2,L3")
    private_payload = json.dumps(private, sort_keys=True, separators=(",", ":"))
    jobs = [
        {
            "audit_index": index,
            "kind": "audit_root",
            "methods": requested,
            "private_audit_payload": private_payload,
            "timeout": timeout,
        }
        for index in range(5)
    ]
    audit_reports = list(run_calibration_job.map(jobs, order_outputs=False))
    merged_audit = _merge_audit_reports(
        audit_reports, manifest, manifest_path, audit_version
    )
    audit_path = Path(audit_output).expanduser().resolve()
    audit_path.write_text(
        json.dumps(merged_audit, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if not audit_only:
        signer_path = task / "solution" / "sign_release.py"
        signer_spec = importlib.util.spec_from_file_location(
            "cit_release_signer", signer_path
        )
        if signer_spec is None or signer_spec.loader is None:
            raise ValueError("release audit validator is unavailable")
        signer = importlib.util.module_from_spec(signer_spec)
        signer_spec.loader.exec_module(signer)
        # A completed audit is not necessarily an accepted audit. Validate its
        # statistics, source/image bindings, and all preregistered roots before
        # dispatching any computation that can reveal the final panel.
        audit_rows = signer._validate_report(merged_audit, 5, IMAGE_DIGEST)
        signer._validate_audit_identity(merged_audit, audit_rows)
        fixed = run_calibration_job.remote(
            {
                "kind": "fixed_panel",
                "methods": requested,
                "timeout": timeout,
            }
        )
        row = fixed["rows"][0]
        if (
            row.get("panel_version") != panel.version
            or row.get("panel_fingerprint_sha256") != panel.fingerprint_sha256
        ):
            raise ValueError("immutable image contains the wrong CIT fixed panel")
        fixed_path = Path(fixed_output).expanduser().resolve()
        fixed_path.write_text(
            json.dumps(fixed, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    print(
        f"wrote signer-compatible CIT calibration: audit_rows={len(merged_audit['rows'])} "
        f"fixed_rows={0 if audit_only else 1} image={IMAGE_DIGEST}"
    )

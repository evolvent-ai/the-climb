"""Private per-submit observations; never part of the loop-test reply.

An audit changed during a serial oracle invocation is an observation of that
window. A pre-submit source archive does not prove which live bytes ran.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import time

_AUDIT_LIMIT = 16 * 1024 * 1024
_HASH_FIELDS = {
    "audit_fingerprint_sha256", "panel_fingerprint_sha256", "panel_fingerprint",
    "suite_fingerprint_sha256", "input_fingerprint_sha256",
    "public_input_fingerprint_sha256", "generator_revision_sha256",
    "family_definition_sha256", "reference_calibration_sha256",
}
_COUNT_FIELDS = {
    "cases", "case_count", "failed_cases", "public_diagnostic_cases",
    "regular_cases", "stability_cases", "primary_error_checks",
}
_NUMBER_FIELDS = {
    "metric", "agent_metric", "complete_evaluation_wall_sec", "time_limit_sec",
    "time_limit_sec_per_instance", "candidate_compute_sec", "evaluation_wall_sec",
    "trusted_generator_sec", "peak_memory_mb",
}
_ERROR_CODES = frozenset({
    "oracle_timeout", "cancelled", "oracle_no_output", "oracle_failed",
    "evaluation_failed", "evaluation_timeout", "invalid_submission",
    # Published hard-limit codes from reporting/public_rejections_v1.py.
    "backbone_config", "backbone_hash", "budget", "causality", "infer_wall",
    "n_layer", "params", "state_contract", "step_time", "train_wall",
    "eval_wall", "frozen_hash", "shape_contract",
})


@dataclass(frozen=True)
class FileObservation:
    status: str
    identity: tuple[int, ...] = ()
    sha256: str | None = None
    data: bytes = b""


def _identity(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _observe(path: Path | None, *, limit: int = _AUDIT_LIMIT,
             retain: bool = True) -> FileObservation:
    if path is None:
        return FileObservation("unconfigured")
    try:
        if not path.is_absolute() or path.resolve() != path:
            return FileObservation("unavailable")
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as handle:
            before = os.fstat(handle.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
                return FileObservation("unavailable")
            digest = hashlib.sha256()
            chunks = []
            size = 0
            while chunk := handle.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    return FileObservation("unavailable")
                digest.update(chunk)
                if retain:
                    chunks.append(chunk)
            identity = _identity(before)
            if identity != _identity(os.fstat(handle.fileno())) or identity != _identity(path.lstat()):
                return FileObservation("changed_while_reading")
            return FileObservation("observed", identity, digest.hexdigest(), b"".join(chunks))
    except FileNotFoundError:
        return FileObservation("missing")
    except OSError:
        return FileObservation("unavailable")


def _object(observation: FileObservation) -> dict | None:
    try:
        value = json.loads(observation.data)
    except (ValueError, UnicodeError):
        return None
    return value if isinstance(value, dict) else None


def _count(value: object) -> bool:
    return type(value) is int and 0 <= value <= 1_000_000_000


def _number(value: object) -> bool:
    return type(value) in (int, float) and -1e300 <= value <= 1e300 and math.isfinite(value)


def _summary(audit: dict) -> dict:
    """Project only named finite scalars and SHA256 values, never raw rows."""
    result = {key: value for key, value in audit.items()
              if (key in _COUNT_FIELDS and _count(value))
              or (key in _NUMBER_FIELDS and _number(value))}
    if type(audit.get("complete")) is bool:
        result["complete"] = audit["complete"]
    manifest = audit.get("manifest", {})
    if not isinstance(manifest, dict):
        manifest = {}
    for source in (manifest, audit):
        for key in _HASH_FIELDS:
            value = source.get(key)
            if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
                result[key] = value
    instances = manifest.get("instances")
    if isinstance(instances, list):
        result["manifest_case_count"] = len(instances)
    runs = audit.get("runs")
    if isinstance(runs, list):
        result["run_count"] = len(runs)
        # This tally describes the existing mathematical audit row contract.
        # It does not decide scoring or infer completion from a coarse score.
        if all(isinstance(row, dict) and isinstance(row.get("status"), str)
               and row["status"] in {"ok", "error", "timeout"}
               and ("calls" in row or "checkpoint_count" in row) for row in runs):
            result["failed_run_count"] = sum(
                row["status"] != "ok" or not _number(row.get("calls", row.get("checkpoint_count")))
                or row.get("calls", row.get("checkpoint_count", 0)) <= 0 for row in runs)
    return result


def _spec_summary(observation: FileObservation) -> dict:
    spec = _object(observation) or {}
    result = {key: spec[key] for key in ("time_limit_sec", "time_limit_sec_per_instance")
              if _number(spec.get(key))}
    held = spec.get("held_out", {})
    if isinstance(held, dict):
        for key, value in (("expected_cases", held.get("release_count", held.get("cases"))),
                           ("expected_public_cases", held.get("public_cases"))):
            if _count(value):
                result[key] = value
    return result


def _write(path: Path, value: dict) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


class SubmissionEvidence:
    def __init__(self, directory: Path, audit_path: Path | None, spec_path: Path,
                 snapshot: str | None, timeout: float, tests_left: int):
        self.directory = directory
        self.audit_path = audit_path
        self.spec_path = spec_path
        self.audit_before = _observe(audit_path, retain=False)
        self.spec_before = _observe(spec_path)
        archive = _observe(Path(snapshot) if snapshot else None, limit=65 * 1024 * 1024, retain=False)
        self.process: subprocess.Popen | None = None
        self.timed_out = False
        self.started_ns = time.time_ns()
        self.started_monotonic = time.monotonic()
        self.started = {
            "schema_version": "task-evaluation-submit-v1", "submit_id": directory.name,
            "status": "started", "started_utc": _utc(), "owner_uid": os.geteuid(),
            "oracle_timeout_sec": timeout, "tests_left_after_submit": tests_left,
            "spec_sha256": self.spec_before.sha256, "spec_observation": self.spec_before.status,
            "budget": _spec_summary(self.spec_before),
            "snapshot": {"status": archive.status,
                         "filename": Path(snapshot).name if snapshot else None,
                         "sha256": archive.sha256, "scope": "declared_paths_before_oracle",
                         "evaluated_source_bound": False},
            "evaluation_scope": "audit_changed_during_serial_oracle_window",
        }
        _write(directory / "start.json", self.started)

    def _evaluation(self, ended_ns: int) -> dict:
        after = _observe(self.audit_path)
        before = self.audit_before
        result = {"status": after.status, "audit_sha256": None,
                  "freshness_check": "before_after_identity_time_and_sha256", "summary": None}
        if after.status != "observed":
            return result
        if before.status not in {"observed", "missing"}:
            result["status"] = "freshness_unproven"
        elif before.identity == after.identity and before.sha256 == after.sha256:
            result["status"] = "stale"
        elif not self.started_ns <= max(after.identity[-2:]) <= ended_ns:
            result["status"] = "outside_run_window"
        else:
            audit = _object(after)
            result.update(status="fresh" if audit is not None else "invalid_json",
                          audit_sha256=after.sha256,
                          summary=_summary(audit) if audit is not None else None)
        return result

    def finish(self, feedback: dict | None) -> None:
        ended_ns, ended_monotonic, ended_utc = time.time_ns(), time.monotonic(), _utc()
        exit_code = self.process.returncode if self.process is not None else None
        result = {"ok": feedback.get("ok") is True} if feedback is not None else {"status": "unavailable"}
        error = feedback.get("error") if feedback is not None else None
        if isinstance(error, str) and error in _ERROR_CODES:
            result["error"] = error
        spec_after = _observe(self.spec_path, retain=False)
        _write(self.directory / "result.json", {
            **self.started, "status": "finished", "ended_utc": ended_utc,
            "wall_sec": ended_monotonic - self.started_monotonic,
            "process_exit_code": exit_code, "timed_out": self.timed_out,
            "cancelled": exit_code is not None and exit_code < 0 and not self.timed_out,
            "result": result,
            "spec_unchanged": self.spec_before.status == spec_after.status == "observed"
                              and self.spec_before.sha256 == spec_after.sha256,
            "evaluation": self._evaluation(ended_ns),
        })


class EvidenceStore:
    def __init__(self, directory: str, tests_dir: str, app_dir: str, socket_path: str):
        self.directory = Path(directory)
        if not self.directory.is_absolute() or self.directory.resolve() != self.directory:
            raise ValueError("evidence directory must be absolute and free of symlinks")
        # These are the agent phase's existing system, workspace, log and socket
        # mounts. /var/lib/task is also denied by candidate_exec's bind policy.
        mounts = ["/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/opt", "/dev",
                  "/logs", app_dir, str(Path(socket_path).parent)]
        mounts += os.environ.get("TASK_BIND_RO", "").split() + os.environ.get("TASK_BIND_RW", "").split()
        for mount in mounts:
            boundary = Path(mount).resolve()
            if self.directory.is_relative_to(boundary) or boundary.is_relative_to(self.directory):
                raise ValueError("evidence directory overlaps an agent mount")
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        info = self.directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
            raise ValueError("evidence directory is not owned by the oracle")
        self.directory.chmod(0o700)
        self.spec_path = Path(tests_dir) / "ladder/spec.json"
        raw_audit = os.environ.get("TASK_PRIVATE_AUDIT_RECEIPT")
        self.audit_path = Path(raw_audit) if raw_audit else None
        self.sequence = max([0, *[int(match[1]) for path in self.directory.iterdir()
                                 if (match := re.fullmatch(r"submit-(\d+)", path.name))]])

    def begin(self, snapshot: str | None, timeout: float, tests_left: int) -> SubmissionEvidence:
        self.sequence += 1
        directory = self.directory / f"submit-{self.sequence:04d}"
        directory.mkdir(mode=0o700)
        return SubmissionEvidence(directory, self.audit_path, self.spec_path, snapshot, timeout, tests_left)

"""Load and audit the versioned private QCQP final panel."""

from __future__ import annotations

import hashlib
import hmac
import json
import sys
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from problem_core import PROFILES

PANEL_VERSION = "structured-qcqp-v7-final-v1"
SUITE_VERSION = "structured-qcqp-v7"
PHASES = ("feedback", "final")
PANEL_FILENAME = "release_panel_v3.json"
DEFAULT_PANEL_PATH = Path(__file__).resolve().parent / "private" / PANEL_FILENAME
# Maintainer provisioning binds a fresh private v7 panel before any release.
EXPECTED_PANEL_FINGERPRINT_SHA256 = "56582766a00fe5408f19d110556f57f71586ea1fad37a0f1acabc9a7e3f14b0e"
_ROOT_PATTERN = re.compile(r"[0-9a-f]{32}")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_EXPECTED_LAYOUT = tuple(
    (index, profile, ordinal)
    for index, (profile, ordinal) in enumerate(
        (profile, ordinal) for profile in PROFILES for ordinal in range(1, 5)
    )
)


@dataclass(frozen=True)
class ReleasePanel:
    version: str
    suite_version: str
    root_seed: int
    fingerprint_sha256: str


def phase_root_seed(panel: ReleasePanel, phase: str) -> int:
    """Return the current panel root for feedback and a distinct fixed root for final."""
    if phase == "feedback":
        return panel.root_seed
    if phase == "final":
        payload = f"{panel.version}:{panel.suite_version}:{panel.root_seed:032x}:final".encode(
            "ascii"
        )
        return int.from_bytes(hashlib.blake2b(payload, digest_size=16).digest(), "big")
    raise ValueError(f"unknown evaluation phase: {phase!r}")


def panel_fingerprint(
    panel_version: str, suite_version: str, root_seed_hex: str
) -> str:
    payload = {
        "panel_version": panel_version,
        "root_seed_hex": root_seed_hex,
        "suite_version": suite_version,
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def panel_record(root_seed_hex: str) -> dict:
    if _ROOT_PATTERN.fullmatch(root_seed_hex) is None:
        raise ValueError("release panel root must contain exactly 128 bits")
    return {
        "schema_version": 1,
        "panel_version": PANEL_VERSION,
        "suite_version": SUITE_VERSION,
        "root_seed_hex": root_seed_hex,
        "fingerprint_sha256": panel_fingerprint(
            PANEL_VERSION, SUITE_VERSION, root_seed_hex
        ),
    }


def _read_private_file(path: Path) -> bytes:
    if not path.is_absolute() or path.name in ("", ".", ".."):
        raise ValueError("release panel path must be absolute")
    parent_info = os.stat(path.parent, follow_symlinks=False)
    if not stat.S_ISDIR(parent_info.st_mode):
        raise ValueError("release panel parent must be a directory")
    if stat.S_IMODE(parent_info.st_mode) & 0o077:
        raise PermissionError("release panel parent is not grader-owned and private")

    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("release panel is not a regular file")
        if info.st_uid != parent_info.st_uid or stat.S_IMODE(info.st_mode) & 0o077:
            raise PermissionError("release panel is not grader-owned and private")
        encoded = os.read(descriptor, 4097)
    finally:
        os.close(descriptor)
    if len(encoded) > 4096:
        raise ValueError("release panel file is too large")
    return encoded


def load_release_panel(
    path: str | os.PathLike[str] = DEFAULT_PANEL_PATH,
    *,
    expected_fingerprint_sha256: str = EXPECTED_PANEL_FINGERPRINT_SHA256,
) -> ReleasePanel:
    try:
        raw = json.loads(_read_private_file(Path(path)))
    except json.JSONDecodeError as exc:
        raise ValueError("release panel file is malformed") from exc
    if not isinstance(raw, dict) or int(raw.get("schema_version", 0)) != 1:
        raise ValueError("unsupported release panel schema")
    if set(raw) != {
        "schema_version",
        "panel_version",
        "suite_version",
        "root_seed_hex",
        "fingerprint_sha256",
    }:
        raise ValueError("release panel has unexpected fields")
    if raw.get("panel_version") != PANEL_VERSION:
        raise ValueError("release panel version mismatch")
    if raw.get("suite_version") != SUITE_VERSION:
        raise ValueError("release panel suite version mismatch")
    root_seed_hex = raw.get("root_seed_hex")
    if (
        not isinstance(root_seed_hex, str)
        or _ROOT_PATTERN.fullmatch(root_seed_hex) is None
    ):
        raise ValueError("release panel root is malformed")
    actual = panel_fingerprint(PANEL_VERSION, SUITE_VERSION, root_seed_hex)
    embedded = raw.get("fingerprint_sha256")
    if not isinstance(embedded, str) or not hmac.compare_digest(actual, embedded):
        raise ValueError("release panel embedded fingerprint mismatch")
    if not hmac.compare_digest(actual, expected_fingerprint_sha256):
        raise ValueError("release panel does not match the declared benchmark version")
    return ReleasePanel(
        version=PANEL_VERSION,
        suite_version=SUITE_VERSION,
        root_seed=int(root_seed_hex, 16),
        fingerprint_sha256=actual,
    )


def public_audit_manifest(
    full_manifest: dict, panel: ReleasePanel, *, phase: str = "feedback"
) -> dict:
    """Return a replay receipt with every root and derived seed removed."""
    if int(full_manifest.get("schema_version", 0)) != 1:
        raise ValueError("unsupported suite manifest schema")
    if full_manifest.get("suite_version") != panel.suite_version:
        raise ValueError("suite manifest version does not match fixed panel")
    if full_manifest.get("split") != "release":
        raise ValueError("fixed panel may only produce a release audit receipt")
    expected_root_seed = phase_root_seed(panel, phase)
    root_seed_hex = full_manifest.get("root_seed_hex")
    if (
        not isinstance(root_seed_hex, str)
        or _ROOT_PATTERN.fullmatch(root_seed_hex) is None
        or int(root_seed_hex, 16) != expected_root_seed
    ):
        raise ValueError("suite manifest root does not match fixed panel")
    generator_revision = full_manifest.get("generator_revision_sha256")
    if (
        not isinstance(generator_revision, str)
        or _SHA256_PATTERN.fullmatch(generator_revision) is None
    ):
        raise ValueError("suite manifest generator revision is invalid")
    records = full_manifest.get("instances")
    if not isinstance(records, list) or len(records) != len(_EXPECTED_LAYOUT):
        raise ValueError("suite manifest does not contain the fixed panel layout")
    instances = []
    for record, (run_index, profile, ordinal) in zip(
        records, _EXPECTED_LAYOUT, strict=True
    ):
        if (
            not isinstance(record, dict)
            or record.get("run_index") != run_index
            or record.get("profile") != profile
            or record.get("ordinal") != ordinal
            or _SHA256_PATTERN.fullmatch(str(record.get("case_sha256", ""))) is None
            or _SHA256_PATTERN.fullmatch(str(record.get("certificate_sha256", "")))
            is None
            or _SHA256_PATTERN.fullmatch(str(record.get("realized_coefficients_sha256", "")))
            is None
        ):
            raise ValueError("suite manifest instance layout or digest is invalid")
        instances.append(
            {
                key: record[key]
                for key in (
                    "run_index",
                    "profile",
                    "ordinal",
                    "case_sha256",
                    "certificate_sha256",
                    "realized_coefficients_sha256",
                )
            }
        )
    embedded_manifest_fingerprint = full_manifest.get("fingerprint_sha256")
    private_payload = dict(full_manifest)
    private_payload.pop("fingerprint_sha256", None)
    private_canonical = json.dumps(
        private_payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    expected_manifest_fingerprint = hashlib.sha256(private_canonical).hexdigest()
    if not isinstance(embedded_manifest_fingerprint, str) or not hmac.compare_digest(
        embedded_manifest_fingerprint, expected_manifest_fingerprint
    ):
        raise ValueError("suite manifest fingerprint is invalid")
    public = {
        "schema_version": 1,
        "suite_version": panel.suite_version,
        "split": "release",
        "phase": phase,
        "panel_version": panel.version,
        "panel_fingerprint_sha256": panel.fingerprint_sha256,
        "generator_revision_sha256": generator_revision,
        "instances": instances,
        "redacted": [
            "root_seed",
            "coefficient_seeds",
            "planting_seeds",
            "optimizer_seeds",
        ],
    }
    canonical = json.dumps(
        public, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    public["audit_fingerprint_sha256"] = hashlib.sha256(canonical).hexdigest()
    return public


def main() -> int:
    panel = load_release_panel()
    print(f"validated {panel.version} fingerprint={panel.fingerprint_sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

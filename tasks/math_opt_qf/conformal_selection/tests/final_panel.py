"""Load the fixed private final-panel root and expose only its fingerprint."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

SOURCE_PANEL_VERSION = "frontierstats-conformal-quality-v2-final"
PANEL_VERSION = "frontierstats-conformal-quality-v3-final"
FEEDBACK_PANEL_VERSION = f"{PANEL_VERSION}:feedback"
GENERATOR_PANEL_VERSION = "frontierstats-conformal-quality-v2"
PANEL_FILENAME = "release_panel_quality_v2.json"
DEFAULT_PANEL_PATH = Path(__file__).resolve().parent / "private" / PANEL_FILENAME
EXPECTED_PANEL_FINGERPRINT_SHA256 = (
    "fd6b98d765b9fe738c097c2152bf97be58f3842623ba7e7769e5463b4908f764"
)
_ROOT_PATTERN = re.compile(r"[0-9a-f]{64}")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class ReleasePanel:
    version: str
    generator_panel_version: str
    root_seed: int
    fingerprint_sha256: str


def panel_fingerprint(root_seed_hex: str, *, panel_version: str = PANEL_VERSION) -> str:
    payload = {
        "generator_panel_version": GENERATOR_PANEL_VERSION,
        "panel_version": panel_version,
        "root_seed_hex": root_seed_hex,
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def panel_record(root_seed_hex: str, *, panel_version: str = SOURCE_PANEL_VERSION) -> dict:
    if _ROOT_PATTERN.fullmatch(root_seed_hex) is None:
        raise ValueError("release panel root must contain exactly 256 bits")
    return {
        "schema_version": 1,
        "panel_version": panel_version,
        "generator_panel_version": GENERATOR_PANEL_VERSION,
        "root_seed_hex": root_seed_hex,
        "fingerprint_sha256": panel_fingerprint(root_seed_hex, panel_version=panel_version),
    }


def _read_private_file(path: Path) -> bytes:
    if not path.is_absolute() or path.name in ("", ".", ".."):
        raise ValueError("release panel path must be absolute")
    parent = os.stat(path.parent, follow_symlinks=False)
    if not stat.S_ISDIR(parent.st_mode):
        raise ValueError("release panel parent must be a directory")
    if parent.st_uid != os.geteuid() or stat.S_IMODE(parent.st_mode) & 0o022:
        raise PermissionError("release panel parent is not grader-owned and private")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("release panel is not a regular file")
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077:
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
    phase: str = "final",
) -> ReleasePanel:
    try:
        raw = json.loads(_read_private_file(Path(path)))
    except json.JSONDecodeError as exc:
        raise ValueError("release panel file is malformed") from exc
    expected_fields = {
        "schema_version",
        "panel_version",
        "generator_panel_version",
        "root_seed_hex",
        "fingerprint_sha256",
    }
    if not isinstance(raw, dict) or set(raw) != expected_fields:
        raise ValueError("release panel schema is invalid")
    if raw.get("schema_version") != 1 or raw.get("panel_version") not in (SOURCE_PANEL_VERSION, PANEL_VERSION):
        raise ValueError("release panel version mismatch")
    if raw.get("generator_panel_version") != GENERATOR_PANEL_VERSION:
        raise ValueError("release panel generator version mismatch")
    root_seed_hex = raw.get("root_seed_hex")
    if not isinstance(root_seed_hex, str) or _ROOT_PATTERN.fullmatch(root_seed_hex) is None:
        raise ValueError("release panel root is malformed")
    source_version = str(raw["panel_version"])
    actual = panel_fingerprint(root_seed_hex, panel_version=source_version)
    if not isinstance(raw.get("fingerprint_sha256"), str) or not hmac.compare_digest(
        actual, raw["fingerprint_sha256"]
    ):
        raise ValueError("release panel embedded fingerprint mismatch")
    if _SHA256_PATTERN.fullmatch(expected_fingerprint_sha256) is None:
        raise ValueError("release panel fingerprint has not been provisioned")
    if not hmac.compare_digest(actual, expected_fingerprint_sha256):
        raise ValueError("release panel does not match the declared benchmark version")
    if phase == "final":
        if source_version == PANEL_VERSION:
            return ReleasePanel(PANEL_VERSION, GENERATOR_PANEL_VERSION, int(root_seed_hex, 16), actual)
        final_root = hashlib.sha256(f"{PANEL_VERSION}:{root_seed_hex}".encode("ascii")).hexdigest()
        return ReleasePanel(
            PANEL_VERSION,
            GENERATOR_PANEL_VERSION,
            int(final_root, 16),
            panel_fingerprint(final_root, panel_version=PANEL_VERSION),
        )
    if phase != "feedback":
        raise ValueError(f"unsupported panel phase: {phase}")
    feedback_root = hashlib.sha256(f"{FEEDBACK_PANEL_VERSION}:{root_seed_hex}".encode("ascii")).hexdigest()
    return ReleasePanel(
        FEEDBACK_PANEL_VERSION,
        GENERATOR_PANEL_VERSION,
        int(feedback_root, 16),
        panel_fingerprint(feedback_root, panel_version=FEEDBACK_PANEL_VERSION),
    )


def main() -> int:
    panel = load_release_panel()
    print(f"validated {panel.version} fingerprint={panel.fingerprint_sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

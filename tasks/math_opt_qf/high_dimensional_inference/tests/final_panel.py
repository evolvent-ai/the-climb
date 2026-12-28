"""Load the fixed private panel root and expose only redacted receipts."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import stat
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

PANEL_VERSION = "frontierstats-hdci-research-heavy-mar-v4-nominal-v5"
SUITE_VERSION = "frontierstats-hdci-research-heavy-mar-v4"
PANEL_FILENAME = "release_panel_private_v5.json"
DEFAULT_PANEL_PATH = Path(__file__).resolve().parent / "private" / PANEL_FILENAME
EXPECTED_PANEL_FINGERPRINT_SHA256 = "746857c30bff5d5f3a44581a4cf7b15c8e225cb9787f69b7600a00ee8eab3830"
# This module is the sole authoritative official sampling budget. Generator
# computations and convenience defaults retain their calibrated behavior. The
# original width records are linked by the explicit installation binding.
REPS_PER_STRATUM = 1152
SCREEN_REPS_PER_STRATUM = 288
PRIMARY_ERROR_CHECKS = 57
EXPECTED_CASES = 9312
EXPECTED_REGULAR_CASES = 9216
EXPECTED_STABILITY_CASES = 96
_ROOT_PATTERN = re.compile(r"[0-9a-f]{64}")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def screen_suite(generator, root_seed: int):
    return generator.iter_suite(root_seed, SCREEN_REPS_PER_STRATUM, purpose="final")


def confirm_suite(generator, root_seed: int):
    return generator.iter_suite(
        root_seed, REPS_PER_STRATUM - SCREEN_REPS_PER_STRATUM,
        start=SCREEN_REPS_PER_STRATUM, purpose="final",
    )


def ordinary_suite(generator, root_seed: int):
    """Match official screen/confirmation ordering and seeds exactly."""
    yield from screen_suite(generator, root_seed)
    yield from confirm_suite(generator, root_seed)


@dataclass(frozen=True)
class ReleasePanel:
    version: str
    suite_version: str
    root_seed: bytes
    fingerprint_sha256: str

    def derive_root(self, purpose: str) -> int:
        message = f"{self.version}:{purpose}".encode("ascii")
        return int.from_bytes(
            hmac.new(self.root_seed, message, hashlib.sha256).digest(), "big"
        )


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
        raise ValueError("release panel root must contain exactly 256 bits")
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
    if parent_info.st_uid != os.geteuid() or stat.S_IMODE(parent_info.st_mode) & 0o022:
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
) -> ReleasePanel:
    try:
        raw = json.loads(_read_private_file(Path(path)))
    except json.JSONDecodeError as exc:
        raise ValueError("release panel file is malformed") from exc
    expected_fields = {
        "schema_version",
        "panel_version",
        "suite_version",
        "root_seed_hex",
        "fingerprint_sha256",
    }
    if not isinstance(raw, dict) or int(raw.get("schema_version", 0)) != 1:
        raise ValueError("unsupported release panel schema")
    if set(raw) != expected_fields:
        raise ValueError("release panel has unexpected fields")
    if (
        raw.get("panel_version") != PANEL_VERSION
        or raw.get("suite_version") != SUITE_VERSION
    ):
        raise ValueError("release panel version mismatch")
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
    if _SHA256_PATTERN.fullmatch(expected_fingerprint_sha256) is None:
        raise ValueError("release panel fingerprint has not been provisioned")
    if not hmac.compare_digest(actual, expected_fingerprint_sha256):
        raise ValueError("release panel does not match the declared benchmark version")
    return ReleasePanel(
        version=PANEL_VERSION,
        suite_version=SUITE_VERSION,
        root_seed=bytes.fromhex(root_seed_hex),
        fingerprint_sha256=actual,
    )


def public_audit_manifest(
    panel: ReleasePanel,
    records: list[dict],
    generator_revision_sha256: str,
    *,
    phase: str = "final",
) -> dict:
    if _SHA256_PATTERN.fullmatch(generator_revision_sha256) is None:
        raise ValueError("generator revision is invalid")
    if phase == "final":
        expected_cases = EXPECTED_CASES
        expected_regular = EXPECTED_REGULAR_CASES
        expected_stability = EXPECTED_STABILITY_CASES
        per_stratum = REPS_PER_STRATUM
        per_family = REPS_PER_STRATUM // 4
    elif phase == "screen":
        expected_cases = 2304
        expected_regular = 2304
        expected_stability = 0
        per_stratum = SCREEN_REPS_PER_STRATUM
        per_family = SCREEN_REPS_PER_STRATUM // 4
    else:
        raise ValueError("fixed panel audit phase is invalid")
    if len(records) != expected_cases:
        raise ValueError("fixed panel case count is invalid")
    regular = Counter()
    families = Counter()
    scales = Counter()
    stability = 0
    for record in records:
        truth = record.get("truth", {})
        if bool(truth.get("stability_only", False)):
            stability += 1
            continue
        regular[str(truth.get("stratum", ""))] += 1
        families[str(truth.get("family_id", ""))] += 1
        scales[str(truth.get("scale", ""))] += 1
    if sum(regular.values()) != expected_regular or stability != expected_stability:
        raise ValueError("fixed panel regular/stability layout is invalid")
    if len(regular) != 8 or set(regular.values()) != {per_stratum}:
        raise ValueError("fixed panel macro-stratum layout is invalid")
    if len(families) != 32 or set(families.values()) != {per_family}:
        raise ValueError("fixed panel structural-family layout is invalid")
    if set(scales) != {"small", "medium", "large"}:
        raise ValueError("fixed panel scale layout is invalid")
    public = {
        "schema_version": 1,
        "panel_version": panel.version,
        "suite_version": panel.suite_version,
        "panel_fingerprint_sha256": panel.fingerprint_sha256,
        "generator_revision_sha256": generator_revision_sha256,
        "evaluation_phase": phase,
        "cases": expected_cases,
        "regular_cases": expected_regular,
        "stability_cases": expected_stability,
        "macro_strata": len(regular),
        "hidden_families": len(families),
        "scales": len(scales),
        "redacted": [
            "root_seed",
            "derived_roots",
            "case_seeds",
            "candidate_seeds",
            "truth",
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

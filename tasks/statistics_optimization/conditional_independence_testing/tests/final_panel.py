"""Load the fixed private final panel root and expose only redacted receipts."""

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

PANEL_VERSION = "frontierstats-cit-v5-final-v2"
SUITE_VERSION = "frontierstats-cit-v5"
PANEL_FILENAME = "release_panel_v10.json"
DEFAULT_PANEL_PATH = Path(__file__).resolve().parent / "private" / PANEL_FILENAME
EXPECTED_PANEL_FINGERPRINT_SHA256 = (
    "789975d0d6a2759323888235f792b62dd1c8a026a2215010786a47b2aededce8"
)
PANEL_BLOCKS = 5
EXPECTED_CASES = 25_376
PHASES = ("feedback", "final")
_ROOT_PATTERN = re.compile(r"[0-9a-f]{64}")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class ReleasePanel:
    version: str
    suite_version: str
    root_seed: bytes
    fingerprint_sha256: str

    def derive_seed(self, purpose: str, index: int = 0) -> int:
        message = f"{self.version}:{purpose}:{index}".encode("ascii")
        digest = hmac.new(self.root_seed, message, hashlib.sha256).digest()
        return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)

    def _validate_phase(self, phase: str) -> str:
        if phase not in PHASES:
            raise ValueError(f"unsupported evaluation phase: {phase}")
        return phase

    def block_seeds(self, phase: str = "final") -> tuple[int, ...]:
        phase = self._validate_phase(phase)
        return tuple(
            self.derive_seed(f"{phase}:block", index) for index in range(PANEL_BLOCKS)
        )

    def ordering_seed(self, phase: str = "final") -> int:
        phase = self._validate_phase(phase)
        return self.derive_seed(f"{phase}:ordering")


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
    phase: str = "final",
) -> dict:
    phase = panel._validate_phase(phase)
    if _SHA256_PATTERN.fullmatch(generator_revision_sha256) is None:
        raise ValueError("generator revision is invalid")
    if len(records) != EXPECTED_CASES:
        raise ValueError("fixed panel case count is invalid")
    formal = Counter()
    stress = Counter()
    blocks = set()
    for record in records:
        truth = record.get("truth", {})
        pair_key = str(truth.get("pair_key", ""))
        if not pair_key.startswith("b") or ":" not in pair_key:
            raise ValueError("fixed panel pair namespace is invalid")
        blocks.add(pair_key.split(":", 1)[0])
        key = "null" if truth.get("is_null") else "alternative"
        destination = stress if truth.get("is_stress") else formal
        destination[key] += 1
    if blocks != {f"b{index}" for index in range(PANEL_BLOCKS)}:
        raise ValueError("fixed panel block layout is invalid")
    if formal != {"null": 20_000, "alternative": 5_120}:
        raise ValueError("fixed panel formal layout is invalid")
    if stress != {"null": 128, "alternative": 128}:
        raise ValueError("fixed panel stress layout is invalid")
    public = {
        "schema_version": 1,
        "panel_version": panel.version,
        "suite_version": panel.suite_version,
        "phase": phase,
        "panel_fingerprint_sha256": panel.fingerprint_sha256,
        "generator_revision_sha256": generator_revision_sha256,
        "blocks": PANEL_BLOCKS,
        "cases": EXPECTED_CASES,
        "formal_null": formal["null"],
        "formal_alternative": formal["alternative"],
        "stress_null": stress["null"],
        "stress_alternative": stress["alternative"],
        "redacted": ["root_seed", "block_seeds", "candidate_seeds", "truth"],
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

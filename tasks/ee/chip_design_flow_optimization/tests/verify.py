#!/usr/bin/env python3
"""Final entry: full fresh source replay on the final profile followed by measured-reference reward."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))
sys.path.insert(0, "/opt/task_infra")

from ladder_scoring import score_detail
from pipeline.ladder_reward import compute_reward
from pipeline.step_3_scorer import empty_scores, score_submission


def _atomic_bytes(path: Path, value: bytes) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=".receipt-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _atomic_json(path: Path, value: dict) -> None:
    _atomic_bytes(path, json.dumps(value, allow_nan=False, indent=2).encode())


def collect_feedback_receipts(source: Path, destination: Path) -> dict:
    """Preserve private feedback evidence for QC after the feedback daemon has drained.

    Harbor downloads the verifier directory after final execution. It is not mounted
    in the research-agent jail. Exact completed bytes, and explicit incomplete-file
    markers, survive even if the subsequent final search fails.
    """
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    entries = []
    for path in sorted(source.glob("loop-test-*.json")):
        if not re.fullmatch(r"loop-test-[0-9]+\.json", path.name):
            continue
        entry = {"filename": path.name, "status": "unreadable"}
        descriptor = None
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            information = os.fstat(descriptor)
            if not stat.S_ISREG(information.st_mode) or information.st_size > 16 * 1024**2:
                entry["status"] = "invalid_file"
            else:
                with os.fdopen(descriptor, "rb") as handle:
                    descriptor = None
                    raw = handle.read(16 * 1024**2 + 1)
                if len(raw) != information.st_size:
                    entry["status"] = "changed_during_collection"
                else:
                    _atomic_bytes(destination / path.name, raw)
                    entry.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
                    try:
                        parsed = json.loads(raw)
                        complete = (isinstance(parsed, dict)
                                    and isinstance(parsed.get("scores"), dict)
                                    and isinstance(parsed.get("search"), dict)
                                    and isinstance(parsed.get("evaluation_sha256"), str))
                    except (ValueError, UnicodeError):
                        complete = False
                    entry["status"] = "complete" if complete else "incomplete"
        except OSError:
            pass
        finally:
            if descriptor is not None:
                os.close(descriptor)
        entries.append(entry)
    manifest = {"schema_version": 1, "purpose": "private_feedback_evidence", "files": entries}
    _atomic_json(destination / "collection_manifest.json", manifest)
    return manifest


def _heartbeat(stop: threading.Event) -> None:
    while not stop.wait(30):
        print("[rtl-flow] trusted full evaluation is running", flush=True)


def main() -> int:
    logs = Path("/logs/verifier")
    logs.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    stop = threading.Event()
    heartbeat = threading.Thread(target=_heartbeat, args=(stop,), daemon=True)
    heartbeat.start()
    detail = {"reward": 0.0, "correctness": 0, "reference_failed": 1, "refs_available": 0}
    try:
        # Drain cancels and reaps an in-flight feedback run before final resource ownership.
        subprocess.run(["/usr/local/bin/loop-test", "drain"], check=True, timeout=60)
        collect_feedback_receipts(TESTS_DIR / "run_receipts", logs / "loop_test_receipts")
        result = score_submission(Path("/app"), TESTS_DIR, profile="final")
        scores = result["scores"]
        detail.update(scores)
        detail["correctness"] = int(scores["valid"])
        _atomic_json(logs / "run_receipt.json", result)
        try:
            detail.update(compute_reward(scores["hypervolume"], bool(scores["valid"]),
                                         TESTS_DIR, result["evaluation_sha256"]))
        except (OSError, ValueError, KeyError, TypeError):
            print("[rtl-flow] reference calibration is unavailable or invalid", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
    except Exception:
        detail.update(empty_scores(time.monotonic() - started))
        traceback.print_exc(file=sys.stderr)
    finally:
        stop.set()
        heartbeat.join(timeout=1)
        detail["verifier_wall_sec"] = time.monotonic() - started
        _atomic_json(logs / "reward_detail.json", score_detail(detail))
        _atomic_json(logs / "reward.json", {"reward": detail["reward"]})
    print(json.dumps(detail, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

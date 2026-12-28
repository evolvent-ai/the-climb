"""Private, fixed ESMFold worker. No submitted Python is imported here."""
from __future__ import annotations

import ctypes
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys


def main() -> int:
    parent_pid, request_path, output_path = int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    # A daemon crash must not leave an unmetered GPU workload alive. Do this
    # before importing torch, and close the parent-death race after prctl.
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise RuntimeError("cannot establish folding worker parent-death signal")
    if os.getppid() != parent_pid:
        return 1
    request = json.loads(request_path.read_text())
    module_path = Path(__file__).resolve().parent / "_handout/lib/scoring.py"
    spec = importlib.util.spec_from_file_location("_private_fold_scoring", module_path)
    scoring = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = scoring
    spec.loader.exec_module(scoring)
    paths = scoring.fold_sequences(
        request["sequences"], str(request_path.parent / "pdbs"),
        device=f"cuda:{request['device_index']}")
    result = {"pdbs": [Path(path).read_text() for path in paths]}
    output_path.write_text(json.dumps(result, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

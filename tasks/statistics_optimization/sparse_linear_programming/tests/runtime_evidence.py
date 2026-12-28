"""Freeze installed software bytes and collect trusted calibration-worker identity."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess


RUNTIME_ROOTS = (
    "/opt/task-build-inputs", "/opt/task-runtime/venv", "/opt/task-reference",
    "/usr/local/cuda-12.4", "/usr/local/julia-1.11.7",
    "/usr/local/lib/python3.10/dist-packages", "/usr/lib/x86_64-linux-gnu", "/usr/bin",
)
RUNTIME_MANIFEST = Path("/opt/task-runtime/runtime_manifest.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def freeze_runtime(output: Path) -> None:
    """Run during image construction, after installing scientific dependencies.

    Runtime roots and package metadata bind the compiler, CUDA, Julia, Python,
    fixed C dependencies and HPR system image. Host GPU drivers are supplied by
    Modal and are recorded separately for each calibration worker.
    """
    files = {}
    paths = [Path("/var/lib/dpkg/status"), Path("/etc/os-release")]
    for name in RUNTIME_ROOTS:
        root = Path(name)
        if not root.is_dir():
            raise ValueError(f"missing scientific runtime: {root}")
        paths.extend(root.rglob("*"))
    for path in sorted(paths):
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        if path.is_symlink():
            files[str(path)] = {"symlink": os.readlink(path)}
        elif path.is_file():
            files[str(path)] = {"sha256": _sha256(path), "bytes": path.stat().st_size}
    output.write_text(json.dumps({"schema_version": 1, "roots": RUNTIME_ROOTS,
                                  "files": files}, sort_keys=True, indent=2) + "\n")


def gpu_identity() -> dict[str, str]:
    output = subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total,power.limit",
        "--format=csv,noheader,nounits",
    ], text=True, timeout=20)
    rows = list(csv.reader(output.splitlines(), skipinitialspace=True))
    if len(rows) != 1:
        raise ValueError("calibration requires one exclusive GPU")
    return dict(zip(("gpu_name", "gpu_uuid", "driver_version", "gpu_memory_mb", "power_limit_w"),
                    rows[0], strict=True))


def worker_record(report_path: Path, *, sandbox_id: str, cpus: int, memory_mb: int,
                  protocol: dict[str, str]) -> dict:
    """Bind an operator-owned complete report to the allocated worker and software."""
    cpu_model = next(line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                     if line.startswith("model name"))
    return {
        "schema_version": 1, "sandbox_id": sandbox_id, "cpus": cpus, "memory_mb": memory_mb,
        "cpu_model": cpu_model, **gpu_identity(), "protocol_files": protocol,
        "runtime_manifest_sha256": _sha256(RUNTIME_MANIFEST), "report_sha256": _sha256(report_path),
    }


def require_h100() -> dict[str, str]:
    """Reject automatic device substitutions outside the calibrated hardware."""
    identity = gpu_identity()
    if identity["gpu_name"] != "NVIDIA H100 80GB HBM3":
        raise ValueError("evaluation requires the calibrated H100 SXM GPU")
    return identity


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUNTIME_MANIFEST)
    freeze_runtime(parser.parse_args().output)

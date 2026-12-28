"""Run compiled RTL using the repository-owned candidate executor.

The original programs are public immutable inputs. Verification and original
trace postprocessing remain in the caller. Submission capture and RTL interface
enforcement are separate evaluator responsibilities.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from threading import Event
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
from process_runner import run_shared

EXECUTOR = Path(os.environ.get("TASK_INFRA_DIR", "/opt/task_infra")) / "candidate_exec.py"


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def prepare_inputs(host: Path, programs: dict[int, Path]) -> tuple[Path, dict]:
    """Materialize only the original ELF files in the shared public model mount."""
    if os.geteuid() != 0:
        raise PermissionError("Shared execution requires the root evaluation/development controller")
    originals = {"cheshire.elf": host,
                 **{f"multicast_{size}.elf": path for size, path in programs.items()}}
    hashes = {name: digest(path) for name, path in originals.items()}
    key = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    base = Path("/models")
    base.mkdir(exist_ok=True)
    target = base / f"task_noc_software_{key}"
    if not target.exists():
        staging = Path(tempfile.mkdtemp(prefix="task_noc_software_", dir=base))
        try:
            for name, path in originals.items():
                shutil.copyfile(path, staging / name)
                if digest(staging / name) != hashes[name] or digest(path) != hashes[name]:
                    raise ValueError(f"Original program changed during input preparation: {name}")
                (staging / name).chmod(0o444)
            staging.chmod(0o555)
            try:
                staging.rename(target)
            except FileExistsError:
                # Another controller may have prepared this identical public set.
                pass
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    if (target.is_symlink() or not target.is_dir()
            or {path.name for path in target.iterdir()} != set(hashes)
            or any((target / name).is_symlink() or digest(target / name) != expected
                   for name, expected in hashes.items())):
        raise ValueError("The shared original-program bundle differs from its inputs")
    return target, {"inputs_sha256": hashes, "executor_sha256": digest(EXECUTOR),
                    "adapter_sha256": digest(Path(__file__))}


def run_simulation(command: list[str], directory: Path, *, simulator: Path,
                   env: dict[str, str], timeout: float,
                   cancel_event: Event | None = None) -> dict:
    # The simulator receives only its raw-output exchange. Supervisor receipts
    # and the original checker files remain outside its writable mount.
    exchange = directory.with_name(directory.name + ".simulation-output")
    exchange.mkdir(parents=True, exist_ok=False)
    (exchange / "logs").mkdir()
    usage = exchange / "simulation.usage.json"
    timed = ["/usr/bin/env", "--chdir=/output", "/usr/bin/time", "-o", str(usage), "-f",
             '{"wall_time_s":%e,"peak_memory_kib":%M}', *command]
    record = {"command": command, "timeout": False, "cancelled": False, "exit_code": None,
              "execution_mode": "shared",
              "memory_method": "GNU time maximum child RSS; not aggregate process-tree memory"}
    started = time.monotonic()
    process_directory = directory.with_name(directory.name + ".simulation-process")
    execution = run_shared(
        timed, process_directory, artifact_dir=simulator.parent, exchange_dir=exchange,
        venv_dir=EXECUTOR.parent, env=env, timeout=timeout, cancel_event=cancel_event,
    )
    record.update(exit_code=execution["exit_code"], timeout=execution["timed_out"],
                  cancelled=execution["cancelled"])
    transcript = (process_directory / "stdout.log").read_bytes() + (process_directory / "stderr.log").read_bytes()
    (directory / "simulation.log").write_bytes(transcript)
    record["wall_time_s"] = time.monotonic() - started
    if usage.exists():
        for line in usage.read_text().splitlines():
            if line.startswith("{"):
                record["usage"] = json.loads(line)
    if record["exit_code"] == 0 and not record["timeout"] and not record["cancelled"]:
        # The namespace has stopped. Move raw files on the same filesystem;
        # never merge them over private controller diagnostics.
        for source in exchange.iterdir():
            target = directory / source.name
            if source.is_symlink() or (source.is_dir() and any(p.is_symlink() for p in source.rglob("*"))):
                raise ValueError("Simulator outputs must not contain symlinks")
            if target.name == "logs" and target.is_dir() and not any(target.iterdir()):
                target.rmdir()
            if target.exists() or target.is_symlink():
                raise ValueError(f"Simulator output collides with controller file: {source.name}")
            source.rename(target)
    return record

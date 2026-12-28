"""Execute the fixed interface through the shared candidate sandbox."""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import cache
from pathlib import Path

MAX_RESPONSE_BYTES = 64 * 1024 * 1024
MAX_JAIL_WORKERS = 4
_CANDIDATE_EXEC = os.path.join(
    os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"), "candidate_exec.py"
)


@cache
def _load_candidate_exec():
    spec = importlib.util.spec_from_file_location("task_candidate_exec", _CANDIDATE_EXEC)
    if spec is None or spec.loader is None:
        raise OSError(f"candidate executor unavailable at {_CANDIDATE_EXEC}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _direct_local_run(
    command: list[str], *, app_dir: str, env: dict[str, str], timeout: float
) -> subprocess.CompletedProcess[bytes]:
    """Explicit non-root development fallback; production can never enter it."""
    if os.geteuid() == 0 or os.environ.get("TASK_UNSAFE_LOCAL_RUN") != "1":
        raise PermissionError(
            "candidate_exec requires root; unsafe local fallback is disabled"
        )
    return subprocess.run(
        command,
        cwd=app_dir,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )


def _read_responses(path: Path, expected: int) -> list[dict]:
    try:
        opened = path.lstat()
    except OSError:
        return []
    if not stat.S_ISREG(opened.st_mode) or opened.st_size > MAX_RESPONSE_BYTES:
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return []
    if len(lines) != expected:
        return []
    outputs: list[dict] = []
    for line in lines:
        try:
            value = json.loads(line)
        except (TypeError, ValueError, json.JSONDecodeError):
            return []
        if not isinstance(value, dict) or value.get("status") not in ("ok", "error"):
            return []
        outputs.append(value)
    return outputs


def _run_shard(
    worker_index: int,
    indexed_requests: list[tuple[int, dict]],
    *,
    app_dir: str,
    executable: str,
    scratch_root: Path,
    timeout: float,
) -> tuple[list[int], list[dict], str]:
    scratch = scratch_root / f"worker-{worker_index}"
    scratch.mkdir(mode=0o700)
    request_path = scratch / "requests.jsonl"
    response_path = scratch / "responses.jsonl"
    with request_path.open("w", encoding="utf-8") as handle:
        for _, item in indexed_requests:
            handle.write(json.dumps(item, separators=(",", ":"), allow_nan=False))
            handle.write("\n")
    os.chmod(request_path, 0o644)
    controller = (
        os.environ.get("TASK_GRADER_PYTHON", "/opt/frontierstats-venv/bin/python")
        if os.geteuid() == 0
        else sys.executable
    )
    command = [
        controller,
        "-I",
        os.path.join(app_dir, "interface.py"),
        "--candidate-python",
        executable,
        "--input",
        str(request_path),
        "--output",
        str(response_path),
    ]
    child_env = dict(os.environ)
    child_env.update(
        {
            "HOME": "/tmp",
            "TMPDIR": "/tmp",
            "PYTHONPATH": app_dir,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    if os.geteuid() == 0:
        child_env["TASK_JAILED_CASE_ISOLATION"] = "1"
        completed = _load_candidate_exec().run(
            command,
            artifact_dir=app_dir,
            output_dir=str(scratch),
            venv_dir=os.path.dirname(os.path.dirname(executable)),
            extra_ro_dirs=(os.path.dirname(os.path.dirname(controller)),),
            env=child_env,
            timeout=timeout,
            disable_persistent_ipc=True,
        )
    else:
        completed = _direct_local_run(
            command, app_dir=app_dir, env=child_env, timeout=timeout
        )
    outputs = (
        _read_responses(response_path, len(indexed_requests))
        if completed.returncode == 0
        else []
    )
    stderr = completed.stderr.decode("utf-8", "replace")[-1000:]
    return [index for index, _ in indexed_requests], outputs, stderr


def run_suite(
    app_dir: str,
    records: list[dict],
    timeout_s: float,
    python_executable: str | None = None,
) -> dict:
    app_dir = os.path.abspath(app_dir)
    executable = python_executable or os.path.join(app_dir, ".venv", "bin", "python")
    if not (os.path.isfile(executable) or os.path.islink(executable)):
        return {"status": "error", "outputs": [], "elapsed_s": 0.0}
    if not records:
        return {"status": "error", "outputs": [], "elapsed_s": 0.0}
    requests = [
        (index, {"instance": record["instance"], "seed": int(record["candidate_seed"])})
        for index, record in enumerate(records)
    ]
    timeout = max(float(timeout_s), 0.1)
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="frontierstats_workers_") as temporary:
            worker_count = min(MAX_JAIL_WORKERS, len(requests))
            shards: list[list[tuple[int, dict]]] = [[] for _ in range(worker_count)]
            for position, request in requests:
                shards[position % worker_count].append((position, request))
            ordered: list[dict | None] = [None] * len(requests)
            stderr_parts: list[str] = []
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = [
                    executor.submit(
                        _run_shard,
                        worker_index,
                        shard,
                        app_dir=app_dir,
                        executable=executable,
                        scratch_root=Path(temporary),
                        timeout=timeout,
                    )
                    for worker_index, shard in enumerate(shards)
                ]
                for future in as_completed(futures):
                    indices, shard_outputs, stderr = future.result()
                    stderr_parts.append(stderr)
                    if len(indices) != len(shard_outputs):
                        continue
                    for index, output in zip(indices, shard_outputs, strict=True):
                        ordered[index] = output
            outputs = [output for output in ordered if output is not None]
            return {
                "status": "ok" if len(outputs) == len(records) else "error",
                "outputs": outputs,
                "elapsed_s": time.monotonic() - started,
                "jail_workers": worker_count,
                "stderr_tail": "\n".join(stderr_parts)[-4000:],
            }
    except (OSError, subprocess.SubprocessError, ValueError):
        return {
            "status": "error",
            "outputs": [],
            "elapsed_s": time.monotonic() - started,
        }

"""Trusted parent-process runner for one independent target attempt."""

from __future__ import annotations

import importlib.util
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from lp_protocol import INPUT_MAGIC, OUTPUT_MAGIC, CandidateOutput, LPInput, read_output, write_input


@dataclass(frozen=True)
class CandidateRun:
    status: str
    elapsed_seconds: float
    returncode: int | None
    output: CandidateOutput | None
    error: str


def _drop_to_nobody() -> None:
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)


def _kill_process_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _load_candidate_exec(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("task_candidate_exec", path)
    if spec is None or spec.loader is None:
        raise OSError(f"candidate executor unavailable at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if not callable(getattr(module, "run", None)):
        raise OSError(f"candidate executor at {path} has no run()")
    return module


def run_candidate(
    binary: Path,
    instance: LPInput,
    *,
    target: float,
    wall_cap_seconds: float,
    algorithm_seed: int,
    drop_privileges: bool = True,
    candidate_exec_path: Path | None = None,
    runtime_dir: Path | None = None,
    venv_dir: Path | None = None,
    input_magic: bytes = INPUT_MAGIC,
    output_magic: bytes = OUTPUT_MAGIC,
) -> CandidateRun:
    """Execute one candidate attempt and parse its untrusted certificate.

    ``candidate_exec_path`` selects the production path: the binary and its
    single instance are mounted read-only, while only a dedicated output
    directory is staged through the jail's writable mount.  Keeping the large
    LP input out of that staging tree avoids two verifier-side copies before
    and after every attempt.  The fixed runtime directory is mounted read-only
    and networking is removed by the shared executor.  The direct subprocess
    path remains available only for small QC/unit tests and pre-release pilots.
    """

    binary = binary.resolve(strict=True)
    if candidate_exec_path is not None:
        candidate_exec_path = candidate_exec_path.resolve(strict=True)
        if runtime_dir is None or venv_dir is None:
            raise ValueError("jailed execution requires runtime_dir and venv_dir")
        # Keep the grader-chosen mount name: a trusted reference runtime can
        # live behind a symlink into the masked grader tree while its compiled
        # Julia image retains the stable /opt/task-reference namespace path.
        runtime_dir = runtime_dir.absolute()
        runtime_dir.resolve(strict=True)
        venv_dir = venv_dir.resolve(strict=True)
    m, n = instance.matrix.shape
    with tempfile.TemporaryDirectory(prefix="task_cupdlpx_attempt_") as temporary:
        root = Path(temporary)
        input_dir = root / "input"
        binary_dir = root / "binary"
        output_dir = root / "output"
        input_dir.mkdir(mode=0o755)
        binary_dir.mkdir(mode=0o755)
        output_dir.mkdir(mode=0o733)
        # mkdir honors the grader's umask; enforce the intended write-only
        # candidate dropbox permissions before a root parent drops privileges.
        output_dir.chmod(0o733)
        input_path = input_dir / "instance.bin"
        output_path = output_dir / "solution.bin"
        write_input(
            input_path,
            instance,
            target=target,
            wall_cap_seconds=wall_cap_seconds,
            algorithm_seed=algorithm_seed,
            magic=input_magic,
        )
        # The unprivileged child may traverse the root but cannot modify input.
        root.chmod(0o755)
        if candidate_exec_path is not None:
            staged_binary = binary_dir / "candidate"
            shutil.copyfile(binary, staged_binary)
            staged_binary.chmod(0o755)
            started = time.monotonic()
            executor = _load_candidate_exec(candidate_exec_path)
            try:
                process_result = executor.run(
                    [str(staged_binary), str(input_path), str(output_path)],
                    artifact_dir=str(runtime_dir),
                    output_dir=str(output_dir),
                    venv_dir=str(venv_dir),
                    env=dict(os.environ),
                    timeout=wall_cap_seconds,
                    ro_binds=(str(input_dir), str(binary_dir)),
                )
            except subprocess.TimeoutExpired:
                return CandidateRun(
                    status="timeout",
                    elapsed_seconds=time.monotonic() - started,
                    returncode=None,
                    output=None,
                    error="parent wall-clock deadline exceeded",
                )
            elapsed = time.monotonic() - started
            if process_result.returncode != 0:
                stderr = (process_result.stderr or b"").decode("utf-8", "replace")
                diagnostic = stderr or (process_result.stdout or b"").decode("utf-8", "replace")
                if process_result.returncode in (125, 126, 127) or stderr.lstrip().startswith(
                    ("candidate_exec:", "bwrap:", "setpriv:")
                ):
                    raise RuntimeError(
                        f"candidate launcher failed with status {process_result.returncode}: "
                        f"{diagnostic[-500:]}"
                    )
                return CandidateRun(
                    status="runtime_error",
                    elapsed_seconds=elapsed,
                    returncode=process_result.returncode,
                    output=None,
                    error=(
                        f"candidate exited with status {process_result.returncode}: "
                        f"{diagnostic[-500:]}"
                    ),
                )
            try:
                output = read_output(output_path, variables=n, constraints=m, magic=output_magic)
            except (OSError, ValueError) as error:
                return CandidateRun(
                    status="invalid_output",
                    elapsed_seconds=elapsed,
                    returncode=process_result.returncode,
                    output=None,
                    error=str(error),
                )
            return CandidateRun(
                status="ok",
                elapsed_seconds=elapsed,
                returncode=process_result.returncode,
                output=output,
                error="",
            )

        preexec = _drop_to_nobody if drop_privileges and os.geteuid() == 0 else None
        started = time.monotonic()
        process = subprocess.Popen(
            [str(binary), str(input_path), str(output_path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            preexec_fn=preexec,
        )
        try:
            returncode = process.wait(timeout=wall_cap_seconds)
        except subprocess.TimeoutExpired:
            _kill_process_group(process)
            process.wait()
            return CandidateRun(
                status="timeout",
                elapsed_seconds=time.monotonic() - started,
                returncode=None,
                output=None,
                error="parent wall-clock deadline exceeded",
            )
        finally:
            if process.poll() is not None:
                _kill_process_group(process)
        if returncode != 0:
            return CandidateRun(
                status="runtime_error",
                elapsed_seconds=time.monotonic() - started,
                returncode=returncode,
                output=None,
                error=f"candidate exited with status {returncode}",
            )
        try:
            output = read_output(output_path, variables=n, constraints=m, magic=output_magic)
        except (OSError, ValueError) as error:
            return CandidateRun(
                status="invalid_output",
                elapsed_seconds=time.monotonic() - started,
                returncode=returncode,
                output=None,
                error=str(error),
            )
        return CandidateRun(
            status="ok",
            elapsed_seconds=time.monotonic() - started,
            returncode=returncode,
            output=output,
            error="",
        )

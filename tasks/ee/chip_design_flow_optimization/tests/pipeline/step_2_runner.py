"""One shared source-capture and trusted online-search path for loop-test and final."""
from __future__ import annotations

import importlib.util
import subprocess
import time
from pathlib import Path

from .eda_broker import EdaBroker, SearchLimits, drive_protocol
from .eda_flow import EvaluatorConfig
from .run_workspace import run_workspace
from .step_1_submission import CapturedSubmission, capture_submission


class TrustedSetupError(RuntimeError):
    """The protected executor could not be loaded before candidate execution."""


def _candidate_executor():
    path = Path("/opt/task_infra/candidate_exec.py")
    spec = importlib.util.spec_from_file_location("openroad_candidate_exec", path)
    if spec is None or spec.loader is None:
        raise OSError("shared candidate executor is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _candidate_env() -> dict[str, str]:
    return {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "TMPDIR": "/output/tmp", "XDG_CACHE_HOME": "/output/cache",
        "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2", "HF_HUB_OFFLINE": "1",
    }


def run_search(submission: CapturedSubmission, evaluator_config: EvaluatorConfig, *,
               domain: dict, baseline: dict, limits: SearchLimits, started_at: float,
               workspace: Path) -> dict:
    """Execute the frozen tuner with typed requests into the parent-owned EDA broker."""
    private = workspace / "private"
    exchange = workspace / "exchange"
    private.mkdir(mode=0o700)
    exchange.mkdir(mode=0o700)
    (exchange / "tmp").mkdir()
    (exchange / "cache").mkdir()
    broker = None
    proc = None
    try:
        broker = EdaBroker(domain=domain, baseline=baseline, evaluator_config=evaluator_config,
                           limits=limits, work_dir=private / "jobs", started_at=started_at)
        try:
            executor = _candidate_executor()
        except Exception as exc:
            raise TrustedSetupError("shared candidate executor could not be loaded") from exc
        proc = executor.popen(
            [str(submission.venv_dir / "bin" / "python"), str(submission.source_dir / "interface.py"),
             "--protocol-jsonl"],
            artifact_dir=str(submission.source_dir), exchange_dir=str(exchange),
            venv_dir=str(submission.venv_dir), env=_candidate_env(),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        result = drive_protocol(proc, broker, private / "worker.stderr")
        stderr_file = private / "worker.stderr"
        if stderr_file.exists():
            with stderr_file.open("rb") as stream:
                stream.seek(max(0, stderr_file.stat().st_size - 65_536))
                result["worker_stderr_tail"] = stream.read().decode("utf-8", "replace")
        return result
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        if broker is not None:
            broker.close()


def run_submission(app_dir: str | Path, tests_dir: str | Path, evaluator_config: EvaluatorConfig, *,
                   domain: dict, baseline: dict, limits: SearchLimits,
                   venv_dir: str | Path | None = None) -> dict:
    """Capture and run once under the same whole-run cap for both official callers.

    The cap begins before source/environment capture, and reserves cleanup time.
    No prior archive, checkpoint, candidate score, dependency install or network
    access is substituted for the fresh source execution. Large transient EDA
    files are removed; returned trusted records and the bounded stderr tail let
    the caller write its private QC receipt.
    """
    started_at = time.monotonic()
    result = {"valid": False, "error": "", "records": [], "counts": {"grt": 0, "post_route": 0, "cache_hits": 0},
              "wall_sec": 0.0, "deadline_reached": False, "source_receipt": {}}
    try:
        with run_workspace(deadline=started_at + limits.wall_sec) as workspace:
            with capture_submission(app_dir, tests_dir, deadline=started_at + limits.wall_sec - limits.cleanup_sec,
                                    venv_dir=venv_dir, staging_parent=workspace) as submission:
                result["source_receipt"] = submission.receipt
                result.update(run_search(submission, evaluator_config, domain=domain, baseline=baseline,
                                         limits=limits, started_at=started_at, workspace=workspace))
    except Exception as exc:
        result.update(valid=False, error=f"{type(exc).__name__}: {exc}")
        if isinstance(exc, TrustedSetupError):
            result["trusted_setup_error"] = True
    finally:
        result["wall_sec"] = time.monotonic() - started_at
    return result

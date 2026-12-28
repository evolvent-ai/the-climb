#!/usr/bin/env python3
"""Design-B re-run: propagate a hidden panel with the agent's policy code.

The grader never scores an artifact the agent left behind and never imports
candidate code. It stages a **pristine** copy of the fixed tree from the handout
(never from ``/app``), runs ``run_panel.py`` from that copy under a
grader-controlled interpreter with ``-E -s`` so no agent-set ``PYTHONPATH`` or
user site-packages can reach it. That worker talks to the restored
``/app/interface.py`` only through newline-delimited JSON; the interface runs
under the agent's own venv and can return nothing but schema-bounded plans.

Consequence, and the reason the staging matters: predictions are produced
exclusively by restored, unmodified worker code. A policy may compute anything
it likes internally, including an exact solve at this system size, and still has
no channel through which that number can reach the scorer.

Confinement (house pattern). Process separation is what the task guarantees;
confinement is the grader's. On a scored run this module resolves the shared
``candidate_exec`` helper (``$TASK_INFRA_DIR/candidate_exec.py``, default
``/opt/task_infra``) and names it to the worker, which routes the policy child
through it: candidate source bound read-only, one writable exchange directory,
and a network context with no route out. This task's verifier container is
``network_mode = "public"`` and cannot be switched to none mid-run, so that
confinement is the only thing standing between a scored policy and the open
network. No namespace or privilege machinery lives in ``tests/`` -- it all
belongs to the shared helper outside the task tree.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

# Trusted simulator code staged from the grader-owned handout. Public ``dev.py``
# remains an editable development copy under /app and is never used for scoring.
TRUSTED_FILES = ["run_panel.py"]
TRUSTED_PACKAGE = "oqmd"
DEFAULT_POLICY_CALL_TIMEOUT_SEC = 300.0
INTERFACE_CHECK_STDERR_TAIL_BYTES = 4096
PROCESS_REAP_TIMEOUT_SEC = 5.0
SYSTEM_ONLY_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"


def canonical_candidate_env() -> dict[str, str]:
    """Fresh environment shared by preflight and every policy child."""
    return {
        "PATH": SYSTEM_ONLY_PATH,
        "HOME": "/tmp",
        "TMPDIR": "/tmp",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        # One CPU code path on every x86-64 host with AVX2 and FMA, the one the
        # rungs were signed on: OpenBLAS Haswell kernels in both bundled
        # libraries, numpy loops at most X86_V3. Without these an AVX512 host
        # would select AVX512 BLAS kernels and X86_V4/AVX512 numpy loops.
        # A host without AVX2 and FMA cannot run the Haswell kernels.
        "OPENBLAS_CORETYPE": "Haswell",
        "NPY_DISABLE_CPU_FEATURES": "X86_V4,AVX512_ICL,AVX512_SPR",
    }


def _worker_python() -> str:
    """Interpreter that runs the WORKER (not the policy)."""
    explicit = os.environ.get("TASK_WORKER_PYTHON")
    if explicit and os.path.exists(explicit):
        return explicit
    for cand in ("/usr/bin/python3", "/usr/local/bin/python3"):
        if os.path.exists(cand):
            return cand
    return sys.executable


def policy_venv(live_app_dir: str) -> str:
    """Canonical live venv, independent of the selected candidate source."""
    configured = (os.environ.get("TASK_PREBUILT_VENV")
                  or os.path.join(live_app_dir, ".venv"))
    return os.path.abspath(configured)


def policy_python(venv_dir: str) -> str:
    """Return a policy interpreter path rooted strictly in ``venv_dir``."""
    venv = os.path.abspath(venv_dir)
    for name in ("python", "python3"):
        cand = os.path.join(venv, "bin", name)
        if os.path.isfile(cand) or os.path.islink(cand):
            return cand
    return os.path.join(venv, "bin", "python")


def _policy_uid():
    """Unprivileged uid to run candidate code as, or None to stay in-uid.

    Returns None when we are not root (dev boxes, CI without the image), where
    the drop is impossible and the isolation it buys is not required.
    """
    if os.geteuid() != 0:
        return None
    raw = os.environ.get("TASK_POLICY_UID", "").strip()
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    try:
        import pwd
        return pwd.getpwnam("taskpolicy").pw_uid
    except (ImportError, KeyError):
        return None


def _candidate_exec_path():
    """Absolute path of the shared candidate executor, or None when absent.

    Grader-side infra lives outside the task tree; this is the single sanctioned
    reference to it from tests/, matching infra/coresident/AUTHORING.md. Returning
    None is the development case (the agent's dev.py has no such helper), never a
    silent downgrade of a scored run -- the worker treats a named-but-broken
    executor as fatal.
    """
    path = os.path.join(
        os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"), "candidate_exec.py")
    return path if os.path.isfile(path) else None


def _load_executor(path: str):
    """Import the root-owned candidate executor or raise a clear error."""
    try:
        spec = importlib.util.spec_from_file_location("task_candidate_exec", path)
        if spec is None or spec.loader is None:
            raise ImportError("no import loader")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    except Exception as exc:  # noqa: BLE001
        raise OSError(f"candidate executor unavailable at {path}: {exc!r}") from exc


def _drain_stderr_tail(pipe, tail: bytearray) -> None:
    """Continuously drain a child pipe while retaining only a bounded tail."""
    try:
        while True:
            chunk = pipe.read(65536)
            if not chunk:
                return
            tail.extend(chunk)
            overflow = len(tail) - INTERFACE_CHECK_STDERR_TAIL_BYTES
            if overflow > 0:
                del tail[:overflow]
    except (OSError, ValueError):
        return


def _kill_and_reap(proc) -> None:
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=PROCESS_REAP_TIMEOUT_SEC)
    except (OSError, subprocess.TimeoutExpired):
        pass


def _finish_stderr(proc, drain_thread) -> None:
    pipe = getattr(proc, "stderr", None)
    if drain_thread is not None:
        drain_thread.join(PROCESS_REAP_TIMEOUT_SEC)
    if pipe is not None:
        try:
            pipe.close()
        except (OSError, ValueError):
            pass
    if drain_thread is not None and drain_thread.is_alive():
        drain_thread.join(PROCESS_REAP_TIMEOUT_SEC)


def run_interface_check(
        source_root: str, venv_dir: str,
        timeout_sec: float = DEFAULT_POLICY_CALL_TIMEOUT_SEC) -> dict:
    """Run the restored interface's runnability check in the candidate jail."""
    source_root = os.path.abspath(source_root)
    venv_dir = os.path.abspath(venv_dir)
    executor_path = _candidate_exec_path()
    if executor_path is None:
        return {"error": (
            "interface check could not run: candidate executor unavailable"
        )}

    exchange_dir = None
    proc = None
    drain_thread = None
    stderr_tail = bytearray()
    returncode = None
    error = ""
    try:
        executor = _load_executor(executor_path)
        exchange_dir = tempfile.mkdtemp(prefix="task_oqmd_check_", dir="/tmp")
        proc = executor.popen(
            [policy_python(venv_dir), os.path.join(source_root, "interface.py"),
             "--config", os.path.join(source_root, "config.yaml"), "--check"],
            artifact_dir=source_root,
            exchange_dir=exchange_dir,
            venv_dir=venv_dir,
            env=canonical_candidate_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=False,
        )
        if proc.stderr is None:
            raise OSError("candidate executor returned no stderr pipe")
        thread = threading.Thread(
            target=_drain_stderr_tail, args=(proc.stderr, stderr_tail),
            name="task-interface-check-stderr", daemon=True)
        thread.start()
        drain_thread = thread
        try:
            returncode = proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            error = (f"interface check timed out after "
                     f"{float(timeout_sec)} seconds")
            _kill_and_reap(proc)
        except OSError as exc:
            error = f"interface check could not run: {exc!r}"
            _kill_and_reap(proc)
    except Exception as exc:  # noqa: BLE001
        error = f"interface check could not run: {exc!r}"
        if proc is not None:
            _kill_and_reap(proc)
    finally:
        if proc is not None:
            try:
                running = proc.poll() is None
            except Exception:  # noqa: BLE001
                running = True
            if running:
                _kill_and_reap(proc)
            _finish_stderr(proc, drain_thread)
        if exchange_dir is not None:
            shutil.rmtree(exchange_dir, ignore_errors=True)

    tail = bytes(stderr_tail).decode("utf-8", "replace")
    if error:
        return {"error": f"{error}: {tail}" if tail else error}
    if returncode != 0:
        return {"error": f"interface check exited {returncode}: {tail}"}
    return {"error": ""}


def stage_worker(handout_dir: str, dest: str) -> str:
    """Copy the pristine fixed worker tree into ``dest`` and return its path."""
    root = os.path.join(dest, "worker")
    os.makedirs(root, exist_ok=True)
    for rel in TRUSTED_FILES:
        src = os.path.join(handout_dir, rel)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(root, rel))
    pkg_src = os.path.join(handout_dir, TRUSTED_PACKAGE)
    if not os.path.isdir(pkg_src):
        raise FileNotFoundError(
            f"handout is missing the {TRUSTED_PACKAGE} package")
    shutil.copytree(pkg_src, os.path.join(root, TRUSTED_PACKAGE),
                    dirs_exist_ok=True)
    return root


def run_panel(handout_dir: str, app_dir: str, cases, *, label: str,
              wall_sec: float, workers: int = 0,
              call_timeout: float = DEFAULT_POLICY_CALL_TIMEOUT_SEC,
              venv_dir: str | None = None) -> dict:
    """Run ``cases`` with the agent's policy; returns the predictions document.

    The returned dict always has a ``status``: ``ok``, or one of the failure
    categories the coarse feedback channel reports.
    """
    # Decide confinement BEFORE doing any work. Running as root IS the scored
    # path, so a missing executor there is a deployment fault, not a development
    # case: fail closed rather than score a candidate that reached the open
    # network. Non-root is the dev case and is the only one allowed to proceed
    # unconfined.
    candidate_exec_path = _candidate_exec_path()
    if candidate_exec_path is None and os.geteuid() == 0:
        infra = os.environ.get("TASK_INFRA_DIR", "/opt/task_infra")
        return {
            "status": "runtime",
            "infrastructure_error": True,
            "wall_sec": 0.0,
            "error": (
                f"scored run (uid 0) but no candidate executor at "
                f"{os.path.join(infra, 'candidate_exec.py')} — refusing to run "
                "candidate code unconfined on a public network. The image bakes "
                "the shared executor at /opt/task_infra via infra/coresident/"
                "install.sh; the image is missing its required runtime."
            ),
        }

    scratch = tempfile.mkdtemp(prefix="task_oqmd_run_")
    try:
        # Keep the worker scratch at tempfile's root-private 0700. Candidate
        # code needs only the restored interface/config/source under /app; it
        # must not traverse grader scratch to read cases or rewrite predictions.
        root = stage_worker(handout_dir, scratch)
        panel_path = os.path.join(scratch, "panel.json")
        out_path = os.path.join(scratch, "predictions.json")
        fd = os.open(panel_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            json.dump({"cases": cases}, fh)
        source_root = os.path.abspath(app_dir)
        venv_dir = os.path.abspath(venv_dir or policy_venv(source_root))
        cmd = [
            _worker_python(), "-E", "-s", os.path.join(root, "run_panel.py"),
            "--cases", panel_path, "--out", out_path,
            "--source-root", source_root,
            "--interface", os.path.join(source_root, "interface.py"),
            "--config", os.path.join(source_root, "config.yaml"),
            "--policy-python", policy_python(venv_dir),
            "--label", label,
            "--wall-sec", str(float(wall_sec)),
            "--workers", str(int(workers)),
            "--call-timeout", str(float(call_timeout)),
        ]
        policy_uid = _policy_uid()
        if policy_uid is not None:
            cmd += ["--policy-uid", str(policy_uid)]
        env = canonical_candidate_env()
        if candidate_exec_path:
            env["TASK_CANDIDATE_EXEC"] = candidate_exec_path
        started = time.perf_counter()
        # hard-kill net: the scoring deadline is wall_sec, enforced inside
        # run_panel.py; this grace only stops a wedged process.
        kill_after = max(60.0, float(wall_sec) + 120.0)
        try:
            proc = subprocess.run(cmd, cwd=scratch, env=env, timeout=kill_after,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "wall_sec": time.perf_counter() - started,
                    "error": "worker hard-kill grace exceeded"}
        elapsed = time.perf_counter() - started
        if not os.path.exists(out_path):
            tail = (proc.stderr or proc.stdout or b"").decode("utf-8", "replace")
            return {"status": "runtime", "wall_sec": elapsed,
                    "infrastructure_error": True,
                    "error": f"worker exit {proc.returncode}: {tail[-800:]}"}
        with open(out_path) as fh:
            doc = json.load(fh)
        # Exit 3 is the worker's documented candidate-invalid result. A worker
        # claiming success after a nonzero exit did not complete its protocol.
        if not isinstance(doc, dict) or (proc.returncode != 0 and doc.get("status") == "ok"):
            return {"status": "runtime", "wall_sec": elapsed,
                    "infrastructure_error": True,
                    "error": f"trusted worker returned an invalid result (exit {proc.returncode})"}
        doc["wall_sec"] = doc.get("wall_sec", elapsed)
        doc["worker_stderr"] = (proc.stderr or b"").decode("utf-8", "replace")[-800:]
        return doc
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":  # pragma: no cover - manual smoke path
    if len(sys.argv) != 4:
        raise SystemExit("usage: step_2_runner.py <handout_dir> <app_dir> <panel.json>")
    with open(sys.argv[3]) as fh:
        panel = json.load(fh)
    res = run_panel(sys.argv[1], sys.argv[2],
                    panel["cases"] if isinstance(panel, dict) else panel,
                    label="SMOKE", wall_sec=900.0)
    print(json.dumps({k: v for k, v in res.items() if k != "cases"}, indent=2))

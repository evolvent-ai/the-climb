"""Parent side of the fixed policy-interface broker.

The trusted worker never imports candidate code. It launches the restored
top-level ``interface.py`` under the agent's venv and exchanges only
newline-delimited JSON with it: scalar/list statistics out, schema-bounded plans
back. There is no shared memory, handle, pickle, or prediction result channel.

On a scored run the launch goes through the grader-supplied candidate executor
(``TASK_CANDIDATE_EXEC``), with the app source mounted read-only. Development runs
use a plain subprocess while retaining the same process separation.
"""
from __future__ import annotations

from collections import deque
import importlib.util
import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import threading


_PROCESS_REAP_TIMEOUT_SEC = 5.0
_STDERR_DRAIN_POLL_SEC = 0.1
_STDERR_TAIL_LINES = 200


def _load_executor(path: str):
    """Import the grader's shared candidate executor from an absolute path."""
    spec = importlib.util.spec_from_file_location("task_candidate_exec", path)
    if spec is None or spec.loader is None:
        raise OSError(f"candidate executor unavailable at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _jailed_launch(executor_path, cmd, source_root, child_env,
                   exchange_root=None):
    """Start the policy child inside the grader's confined execution context.

    The executor binds the app source read-only, gives the child exactly one
    writable directory, and confines it to a network context with no route out.
    The fixed interface is launched directly from the source mount; nothing is
    copied into the exchange directory.

    Returns ``(proc, exchange_dir)``. Raises on any failure so the caller can
    decide whether falling back is legitimate.
    """
    executor = _load_executor(executor_path)
    # Bind the venv the interpreter ACTUALLY comes from. It is usually
    # <app>/.venv, but a prebuilt image can point TASK_PREBUILT_VENV elsewhere, and
    # binding the wrong root would leave argv[0] missing inside the jail.
    venv_dir = os.path.dirname(os.path.dirname(os.path.abspath(cmd[0])))
    # The panel-owned parent is root-owned traverse-only (0711) on scored runs;
    # this unpredictable leaf remains private until candidate_exec chowns it to
    # the policy uid and binds only the leaf at /output.
    exchange = tempfile.mkdtemp(
        prefix="task_policy_xchg_",
        dir=exchange_root if exchange_root is not None else "/tmp")
    try:
        proc = executor.popen(
            list(cmd),
            artifact_dir=os.path.abspath(source_root),
            exchange_dir=exchange,
            venv_dir=venv_dir,
            env=child_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bind_owner_lifetime=True,
        )
    except BaseException:
        # Never leave the exchange directory behind on a failed launch; the
        # caller has no handle to it if we do not return.
        shutil.rmtree(exchange, ignore_errors=True)
        raise
    return proc, exchange


class PolicyError(RuntimeError):
    """The policy process failed, timed out, or answered off-schema."""


class PolicyBroker:
    """Talks to a policy process; mirrors the in-process policy interface."""

    def __init__(self, python_exe: str, interface_path: str, config_path: str,
                 source_root: str,
                 timeout: float = 300.0, env: dict | None = None,
                 policy_uid: int | None = None,
                 exchange_root: str | None = None):
        self.timeout = float(timeout)
        self.proc = None
        self._exchange = None
        self._drain = None
        self._drain_stop = threading.Event()
        self._call_thread = None
        self._call_lock = threading.Lock()
        self._shutdown_requested = threading.Event()
        self._transport_lock = threading.Lock()
        self._transport_finished = True
        self._stderr = deque(maxlen=_STDERR_TAIL_LINES)
        self._closed = False
        self.calls = 0
        cmd = [python_exe, "-u", interface_path, "--config", config_path]
        child_env = dict(env or os.environ)
        child_env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
        # Scored runs hand us an unprivileged id. Candidate code then runs under
        # a uid that cannot read the case document, cannot write the predictions
        # the scorer reads, and cannot reach this process's /proc/<pid>/fd --
        # the three things that would otherwise let it bypass the plan schema.
        # Dev runs pass None and stay in-uid.
        cred = {}
        if policy_uid is not None and os.geteuid() == 0:
            cred = {"user": int(policy_uid), "group": int(policy_uid)}
        # Scored path: the grader names a shared executor and we are root, so the
        # policy child is confined rather than merely separated. Any failure here
        # is fatal on purpose -- silently degrading to the unconfined path would
        # hand a scored candidate the verifier's public network, which is exactly
        # what this route exists to prevent.
        executor_path = (child_env.get("TASK_CANDIDATE_EXEC")
                         or os.environ.get("TASK_CANDIDATE_EXEC"))
        # This is a trusted worker-to-broker selector, not candidate input.
        # Resolve it before stripping it from both confined and plain children.
        child_env.pop("TASK_CANDIDATE_EXEC", None)
        try:
            if executor_path and os.geteuid() == 0:
                launch_args = (executor_path, cmd, source_root, child_env)
                if exchange_root is None:
                    self.proc, self._exchange = _jailed_launch(*launch_args)
                else:
                    self.proc, self._exchange = _jailed_launch(
                        *launch_args, exchange_root=exchange_root)
            else:
                self.proc = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, text=True, bufsize=1, env=child_env,
                    cwd=source_root, **cred)
            self._drain = threading.Thread(
                target=self._drain_stderr, daemon=True)
            self._drain.start()
            caps = self._call("caps", {})
            self.want_schmidt = bool(caps.get("want_schmidt", False))
        except BaseException:
            self._shutdown(graceful=False)
            raise

    def _drain_stderr(self):
        pipe = self.proc.stderr
        try:
            fd = pipe.fileno()
        except (AttributeError, OSError, ValueError):
            # Test doubles and other finite in-memory streams cannot block on a
            # descendant-held pipe, so retain the simple iterator fallback.
            try:
                for line in pipe:
                    if self._drain_stop.is_set():
                        break
                    self._stderr.append(line.rstrip())
            except Exception:  # pragma: no cover - fallback stream closed
                pass
            return

        encoding = getattr(pipe, "encoding", None) or "utf-8"
        errors = getattr(pipe, "errors", None) or "replace"
        pending = b""
        try:
            while not self._drain_stop.is_set():
                ready, _, _ = select.select(
                    [fd], [], [], _STDERR_DRAIN_POLL_SEC)
                if not ready:
                    continue
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                lines = (pending + chunk).split(b"\n")
                pending = lines.pop()
                for line in lines:
                    self._stderr.append(
                        line.decode(encoding, errors).rstrip())
        except (OSError, ValueError):  # pragma: no cover - pipe closed early
            pass
        finally:
            if pending:
                self._stderr.append(
                    pending.decode(encoding, errors).rstrip())

    def stderr_tail(self, n: int = 20) -> str:
        """Return the newest ``n`` retained stderr lines; non-positive means none."""
        if n <= 0:
            return ""
        return "\n".join(list(self._stderr)[-n:])

    def _call(self, op: str, arg):
        with self._call_lock:
            return self._call_serialized(op, arg)

    def _call_serialized(self, op: str, arg):
        if self.proc.poll() is not None:
            raise PolicyError(
                f"policy process exited with code {self.proc.returncode}: "
                f"{self.stderr_tail()}")
        payload = json.dumps({"op": op, "arg": arg}, separators=(",", ":"))
        result = {}

        def _do():
            try:
                self.proc.stdin.write(payload + "\n")
                self.proc.stdin.flush()
                line = self.proc.stdout.readline()
                result["line"] = line
            except Exception as exc:  # pragma: no cover
                result["exc"] = exc
            finally:
                with self._transport_lock:
                    if self._shutdown_requested.is_set():
                        self._close_transport_streams()
                    self._transport_finished = True

        thread = threading.Thread(target=_do, daemon=True)
        self._call_thread = thread
        with self._transport_lock:
            self._transport_finished = False
        try:
            thread.start()
        except BaseException:
            with self._transport_lock:
                self._transport_finished = True
            raise
        thread.join(self.timeout)
        if thread.is_alive():
            self.terminate()
            raise PolicyError(f"policy call {op!r} exceeded {self.timeout:g}s")
        if "exc" in result:
            raise PolicyError(f"policy transport failed on {op!r}: {result['exc']!r}")
        line = result.get("line") or ""
        if not line.strip():
            raise PolicyError(
                f"policy process closed the channel during {op!r}: "
                f"{self.stderr_tail()}")
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PolicyError(f"policy returned malformed JSON on {op!r}: {exc}")
        if not msg.get("ok"):
            raise PolicyError(f"policy raised on {op!r}: {msg.get('error')}")
        self.calls += 1
        return msg.get("value")

    # --- the four scheduling questions -----------------------------------
    def macro_plans(self, contexts):
        return self._call("macro_plans", contexts)

    def updater(self, stats):
        return self._call("updater", stats)

    def unravelling(self, requests):
        return self._call("unravelling", requests)

    def estimator(self, stats):
        return self._call("estimator", stats)

    # --- lifecycle --------------------------------------------------------
    def terminate(self):
        self._shutdown(graceful=False)

    def close(self):
        with self._call_lock:
            self._shutdown(graceful=True)

    @staticmethod
    def _kill_and_reap(proc):
        if proc is None:
            return True
        try:
            running = proc.poll() is None
        except Exception:  # pragma: no cover
            running = True
        if running:
            try:
                proc.kill()
            except Exception:  # pragma: no cover
                pass
        try:
            proc.wait(timeout=_PROCESS_REAP_TIMEOUT_SEC)
        except Exception:  # pragma: no cover
            return False
        return True

    def _shutdown(self, *, graceful):
        if getattr(self, "_closed", False):
            return
        proc = getattr(self, "proc", None)
        force = not graceful
        reaped = proc is None
        try:
            if graceful and proc is not None:
                try:
                    if proc.poll() is None:
                        proc.stdin.close()
                    proc.wait(timeout=_PROCESS_REAP_TIMEOUT_SEC)
                    reaped = True
                except Exception:
                    force = True
            if force:
                reaped = self._kill_and_reap(proc)
        finally:
            try:
                self._cleanup()
            finally:
                self._closed = reaped

    def _cleanup(self):
        proc = getattr(self, "proc", None)
        drain = getattr(self, "_drain", None)
        drain_stop = getattr(self, "_drain_stop", None)
        call_thread = getattr(self, "_call_thread", None)
        shutdown_requested = getattr(self, "_shutdown_requested", None)
        if drain_stop is not None:
            drain_stop.set()
        if shutdown_requested is not None:
            shutdown_requested.set()
        drain_alive = False
        if drain is not None:
            try:
                drain.join(_PROCESS_REAP_TIMEOUT_SEC)
            except Exception:
                pass
            try:
                drain_alive = drain.is_alive()
            except Exception:
                drain_alive = True
        transport_deferred = False
        transport_lock = getattr(self, "_transport_lock", None)
        if transport_lock is not None:
            with transport_lock:
                transport_deferred = not getattr(
                    self, "_transport_finished", True)
        elif call_thread is not None:
            try:
                transport_deferred = call_thread.is_alive()
            except Exception:
                transport_deferred = True
        if proc is not None:
            for name in ("stdin", "stdout", "stderr"):
                # TextIOWrapper.close() waits for a buffered reader's lock. If
                # an unusual non-selectable drain ignored the stop request,
                # leaving its daemon and read fd to finish at writer EOF is the
                # bounded alternative to hanging cleanup indefinitely.
                if name == "stderr" and drain_alive:
                    continue
                # The transport daemon can hold either TextIOWrapper lock while
                # blocked in write/flush or readline. It remains daemon-owned if
                # a descendant keeps the opposite pipe end open after timeout.
                if name in ("stdin", "stdout") and transport_deferred:
                    continue
                self._close_stream(name)
        self._cleanup_exchange()

    def _close_transport_streams(self):
        self._close_stream("stdin")
        self._close_stream("stdout")

    def _close_stream(self, name):
        proc = getattr(self, "proc", None)
        stream = getattr(proc, name, None) if proc is not None else None
        if stream is not None:
            try:
                stream.close()
            except Exception:  # pragma: no cover
                pass

    def _cleanup_exchange(self):
        exchange, self._exchange = getattr(self, "_exchange", None), None
        if exchange:
            shutil.rmtree(exchange, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

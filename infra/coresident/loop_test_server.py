#!/usr/bin/env python3
"""Co-resident loop-test feedback daemon (the OUTER evaluator).

Runs as root in the outer namespace of a single Harbor/Modal sandbox. Holds the
grader + hidden data (TASK_TESTS_DIR, e.g. /opt/task_grader, root:700) and the
max_tests budget. The bwrap-jailed agent talks to it over a unix socket via the
`loop-test` client and gets back a coarse per-domain {scores:{...}} map or a
fixed public failure code — never a per-benchmark score or private diagnostic.
`status` adds wall time only — how long the in-flight call has run — never
which case it is on.

Protocol (newline-delimited JSON, submit/cancel/status/drain) and the TASK_* env knobs
are documented in infra/coresident/README.md. With TASK_SNAPSHOT_PATHS set, each
submit first snapshots those /app paths for the verifier's fallback (boundary
and restore semantics: snapshot_restore.py).

Security rules: budget lives ONLY here, never in /app; agent input is
adversarial (no eval, strict action allowlist, capped request size, never
accept a client PID); one oracle at a time, control outer->inner only.
"""
from __future__ import annotations

import fcntl
import glob
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from evaluation_evidence import SubmissionEvidence

MAX_REQUEST_BYTES = 64 * 1024  # cap one request line; reject anything larger

# Selected by protected task backends, never copied from exception messages.
BACKEND_ERROR_CODES = frozenset({
    "evaluation_failed", "evaluation_timeout", "invalid_submission",
})

# Caps for ONE snapshot archive. The agent controls what sits at the snapshot
# paths and every archive is kept, so an unbounded tar would be a disk-pressure
# amplifier; exceeding a cap skips that snapshot (logged, submit unaffected).
SNAPSHOT_MAX_MEMBERS = 512
SNAPSHOT_MAX_BYTES = 64 * 1024 * 1024


def _env(name: str, default: str) -> str:
    val = os.environ.get(name)
    return val if val not in (None, "") else default


def _parse_snapshot_paths(raw: str) -> list[str]:
    """Split TASK_SNAPSHOT_PATHS into TASK_APP_DIR-relative entries (glob patterns
    allowed). Absolute or ``..``-escaping entries are dropped here; symlink
    escapes are caught per member at archive time (realpath check)."""
    keep = []
    for rel in raw.split():
        parts = PurePosixPath(rel).parts
        if not parts or rel.startswith("/") or ".." in parts:
            continue
        keep.append(rel)
    return keep


def _last_snapshot_seq(snapshot_dir: str) -> int:
    """Highest existing submit-NNNN ordinal, so numbering resumes across
    daemon restarts and never overwrites an earlier snapshot."""
    seqs = [0]
    try:
        for name in os.listdir(snapshot_dir):
            m = re.fullmatch(r"submit-(\d+)\.tar", name)
            if m:
                seqs.append(int(m.group(1)))
    except OSError:
        pass
    return max(seqs)


class LoopTestDaemon:
    def __init__(self) -> None:
        self.sock_path = _env("TASK_SOCK", "/run/task/loop-test.sock")
        self.app_dir = _env("TASK_APP_DIR", "/app")
        self.tests_dir = _env("TASK_TESTS_DIR", "/opt/task_grader")
        default_cmd = f"python3 {os.path.join(self.tests_dir, 'loop_test_cli.py')}"
        self.oracle_cmd = _env("TASK_ORACLE_CMD", default_cmd)
        self.log_path = _env("TASK_LOG", "/var/log/loop-test.log")
        try:
            self.tests_left = max(0, int(_env("TASK_MAX_TESTS", "10")))
        except ValueError:
            self.tests_left = 10
        try:
            self.oracle_timeout = max(0.1, float(_env("TASK_ORACLE_TIMEOUT_SEC", "3600")))
        except ValueError:
            self.oracle_timeout = 3600.0
        try:
            self.drain_timeout = max(0.1, float(_env("TASK_DRAIN_TIMEOUT_SEC", "30")))
        except ValueError:
            self.drain_timeout = 30.0
        try:
            self.pipe_reap_timeout = max(
                0.1, float(_env("TASK_PIPE_REAP_TIMEOUT_SEC", "2")))
        except ValueError:
            self.pipe_reap_timeout = 2.0

        self.pid_path = _env("TASK_PIDFILE", self.sock_path + ".pid")
        self.oracle_pid_path = _env("TASK_ORACLE_PIDFILE", self.pid_path + ".oracle")
        self.snapshot_dir = _env("TASK_SNAPSHOT_DIR", "/var/lib/task/snapshots")

        self.snapshot_paths = _parse_snapshot_paths(_env("TASK_SNAPSHOT_PATHS", ""))
        self._snapshot_seq = _last_snapshot_seq(self.snapshot_dir)

        # Serialize submits and budget mutation. Process identity has a separate
        # lock so cancel/drain can safely inspect it while a submit holds _lock.
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._running_pgid: int | None = None
        self._running_since: float | None = None  # monotonic, set with the pgid
        self._draining = threading.Event()
        self._log_lock = threading.Lock()
        self._evidence = None
        evidence_dir = _env("TASK_EVALUATION_EVIDENCE_DIR", "")
        if evidence_dir:
            try:
                # Images retain the copied runtime here; repository execution
                # also finds the helper beside this script. Load only on opt-in.
                sys.path.insert(0, _env("TASK_INFRA_DIR", "/opt/task_infra"))
                from evaluation_evidence import EvidenceStore

                self._evidence = EvidenceStore(evidence_dir, self.tests_dir, self.app_dir, self.sock_path)
            except Exception as exc:  # observation failure never changes feedback
                self.log(f"evaluation evidence unavailable: {type(exc).__name__}")

    # ---- logging -----------------------------------------------------------
    def log(self, msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} [loop-test] {msg}\n"
        with self._log_lock:
            try:
                with open(self.log_path, "a") as f:
                    f.write(line)
            except OSError:
                sys.stderr.write(line)

    # ---- submission snapshots ----------------------------------------------
    def _snapshot_submission(self) -> str | None:
        """Freeze the agent's self-declared runnable source before this
        submit's oracle run (why and how it is restored: snapshot_restore.py).
        Best-effort: any failure is logged and never affects the submit.
        """
        if not self.snapshot_paths:
            return
        self._snapshot_seq += 1
        name = f"submit-{self._snapshot_seq:04d}.tar"
        tmp = os.path.join(self.snapshot_dir, name + ".tmp")
        app_real = os.path.realpath(self.app_dir)
        stats = {"members": 0, "bytes": 0, "escaped": 0}

        def _admit(member: tarfile.TarInfo) -> tarfile.TarInfo | None:
            # Per-member gate (tar.add recurses through it). realpath closes
            # the symlink hole _parse_snapshot_paths cannot see: a pattern
            # like `sub/*.py` under a symlinked `sub` dereferences to a REG
            # member whose bytes live OUTSIDE /app. The caps bound what an
            # agent-controlled tree can make us keep forever.
            real = os.path.realpath(os.path.join(self.app_dir, member.name))
            if real != app_real and not real.startswith(app_real + os.sep):
                stats["escaped"] += 1
                return None
            stats["members"] += 1
            stats["bytes"] += member.size
            if stats["members"] > SNAPSHOT_MAX_MEMBERS or stats["bytes"] > SNAPSHOT_MAX_BYTES:
                raise RuntimeError(
                    f"cap exceeded ({stats['members']} members, {stats['bytes']} bytes)")
            return member

        try:
            roots = sorted({m for pat in self.snapshot_paths
                            for m in glob.glob(pat, root_dir=self.app_dir)})
            os.makedirs(self.snapshot_dir, exist_ok=True)
            with tarfile.open(tmp, "w") as tar:
                for rel in roots:
                    tar.add(os.path.join(self.app_dir, rel), arcname=rel, filter=_admit)
            if stats["members"] == 0:
                # An empty archive could never restore a runnable tree; keep
                # `latest` pointing at the last snapshot that held something.
                os.unlink(tmp)
                self.log(f"snapshot {name} skipped: no archivable path "
                         f"({stats['escaped']} escaped symlink target(s))")
                return
            final = os.path.join(self.snapshot_dir, name)
            os.replace(tmp, final)
            # Swap the `latest.tar` symlink atomically so a concurrent reader
            # never sees a missing or half-written pointer.
            link_tmp = os.path.join(self.snapshot_dir, ".latest.tar.tmp")
            if os.path.lexists(link_tmp):
                os.unlink(link_tmp)
            os.symlink(name, link_tmp)
            os.replace(link_tmp, os.path.join(self.snapshot_dir, "latest.tar"))
            self.log(f"snapshot {final}: {stats['members']} member(s), "
                     f"{stats['bytes']} bytes, {stats['escaped']} escaped skipped")
            return final
        except Exception as exc:  # noqa: BLE001 — never let a snapshot break the submit
            try:
                os.unlink(tmp)
            except OSError:
                pass
            self.log(f"snapshot {name} failed (submit unaffected): {exc!r}")

    # ---- oracle execution --------------------------------------------------
    def _run_oracle(self, snapshot: str | None = None) -> dict:
        observation = None
        if self._evidence is not None:
            try:
                observation = self._evidence.begin(snapshot, self.oracle_timeout, self.tests_left)
            except Exception as exc:
                self.log(f"evaluation start observation unavailable: {type(exc).__name__}")
        feedback = None
        try:
            feedback = self._execute_oracle(observation)
            return feedback
        finally:
            if observation is not None:
                try:
                    observation.finish(feedback)
                except Exception as exc:
                    self.log(f"evaluation result observation unavailable: {type(exc).__name__}")

    def _execute_oracle(self, observation: SubmissionEvidence | None) -> dict:
        """Run the per-task oracle as root in a fresh process group.

        Parses the last recognized stdout record into coarse scores or a fixed
        error code; stderr is diagnostics only, never surfaced to the agent.
        Records the pgid so cancel() can kill exactly this request's tree.
        """
        argv = shlex.split(self.oracle_cmd)
        env = dict(os.environ)
        env["APP_DIR"] = self.app_dir
        env["TASK_APP_DIR"] = self.app_dir
        env["TESTS_DIR"] = self.tests_dir
        env["TASK_TESTS_DIR"] = self.tests_dir

        try:
            proc = subprocess.Popen(
                argv,
                cwd=self.tests_dir if os.path.isdir(self.tests_dir) else None,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,  # fresh process group == fresh session pgid
                close_fds=True,
            )
        except OSError as exc:
            self.log(f"oracle failed to start: {type(exc).__name__}")
            return {"ok": False, "error": "oracle_failed"}
        if observation is not None:
            observation.process = proc
        with self._state_lock:
            self._running_pgid = proc.pid  # session leader pid == pgid
            self._running_since = time.monotonic()
            with open(self.oracle_pid_path, "w") as oracle_pid_file:
                oracle_pid_file.write(f"{proc.pid}\n")
            draining = self._draining.is_set()
        self.log(f"oracle started pgid={proc.pid} cmd={argv!r}")
        timed_out = False
        try:
            if draining:
                self._kill_group(proc.pid)
            try:
                out, err = proc.communicate(timeout=self.oracle_timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                if observation is not None:
                    observation.timed_out = True
                self._kill_group(proc.pid)
                try:
                    out, err = proc.communicate(timeout=self.pipe_reap_timeout)
                except subprocess.TimeoutExpired:
                    # A descendant may have called setsid() and retained our pipe
                    # fds. The direct child is already reaped; close our read ends
                    # rather than letting an escaped process wedge this request.
                    out = b""
                    err = b""
                    for pipe in (proc.stdout, proc.stderr):
                        if pipe is not None:
                            pipe.close()
                    proc.wait(timeout=self.pipe_reap_timeout)
                    self.log(f"oracle pipes still open after {self.pipe_reap_timeout}s")
        finally:
            self._kill_group(proc.pid)
            try:
                proc.wait(timeout=self.pipe_reap_timeout)
            except subprocess.TimeoutExpired:
                self.log(f"oracle child reap timed out after {self.pipe_reap_timeout}s")
            with self._state_lock:
                if self._running_pgid == proc.pid:
                    self._running_pgid = None
                    self._running_since = None
                    try:
                        os.unlink(self.oracle_pid_path)
                    except OSError:
                        pass

        rc = proc.returncode
        if err:
            self.log("oracle stderr: " + err.decode("utf-8", "replace").strip()[:2000])
        if timed_out:
            self.log(f"oracle timed out after {self.oracle_timeout}s pgid={proc.pid}")
            return {"ok": False, "error": "oracle_timeout"}
        if rc and rc < 0:
            # negative rc => killed by signal (e.g. cancel/drain). Caller decides.
            self.log(f"oracle exited via signal {-rc} pgid={proc.pid}")
            return {"ok": False, "error": "cancelled"}

        coarse = self._parse_coarse(out)
        if coarse is not None and "error" in coarse:
            return {"ok": False, "error": coarse["error"]}
        if rc:
            self.log(f"oracle failed (rc={rc})")
            return {"ok": False, "error": "oracle_failed"}
        if coarse is None:
            self.log(f"oracle produced no valid coarse JSON (rc={rc})")
            return {"ok": False, "error": "oracle_no_output"}
        return {"ok": True, "scores": coarse["scores"]}

    @staticmethod
    def _parse_coarse(out: bytes) -> dict | None:
        """Extract the last coarse-score or explicit failure JSON record.

        Only sanitized per-domain scores or fixed error codes escape. A map
        that sanitizes to empty is invalid, so the scan continues. Explicit
        failures also participate in ordering and cannot expose an earlier score.
        """
        text = out.decode("utf-8", "replace")
        result = None
        for line in text.splitlines():
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except (ValueError, json.JSONDecodeError):
                continue
            record = LoopTestDaemon._feedback_record(obj)
            if record is not None:
                result = record
        return result

    @staticmethod
    def _feedback_record(obj: object) -> dict | None:
        """Project one parsed backend object onto the bounded public contract."""
        if not isinstance(obj, dict):
            return None
        if obj.get("ok") is False:
            error = obj.get("error")
            # A declared failure never becomes score success, even if the code
            # is malformed or unknown. Never echo an arbitrary backend value.
            return {"error": error if isinstance(error, str) and error in BACKEND_ERROR_CODES
                    else "oracle_failed"}
        if isinstance(obj.get("scores"), dict):
            scores = LoopTestDaemon._sanitize_scores(obj["scores"])
            if scores:
                return {"scores": scores}
        return None

    @staticmethod
    def _sanitize_scores(raw: dict) -> dict:
        """Cap a raw {domain: value} map into the escapeable form.

        Drops non-finite / non-float-convertible values; coerces keys to str
        capped at 64 chars; keeps at most 16 entries (the first 16 by sorted
        key). Values pass through UNCLAMPED as long as they are finite floats:
        task backends return metric-level feedback (an error/distance-style
        metric legitimately reads far above 1, often with a large fail
        sentinel; a correlation-style metric can be negative), so the shape
        guard here is finiteness + entry/key caps, not a [0,1] range. What may
        appear in the map at all is the TASK backend's contract
        (loop_test_cli.py), reviewed per task.
        """
        clean: dict = {}
        for k, v in raw.items():
            try:
                value = float(v)
            except (TypeError, ValueError, OverflowError):
                continue
            if value != value or value in (float("inf"), float("-inf")):
                continue
            clean[str(k)[:64]] = value
        if len(clean) > 16:
            clean = {k: clean[k] for k in sorted(clean)[:16]}
        return clean

    def _kill_group(self, pgid: int) -> None:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    # ---- request handlers --------------------------------------------------
    def handle_submit(self) -> dict:
        if self._draining.is_set():
            return {"ok": False, "error": "draining", "tests_left": self.tests_left}
        with self._lock:
            if self._draining.is_set():
                return {"ok": False, "error": "draining", "tests_left": self.tests_left}
            if self.tests_left <= 0:
                self.log("submit refused: budget_exhausted")
                return {"ok": False, "error": "budget_exhausted", "tests_left": 0}
            # Spend the budget for THIS attempt up front so a crash/cancel still
            # counts against the agent (no free retries via failure).
            self.tests_left -= 1
            remaining = self.tests_left
            snapshot = self._snapshot_submission()
            result = self._run_oracle(snapshot)
            result["tests_left"] = remaining
            self.log(f"submit -> {json.dumps(result)}")
            return result

    def handle_cancel(self) -> dict:
        # Kill ONLY the process group we spawned for the in-flight request.
        # Never accept a client PID; serialize identity reads with publication.
        with self._state_lock:
            pgid = self._running_pgid
            if pgid is not None:
                self._kill_group(pgid)
        if pgid is None:
            return {"ok": True, "cancelled": False}
        self.log(f"cancel -> killed pgid={pgid}")
        return {"ok": True, "cancelled": True}

    def handle_drain(self) -> dict:
        self._draining.set()
        with self._state_lock:
            pgid = self._running_pgid
            if pgid is not None:
                self._kill_group(pgid)
        if not self._lock.acquire(timeout=self.drain_timeout):
            self.log(f"drain timed out after {self.drain_timeout}s")
            return {"ok": False, "error": "drain_timeout", "draining": True}
        self._lock.release()
        self.log("drain complete")
        return {"ok": True, "draining": True}

    def handle_status(self) -> dict:
        with self._state_lock:
            since = self._running_since
        resp = {"ok": True, "tests_left": self.tests_left,
                "draining": self._draining.is_set(), "running": since is not None}
        # Wall time only. Which workload the oracle is on would be per-case
        # feedback, which is exactly what the coarse return exists to withhold.
        if since is not None:
            resp["elapsed_sec"] = int(time.monotonic() - since)
        return resp

    def dispatch(self, req: dict) -> dict:
        action = req.get("action") if isinstance(req, dict) else None
        if action == "submit":
            return self.handle_submit()
        if action == "cancel":
            return self.handle_cancel()
        if action == "drain":
            return self.handle_drain()
        if action == "status":
            return self.handle_status()
        # Unknown / malformed: ignore defensively, never eval, never error-leak.
        return {"ok": False, "error": "bad_request"}

    # ---- socket serving ----------------------------------------------------
    def _serve_conn(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(120)
            buf = bytearray()
            while b"\n" not in buf:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > MAX_REQUEST_BYTES:
                    self._send(conn, {"ok": False, "error": "request_too_large"})
                    return
            line = bytes(buf).split(b"\n", 1)[0]
            try:
                req = json.loads(line.decode("utf-8", "replace") or "{}")
            except (ValueError, json.JSONDecodeError):
                self._send(conn, {"ok": False, "error": "bad_request"})
                return
            self._send(conn, self.dispatch(req))
        except (socket.timeout, OSError):
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    @staticmethod
    def _send(conn: socket.socket, obj: dict) -> None:
        try:
            conn.sendall((json.dumps(obj) + "\n").encode("utf-8"))
        except OSError:
            pass

    def serve(self) -> None:
        sock_dir = os.path.dirname(self.sock_path) or "."
        os.makedirs(sock_dir, exist_ok=True)
        pid_file = open(self.pid_path, "a+")
        try:
            fcntl.flock(pid_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.log(f"daemon already owns pidfile {self.pid_path}")
            pid_file.close()
            return
        pid_file.seek(0)
        pid_file.truncate()
        pid_file.write(f"{os.getpid()}\n")
        pid_file.flush()

        if os.path.lexists(self.sock_path):
            os.unlink(self.sock_path)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(self.sock_path)
        bound_identity = os.stat(self.sock_path).st_dev, os.stat(self.sock_path).st_ino
        # World-rw so the jailed agent (any uid mapping) can connect; the socket
        # exposes ONLY submit/cancel/status, never the grader.
        os.chmod(self.sock_path, 0o666)
        srv.listen(16)
        self.log(
            f"listening sock={self.sock_path} app={self.app_dir} "
            f"tests_dir={self.tests_dir} max_tests={self.tests_left} "
            f"oracle_cmd={self.oracle_cmd!r}"
        )
        try:
            while True:
                conn, _ = srv.accept()
                threading.Thread(target=self._serve_conn, args=(conn,), daemon=True).start()
        finally:
            self._draining.set()
            with self._state_lock:
                pgid = self._running_pgid
            if pgid is not None:
                self._kill_group(pgid)
            self._lock.acquire(timeout=self.drain_timeout)
            srv.close()
            try:
                current = os.stat(self.sock_path)
                if (current.st_dev, current.st_ino) == bound_identity:
                    os.unlink(self.sock_path)
            except OSError:
                pass
            try:
                os.unlink(self.pid_path)
            except OSError:
                pass
            pid_file.close()


def main() -> int:
    daemon = LoopTestDaemon()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    daemon.serve()
    return 0


if __name__ == "__main__":
    sys.exit(main())

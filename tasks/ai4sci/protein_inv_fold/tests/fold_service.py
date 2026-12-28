"""Private ESMFold service: validated sequences in, predicted PDB text out.

The public Unix socket has no model/path/config/import/control operations.
Workers use the same fixed folding implementation as the final scorer. Each
request gets a separate process so GPU memory is released before grading; peer
disconnect, timeout, shutdown, and daemon death all terminate its worker.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import select
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time

PROTOCOL = 1
MAX_REQUEST_BYTES = 65536
MAX_REPLY_BYTES = 16 * 1024 * 1024
MAX_SEQUENCES = 64
MAX_RESIDUES = 8192
MAX_LENGTH = 500
REQUEST_WALL_SEC = 600.0
STANDARD_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
ROOT = Path(__file__).resolve().parent


def validate_request(message: object) -> dict:
    if not isinstance(message, dict) or type(message.get("protocol")) is not int:
        raise ValueError("invalid request")
    if message["protocol"] != PROTOCOL:
        raise ValueError("unsupported protocol")
    action = message.get("action")
    if action == "status" and set(message) == {"action", "protocol"}:
        return message
    if action != "fold" or set(message) != {
            "action", "protocol", "sequences", "device_index"}:
        raise ValueError("unsupported operation or field")
    device = message["device_index"]
    if type(device) is not int or device not in (0, 1):
        raise ValueError("invalid allocated GPU")
    sequences = message["sequences"]
    if not isinstance(sequences, list) or not 1 <= len(sequences) <= MAX_SEQUENCES:
        raise ValueError("invalid sequence count")
    if any(not isinstance(s, str) or not 1 <= len(s) <= MAX_LENGTH
           or set(s) - STANDARD_AA for s in sequences):
        raise ValueError("invalid amino-acid sequence")
    if sum(map(len, sequences)) > MAX_RESIDUES:
        raise ValueError("request residue limit exceeded")
    return message


def _reply(conn: socket.socket, *, error: str | None = None, **payload) -> None:
    result = {"ok": error is None, "protocol": PROTOCOL}
    result.update({"error": error} if error else payload)
    raw = json.dumps(result, separators=(",", ":")).encode() + b"\n"
    if len(raw) > MAX_REPLY_BYTES:
        raw = b'{"ok":false,"protocol":1,"error":"fold_failed"}\n'
    try:
        conn.sendall(raw)
    except OSError:
        pass


def _process_identity(pid: int) -> str | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rpartition(") ")[2].split()
        return None if fields[0] == "Z" else fields[19]
    except (OSError, IndexError):
        return None


class FoldService:
    def __init__(self, socket_path: str, state_dir: str, model_dir: str):
        self.socket_path = Path(socket_path)
        self.state_dir = Path(state_dir)
        self.model_dir = Path(model_dir)
        self.stopping = threading.Event()
        self.lock = threading.Lock()
        self.processes: set[subprocess.Popen] = set()
        self.connections: set[socket.socket] = set()
        self.gpus = [threading.Lock(), threading.Lock()]
        self.slots = threading.BoundedSemaphore(16)
        self.request_wall_sec = REQUEST_WALL_SEC

    def _start_worker(self, request: Path, output: Path, stderr) -> subprocess.Popen:
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("PYTHON") and k not in {"LD_PRELOAD"}}
        env.update({"TASK_ESMFOLD_DIR": str(self.model_dir),
                    "HF_HOME": str(self.state_dir / "hf-cache"),
                    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                    "HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
        return subprocess.Popen(
            [sys.executable, "-I", str(ROOT / "fold_worker.py"), str(os.getpid()),
             str(request), str(output)], cwd=self.state_dir, env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=stderr,
            start_new_session=True)

    @staticmethod
    def _terminate(proc: subprocess.Popen) -> None:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass

    def _fold(self, conn: socket.socket, message: dict) -> None:
        gate = self.gpus[message["device_index"]]
        if not gate.acquire(blocking=False):
            _reply(conn, error="busy")
            return
        try:
            with tempfile.TemporaryDirectory(prefix="request_", dir=self.state_dir) as work:
                request, output = Path(work) / "request.json", Path(work) / "result.json"
                request.write_text(json.dumps(message))
                started = time.monotonic()
                proc = None
                try:
                    with (Path(work) / "worker.log").open("wb") as log:
                        proc = self._start_worker(request, output, log)
                        with self.lock:
                            self.processes.add(proc)
                        while proc.poll() is None:
                            if self.stopping.is_set():
                                _reply(conn, error="cancelled")
                                return
                            if time.monotonic() - started > self.request_wall_sec:
                                _reply(conn, error="fold_timeout")
                                return
                            readable, _, _ = select.select([conn], [], [], 0.1)
                            if readable:
                                # EOF cancels the request. Additional bytes are not
                                # an allowed second command on this connection.
                                return
                    if proc.returncode != 0 or not output.is_file():
                        _reply(conn, error="fold_failed")
                        return
                    if output.stat().st_size > MAX_REPLY_BYTES - 1024:
                        _reply(conn, error="fold_failed")
                        return
                    pdbs = json.loads(output.read_text()).get("pdbs")
                    if (not isinstance(pdbs, list) or len(pdbs) != len(message["sequences"])
                            or any(not isinstance(p, str) or not p for p in pdbs)):
                        _reply(conn, error="fold_failed")
                        return
                    _reply(conn, pdbs=pdbs)
                finally:
                    # Reap the worker BEFORE removing files it may still be using.
                    if proc is not None:
                        self._terminate(proc)
                        with self.lock:
                            self.processes.discard(proc)
        except Exception:
            # Worker diagnostics and paths remain private; never return a
            # traceback or accept a caller-selected file to troubleshoot.
            _reply(conn, error="fold_failed")
        finally:
            gate.release()

    def _handle(self, conn: socket.socket) -> None:
        with self.lock:
            self.connections.add(conn)
        try:
            conn.settimeout(5)
            raw = bytearray()
            while not raw.endswith(b"\n") and len(raw) <= MAX_REQUEST_BYTES:
                chunk = conn.recv(min(4096, MAX_REQUEST_BYTES + 1 - len(raw)))
                if not chunk:
                    return
                raw.extend(chunk)
            if len(raw) > MAX_REQUEST_BYTES or raw.count(b"\n") != 1:
                raise ValueError("invalid framing")
            message = validate_request(json.loads(raw))
            if message["action"] == "status":
                _reply(conn, limits={"max_sequences": MAX_SEQUENCES,
                                     "max_residues": MAX_RESIDUES,
                                     "max_length": MAX_LENGTH})
            else:
                self._fold(conn, message)
        except (OSError, ValueError, RecursionError):
            _reply(conn, error="invalid_request")
        finally:
            with self.lock:
                self.connections.discard(conn)
            conn.close()
            self.slots.release()

    def serve(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.state_dir.chmod(0o700)
        self.socket_path.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
        # Only the root lifecycle manager removes a stale socket, before the
        # daemon starts. A second instance must never steal a live endpoint.
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(self.socket_path))
        self.socket_path.chmod(0o666)
        socket_inode = self.socket_path.stat().st_ino
        listener.listen(16)
        listener.settimeout(0.2)
        record = {"pid": os.getpid(), "identity": _process_identity(os.getpid()),
                  "script": str(Path(__file__).resolve()), "socket": str(self.socket_path)}
        pidfile = self.state_dir / "daemon.json"
        pidfile.write_text(json.dumps(record))
        pidfile.chmod(0o600)
        threads = []
        try:
            while not self.stopping.is_set():
                try:
                    conn, _ = listener.accept()
                except socket.timeout:
                    continue
                if not self.slots.acquire(blocking=False):
                    conn.settimeout(1)
                    _reply(conn, error="busy")
                    conn.close()
                    continue
                thread = threading.Thread(target=self._handle, args=(conn,), daemon=True)
                thread.start()
                threads = [t for t in threads if t.is_alive()] + [thread]
        finally:
            self.stopping.set()
            listener.close()
            with self.lock:
                processes, connections = list(self.processes), list(self.connections)
            for proc in processes:
                self._terminate(proc)
            for conn in connections:
                try:
                    conn.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            for thread in threads:
                thread.join(timeout=6)
            try:
                if self.socket_path.stat().st_ino == socket_inode:
                    self.socket_path.unlink()
            except FileNotFoundError:
                pass
            if pidfile.exists() and json.loads(pidfile.read_text()).get("pid") == os.getpid():
                pidfile.unlink()


def _settings() -> tuple[Path, Path, Path]:
    return (Path(os.environ.get("TASK_FOLD_SOCK", "/run/pif-fold/fold.sock")),
            Path(os.environ.get("TASK_FOLD_STATE_DIR", str(ROOT / "fold_runtime"))),
            Path(os.environ.get("TASK_ESMFOLD_DIR", str(ROOT / "models/esmfold_v1"))))


def _owned_pid(state: Path, sock: Path) -> int | None:
    try:
        record = json.loads((state / "daemon.json").read_text())
        pid = record["pid"]
        if (type(pid) is int and pid > 1 and record["socket"] == str(sock)
                and record["script"] == str(Path(__file__).resolve())
                and record["identity"] == _process_identity(pid)
                and record["identity"] is not None):
            return pid
    except (OSError, ValueError, KeyError):
        pass
    return None


def _probe(sock: Path) -> bool:
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(1)
            conn.connect(str(sock))
            conn.sendall(b'{"action":"status","protocol":1}\n')
            with conn.makefile("rb") as stream:
                result = json.loads(stream.readline(4096))
        return (isinstance(result, dict) and result.get("ok") is True
                and result.get("protocol") == PROTOCOL)
    except (OSError, ValueError):
        return False


def _check_private_model(model: Path) -> None:
    resolved = model.resolve()
    if not (resolved / "config.json").is_file():
        raise RuntimeError("private ESMFold configuration is missing")
    if not any(p.is_file() for pattern in ("*.bin", "*.safetensors")
               for p in resolved.glob(pattern)):
        raise RuntimeError("private ESMFold weights are missing")
    protected = any(p.stat().st_uid == 0 and stat.S_IMODE(p.stat().st_mode) & 0o077 == 0
                    for p in (resolved, *resolved.parents))
    if (not protected or model.is_symlink()
            or any(p.is_symlink() for p in model.rglob("*"))):
        raise RuntimeError("ESMFold must be stored in a root-only tree without symlinks")


@contextmanager
def lifecycle_lock(state: Path):
    """Serialize healthchecks and verifier resets; never replace a live socket."""
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    state.chmod(0o700)
    fd = os.open(state / "lifecycle.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def stop(sock: Path, state: Path) -> None:
    pid = _owned_pid(state, sock)
    if pid is not None:
        identity = _process_identity(pid)
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 10
        while _process_identity(pid) == identity and time.monotonic() < deadline:
            time.sleep(0.05)
        if _process_identity(pid) == identity:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        # Workers independently receive SIGKILL through PR_SET_PDEATHSIG.
    if _probe(sock):
        raise RuntimeError("refusing to replace an unowned live folding service")
    if sock.exists():
        if not stat.S_ISSOCK(sock.lstat().st_mode):
            raise RuntimeError("fold endpoint is not a Unix socket")
        sock.unlink()


def ensure(sock: Path, state: Path, model: Path) -> None:
    _check_private_model(model)
    if _owned_pid(state, sock) is not None and _probe(sock):
        return
    stop(sock, state)
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    state.chmod(0o700)
    env = dict(os.environ, TASK_FOLD_SOCK=str(sock), TASK_FOLD_STATE_DIR=str(state),
               TASK_ESMFOLD_DIR=str(model))
    with (state / "service.log").open("ab") as log:
        proc = subprocess.Popen([sys.executable, "-I", str(Path(__file__).resolve()), "serve"],
                                cwd=state, env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=log, start_new_session=True)
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("folding service exited during startup")
        if _owned_pid(state, sock) == proc.pid and _probe(sock):
            return
        time.sleep(0.1)
    FoldService._terminate(proc)
    raise RuntimeError("folding service startup timed out")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("serve", "ensure", "reset", "stop"))
    args = parser.parse_args()
    if os.geteuid() != 0:
        raise PermissionError("folding lifecycle belongs to the grader")
    sock, state, model = _settings()
    if args.action == "serve":
        _check_private_model(model)
        server = FoldService(str(sock), str(state), str(model))
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: server.stopping.set())
        server.serve()
    else:
        with lifecycle_lock(state):
            if args.action in ("reset", "stop"):
                stop(sock, state)
            if args.action in ("reset", "ensure"):
                ensure(sock, state, model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

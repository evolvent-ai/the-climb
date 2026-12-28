#!/usr/bin/env python3
"""Trusted panel entrypoint: propagate every case and emit predictions.

The worker imports ``oqmd`` only from its grader-owned directory and reaches the
editable policy through the restored config-driven top-level interface.

    run_panel.py --cases panel.json --out predictions.json
                 --source-root /app --interface /app/interface.py
                 --config /app/config.yaml
                 --policy-python /app/.venv/bin/python
                 [--label PF] [--workers N] [--wall-sec S]

One process per case; each owns its 128 identities so the 128-path estimator
statistics, the fixed pairing ``(0,1),(2,3),...`` and the canonical-slot
reduction are all exact.
"""
from __future__ import annotations

import os

# Determinism and reproducible timing: one BLAS thread per worker process. These
# must be set before numpy is imported, and the panel already runs one process
# per case, so threading would only oversubscribe the fixed core budget.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import ctypes
import json
import multiprocessing as mp
from multiprocessing.connection import wait as wait_connections
import shutil
import signal
import sys
import tempfile
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from oqmd.broker import PolicyBroker, PolicyError  # noqa: E402
from oqmd.plans import PlanError  # noqa: E402
from oqmd.worker import CaseRunner, WorkViolation, new_meter  # noqa: E402


_SESSION_SETUP_TIMEOUT_SEC = 5.0
_WORKER_REAP_TIMEOUT_SEC = 5.0
_WORKER_POLL_SEC = 0.1


def _run_one(args):
    (case, chi_max, label, policy_python, source_root, interface_path,
     config_path, call_timeout, policy_uid, exchange_root) = args
    meter = new_meter()
    started = time.time()
    broker = None
    try:
        broker = PolicyBroker(policy_python, interface_path, config_path,
                              source_root, timeout=call_timeout,
                              policy_uid=policy_uid,
                              exchange_root=exchange_root)
        runner = CaseRunner(case, broker, chi_max, label, meter)
        out = runner.run()
        out["meter"] = {k: v for k, v in meter.items()
                        if isinstance(v, (int, float))}
        out["meter"]["policy_calls"] = broker.calls
        out["wall_sec"] = time.time() - started
        out["status"] = "ok"
        return out
    except (PlanError, WorkViolation) as exc:
        return {"id": case["id"], "status": "method_budget", "error": str(exc)}
    except PolicyError as exc:
        return {"id": case["id"], "status": "runtime", "error": str(exc)}
    except MemoryError:
        return {"id": case["id"], "status": "oom", "error": "MemoryError"}
    except Exception as exc:  # noqa: BLE001
        return {"id": case["id"], "status": "runtime",
                "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if broker is not None:
            broker.close()


class _PanelTimeout(RuntimeError):
    pass


class _WorkerSetupError(RuntimeError):
    def __init__(self, case_id, message):
        super().__init__(message)
        self.case_id = case_id


def _exception_text(exc):
    return f"{type(exc).__name__}: {exc}"


def _worker_entry(connection, index, payload, parent_pid):
    """Bind to the panel and establish a session before policy authorization."""
    try:
        # Outer cancellation kills the panel without running its finally block.
        # Check the expected parent after arming to close the pre-prctl race.
        if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "cannot bind worker to panel lifetime")
        if os.getppid() != parent_pid:
            raise OSError("panel exited before worker lifetime binding")
        os.setsid()
        pid = os.getpid()
        sid = os.getsid(0)
        pgid = os.getpgrp()
        if sid != pid or pgid != pid:
            raise OSError(
                f"worker session mismatch: pid={pid}, sid={sid}, pgid={pgid}")
        connection.send(("ready", pid, sid, pgid))
        if connection.recv() != ("run",):
            raise OSError("worker session was not authorized by parent")
    except BaseException as exc:  # fail closed before candidate launch
        try:
            connection.send(("setup_error", _exception_text(exc)))
        except Exception:
            pass
        connection.close()
        return

    try:
        result = _run_one(payload)
    except BaseException as exc:  # protect the parent protocol itself
        result = {
            "id": payload[0]["id"], "status": "runtime",
            "error": f"worker failed: {_exception_text(exc)}",
        }
    try:
        connection.send(("result", index, result))
    except Exception:
        pass
    finally:
        connection.close()


def _remaining(deadline, maximum=None):
    if deadline is None:
        return maximum
    value = max(0.0, deadline - time.monotonic())
    return value if maximum is None else min(value, maximum)


def _kill_owned_group(worker):
    """Kill only a session whose identity this parent verified at startup."""
    if not worker.get("verified"):
        return
    process = worker["process"]
    pid = worker["pid"]
    if process.pid != pid or worker["sid"] != pid or worker["pgid"] != pid:
        return
    try:
        current_sid = os.getsid(pid)
        current_pgid = os.getpgid(pid)
    except ProcessLookupError:
        # A dead, not-yet-reaped leader cannot have its pid reused. Its process
        # group can still contain the policy/netns shim, so the startup proof is
        # sufficient for this best-effort second group kill.
        pass
    except OSError:
        return
    else:
        if current_sid != worker["sid"] or current_pgid != worker["pgid"]:
            return
    try:
        os.killpg(worker["pgid"], signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError:
        pass


def _kill_unverified_worker(worker):
    """Before the ready handshake, the trusted child cannot launch descendants."""
    process = worker["process"]
    if _process_is_alive(process):
        try:
            process.kill()
        except Exception:
            pass


def _process_is_alive(process):
    """Treat a Process that never successfully started as already stopped."""
    try:
        return process.is_alive()
    except (AssertionError, ValueError):
        return False


def _cleanup_workers(workers):
    """Terminate exact owned trees, then reap all direct worker processes."""
    workers = list(workers)
    # A join/is_alive call can reap the leader and release its numeric pid for
    # reuse.  Exhaust every stored-pgid operation while the Process leader still
    # pins that identity; after this point cleanup uses only the Process handle.
    for worker in workers:
        if worker.get("verified"):
            _kill_owned_group(worker)
    for worker in workers:
        if worker.get("verified"):
            _kill_owned_group(worker)
    for worker in workers:
        if not worker.get("verified"):
            _kill_unverified_worker(worker)

    deadline = time.monotonic() + _WORKER_REAP_TIMEOUT_SEC
    for worker in workers:
        try:
            worker["process"].join(_remaining(deadline))
        except Exception:
            pass

    # Reap failures use only the parent-owned Process handle.  Never consult or
    # signal the stored pgid after a join/is_alive may have released the pid.
    for worker in workers:
        process = worker["process"]
        if _process_is_alive(process):
            try:
                process.kill()
            except Exception:
                pass

    deadline = time.monotonic() + _WORKER_REAP_TIMEOUT_SEC
    for worker in workers:
        process = worker["process"]
        try:
            process.join(_remaining(deadline))
        except Exception:
            pass
        try:
            worker["connection"].close()
        except Exception:
            pass


def _start_worker(ctx, index, payload, deadline):
    parent_connection, child_connection = ctx.Pipe(duplex=True)
    process = ctx.Process(
        target=_worker_entry, args=(child_connection, index, payload, os.getpid()))
    worker = {
        "index": index,
        "case_id": payload[0]["id"],
        "process": process,
        "connection": parent_connection,
        "verified": False,
    }
    try:
        try:
            process.start()
        except BaseException as exc:
            raise _WorkerSetupError(
                worker["case_id"],
                f"worker process start failed: {_exception_text(exc)}") from exc
        child_connection.close()
        timeout = _remaining(deadline, _SESSION_SETUP_TIMEOUT_SEC)
        if timeout is not None and timeout <= 0:
            raise _PanelTimeout()
        if not parent_connection.poll(timeout):
            if deadline is not None and time.monotonic() >= deadline:
                raise _PanelTimeout()
            raise _WorkerSetupError(
                worker["case_id"], "worker session setup timed out")
        try:
            message = parent_connection.recv()
        except EOFError as exc:
            raise _WorkerSetupError(
                worker["case_id"], "worker session setup closed unexpectedly") from exc
        if message and message[0] == "setup_error":
            raise _WorkerSetupError(
                worker["case_id"], f"worker session setup failed: {message[1]}")
        if len(message) != 4 or message[0] != "ready":
            raise _WorkerSetupError(
                worker["case_id"], "worker session setup returned invalid identity")
        _tag, pid, sid, pgid = message
        if pid != process.pid or sid != pid or pgid != pid:
            raise _WorkerSetupError(
                worker["case_id"],
                f"worker session identity mismatch: pid={pid}, sid={sid}, pgid={pgid}")
        try:
            current_sid = os.getsid(pid)
            current_pgid = os.getpgid(pid)
        except OSError as exc:
            raise _WorkerSetupError(
                worker["case_id"],
                f"worker session identity unavailable: {_exception_text(exc)}") from exc
        if current_sid != sid or current_pgid != pgid:
            raise _WorkerSetupError(
                worker["case_id"],
                "worker session identity changed before authorization")
        worker.update(pid=pid, sid=sid, pgid=pgid, verified=True)
        try:
            parent_connection.send(("run",))
        except Exception as exc:
            raise _WorkerSetupError(
                worker["case_id"],
                f"worker session authorization failed: {_exception_text(exc)}") from exc
        return worker
    except BaseException:
        _cleanup_workers([worker])
        raise
    finally:
        try:
            child_connection.close()
        except Exception:
            pass


def _run_workers(payload, worker_count, deadline):
    ctx = mp.get_context("fork")
    results = [None] * len(payload)
    active = []
    next_index = 0
    try:
        while next_index < len(payload) or active:
            while next_index < len(payload) and len(active) < worker_count:
                if deadline is not None and time.monotonic() >= deadline:
                    raise _PanelTimeout()
                active.append(
                    _start_worker(ctx, next_index, payload[next_index], deadline))
                next_index += 1

            wait_for = _remaining(deadline, _WORKER_POLL_SEC)
            if wait_for is not None and wait_for <= 0:
                raise _PanelTimeout()
            ready = set(wait_connections(
                [worker["connection"] for worker in active],
                timeout=wait_for))
            if not ready and deadline is not None and time.monotonic() >= deadline:
                raise _PanelTimeout()

            finished = []
            for worker in active:
                connection = worker["connection"]
                if connection in ready:
                    try:
                        message = connection.recv()
                    except EOFError:
                        message = None
                    if (message is not None and len(message) == 3
                            and message[0] == "result"
                            and message[1] == worker["index"]):
                        result = message[2]
                    else:
                        result = {
                            "id": worker["case_id"], "status": "runtime",
                            "error": "worker exited without a valid result",
                        }
                    results[worker["index"]] = result
                    finished.append(worker)
            if finished:
                _cleanup_workers(finished)
                active = [worker for worker in active if worker not in finished]
        return results
    finally:
        _cleanup_workers(active)


def run_panel(cases, *, label: str, policy_python: str, source_root: str,
              interface_path: str | None = None,
              config_path: str | None = None,
              workers: int = 0, wall_sec: float = 0.0,
              call_timeout: float = 300.0, policy_uid=None):
    """Run every case; returns the predictions document."""
    source_root = os.path.abspath(source_root)
    if interface_path is None:
        interface_path = os.path.join(source_root, "interface.py")
    if config_path is None:
        config_path = os.path.join(source_root, "config.yaml")
    started = time.monotonic()
    if not cases:
        return {"label": label, "status": "ok", "cases": [],
                "wall_sec": time.monotonic() - started}
    chi_max = int(cases[0].get("chi_max", 8))
    n = workers if workers > 0 else min(len(cases), os.cpu_count() or 1)
    n = max(1, min(n, len(cases)))
    exchange_root = tempfile.mkdtemp(prefix="task_panel_xchg_", dir="/tmp")
    results = []
    setup_error = None
    timed_out = False
    try:
        # The confined launcher resolves the leaf host path as the policy uid.
        # Other users therefore need traversal on this root, but no read/write
        # bits: they cannot enumerate siblings or create entries.
        os.chmod(exchange_root, 0o711)
        payload = [(c, int(c.get("chi_max", chi_max)), label, policy_python,
                    source_root, interface_path, config_path, call_timeout,
                    policy_uid, exchange_root) for c in cases]
        deadline = started + wall_sec if wall_sec > 0 else None
        try:
            # Only the unbounded development path stays in-process. Scored
            # callers always supply a positive wall deadline and therefore use
            # verified worker sessions even when workers=1.
            if n <= 1 and deadline is None:
                results = [_run_one(item) for item in payload]
            else:
                results = _run_workers(payload, n, deadline)
        except _PanelTimeout:
            timed_out = True
        except _WorkerSetupError as exc:
            setup_error = exc
    finally:
        shutil.rmtree(exchange_root, ignore_errors=True)

    elapsed = time.monotonic() - started
    if timed_out:
        return {"label": label, "status": "timeout", "cases": [],
                "wall_sec": elapsed}
    if setup_error is not None:
        return {
            "label": label, "status": "runtime", "cases": [],
            "error": str(setup_error), "failed_case": setup_error.case_id,
            "wall_sec": elapsed,
        }
    bad = [r for r in results if r.get("status") != "ok"]
    if bad:
        return {"label": label, "status": bad[0]["status"], "cases": [],
                "error": bad[0].get("error", ""), "failed_case": bad[0]["id"],
                "wall_sec": elapsed}
    if wall_sec and elapsed > wall_sec:
        return {"label": label, "status": "timeout", "cases": [],
                "wall_sec": elapsed}
    return {"label": label, "status": "ok", "cases": results,
            "wall_sec": elapsed}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source-root", default="/app")
    ap.add_argument("--interface", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--policy-python", default=sys.executable)
    ap.add_argument("--label", default="DEV")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--wall-sec", type=float, default=0.0)
    ap.add_argument("--call-timeout", type=float, default=300.0)
    # Scored runs pass an unprivileged uid for the candidate process; dev
    # runs omit it and the policy stays in-uid.
    ap.add_argument("--policy-uid", type=int, default=None)
    args = ap.parse_args()

    with open(args.cases) as fh:
        doc = json.load(fh)
    cases = doc["cases"] if isinstance(doc, dict) else doc
    out = run_panel(cases, label=args.label, policy_python=args.policy_python,
                    source_root=args.source_root,
                    interface_path=args.interface, config_path=args.config,
                    workers=args.workers, wall_sec=args.wall_sec,
                    call_timeout=args.call_timeout, policy_uid=args.policy_uid)
    # 0600: the candidate uid must not be able to rewrite what the scorer
    # reads, even though it can see this path in our /proc/<pid>/cmdline.
    tmp = args.out + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(out, fh)
    os.replace(tmp, args.out)
    print(json.dumps({"status": out["status"],
                      "wall_sec": round(out.get("wall_sec", 0.0), 3),
                      "n_cases": len(out.get("cases", []))}))
    return 0 if out["status"] == "ok" else 3


if __name__ == "__main__":
    sys.exit(main())

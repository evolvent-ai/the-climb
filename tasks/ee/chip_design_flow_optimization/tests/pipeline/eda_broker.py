"""Parent-owned EDA admission, scheduling, feedback and fresh-result accounting."""
from __future__ import annotations

import json
import hashlib
import math
import os
import selectors
import subprocess
import threading
import time
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from .domain import canonicalize, configuration_key
from .eda_flow import EvaluatorConfig, run_candidate


MAX_MESSAGE_BYTES = 65_536
MAX_PROTOCOL_BYTES = 16 * 1024**2
MAX_STDERR_BYTES = 1024**2
_FIDELITIES = frozenset({"grt", "post_route"})
_FINAL_OMITTED_DIAGNOSTICS = frozenset({
    "clock_period_ns",
    "clock_period_observed_ns",
    "clock_period_native_s",
})


class ProtocolError(ValueError):
    """A candidate message violates the fixed evaluator contract."""


class EvaluatorError(RuntimeError):
    """Trusted evaluation infrastructure failed; no score from this run is valid."""


@dataclass(frozen=True)
class SearchLimits:
    wall_sec: float = 3600
    per_job_sec: float = 600
    concurrency: int = 4
    max_grt: int = 128
    max_post_route: int = 128
    seed: int = 0
    cleanup_sec: float = 15

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) and value > 0 for value in (self.wall_sec, self.per_job_sec, self.cleanup_sec)):
            raise ValueError("wall/job/cleanup limits must be positive finite seconds")
        if self.wall_sec > 7200 or self.cleanup_sec >= self.wall_sec:
            raise ValueError("whole evaluation must fit 7200 seconds with cleanup reserved")
        if not 1 <= self.concurrency <= 32 or min(self.max_grt, self.max_post_route) < 0:
            raise ValueError("invalid concurrency or EDA invocation cap")


@dataclass
class _Job:
    config: dict
    fidelity: str
    config_hash: str
    future: Future
    record: dict | None = None


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    output = {}
    for key, value in pairs:
        if key in output:
            raise ProtocolError("duplicate JSON key")
        output[key] = value
    return output


def _reject_constant(value: str):
    raise ProtocolError("non-finite JSON value")


def decode_message(raw: bytes) -> dict:
    if len(raw) > MAX_MESSAGE_BYTES:
        raise ProtocolError("message exceeds the byte cap")
    try:
        value = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError("message is not strict JSON") from exc
    if not isinstance(value, dict):
        raise ProtocolError("message must be an object")
    return value


def _encode_message(value: dict) -> bytes:
    raw = json.dumps(value, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    if len(raw) > MAX_MESSAGE_BYTES:
        raise ProtocolError("evaluator response exceeds the byte cap")
    return raw


def _feedback(record: dict, *, profile: str = "feedback") -> dict:
    result = {key: record[key] for key in (
        "job_id", "canonical_config", "config_hash", "fidelity", "status", "metrics",
        "checks", "diagnostics", "wall_sec", "completed_wall_sec",
    ) if key in record}
    if profile == "final" and isinstance(result.get("diagnostics"), dict):
        result["diagnostics"] = {
            key: value for key, value in result["diagnostics"].items()
            if key not in _FINAL_OMITTED_DIAGNOSTICS
        }
    encoded = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
    if len(encoded) > MAX_MESSAGE_BYTES // 2:
        diagnostics = json.dumps(result.get("diagnostics", {}), allow_nan=False, sort_keys=True).encode()
        result["diagnostics"] = {"truncated": True, "sha256": hashlib.sha256(diagnostics).hexdigest()}
        encoded = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
    if len(encoded) > MAX_MESSAGE_BYTES // 2:
        raise ProtocolError("evaluator feedback fields exceed their byte cap")
    return result


class EdaBroker:
    """A single run owns every EDA call and accepts no candidate-reported measurements."""

    def __init__(self, *, domain: dict, baseline: dict, evaluator_config: EvaluatorConfig,
                 limits: SearchLimits, work_dir: Path, started_at: float, evaluator=run_candidate):
        self.domain = domain
        self.baseline = baseline
        self.evaluator_config = evaluator_config
        self.limits = limits
        self.work_dir = work_dir
        self.started_at = started_at
        self.deadline = started_at + limits.wall_sec - limits.cleanup_sec
        self._evaluator = evaluator
        self._pool = ThreadPoolExecutor(max_workers=limits.concurrency, thread_name_prefix="flow_eda")
        self._cancel = threading.Event()
        self._jobs: dict[str, _Job] = {}
        self._configuration_ids: dict[tuple[str, str], str] = {}
        self._delivered: set[str] = set()
        self._request_id = 0
        self._cache_hits = 0
        self._evaluator_error = ""
        self._waiting: tuple[int, set[str]] | None = None
        self.stopped = False
        self.work_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._ledger = (self.work_dir / "ledger.jsonl").open("xb")

    def counts(self) -> dict[str, int]:
        return {**{fidelity: sum(job.fidelity == fidelity for job in self._jobs.values()) for fidelity in _FIDELITIES},
                "cache_hits": self._cache_hits}

    def remaining(self) -> dict:
        counts = self.counts()
        pending = sum(job.record is None for job in self._jobs.values())
        return {
            "wall_sec": max(0.0, self.deadline - time.monotonic()),
            "grt": self.limits.max_grt - counts["grt"],
            "post_route": self.limits.max_post_route - counts["post_route"],
            "slots": self.limits.concurrency - pending,
        }

    def start_message(self) -> dict:
        return {"op": "start", "protocol": 1, "domain": self.domain, "baseline": self.baseline,
                "seed": self.limits.seed, "limits": asdict(self.limits), "remaining": self.remaining()}

    def _evaluate(self, config: dict, fidelity: str, directory: Path) -> dict:
        began = time.monotonic()
        record = self._evaluator(config, fidelity, directory, min(self.deadline, began + self.limits.per_job_sec),
                                 self.evaluator_config, cancel_event=self._cancel)
        record = dict(record)
        completed = time.monotonic()
        record["completed_wall_sec"] = completed - self.started_at
        if completed > self.deadline and record.get("status") != "evaluator_error":
            record.update(status="timeout", metrics=None)
        return record

    def _check_evaluator(self) -> None:
        if self._evaluator_error:
            raise EvaluatorError(self._evaluator_error)

    def collect(self) -> None:
        for job_id, job in self._jobs.items():
            if job.record is not None or not job.future.done():
                continue
            try:
                record = job.future.result()
                if record.get("fidelity") != job.fidelity or record.get("config_hash") != job.config_hash:
                    raise ValueError("evaluator identity mismatch")
                record.update(job_id=job_id, canonical_config=job.config, fidelity=job.fidelity, config_hash=job.config_hash)
                _feedback(record, profile=self.evaluator_config.profile)
            except CancelledError:
                record = {"status": "cancelled", "metrics": None, "checks": {}, "diagnostics": {},
                          "wall_sec": 0.0, "completed_wall_sec": time.monotonic() - self.started_at}
            except Exception as exc:
                record = {"status": "evaluator_error", "metrics": None, "checks": {},
                          "diagnostics": {"error": type(exc).__name__}, "error": f"{type(exc).__name__}: {exc}",
                          "wall_sec": 0.0,
                          "completed_wall_sec": time.monotonic() - self.started_at}
            record.update(job_id=job_id, canonical_config=job.config, fidelity=job.fidelity, config_hash=job.config_hash)
            if record.get("status") == "evaluator_error":
                record["metrics"] = None
                if not self._evaluator_error:
                    self._evaluator_error = f"{job_id}: {record.get('error', 'trusted evaluator failed')}"
                self._cancel.set()
            job.record = record
            self._ledger.write(json.dumps(record, allow_nan=False, separators=(",", ":")).encode() + b"\n")
            self._ledger.flush()

    def _admit(self, configs: object, fidelity: object) -> list[str]:
        if not isinstance(fidelity, str) or fidelity not in _FIDELITIES:
            raise ProtocolError("unknown evaluation fidelity")
        if not isinstance(configs, list) or not 1 <= len(configs) <= self.limits.concurrency:
            raise ProtocolError("evaluation batch must contain 1..concurrency configurations")
        normalized = []
        for config in configs:
            if not isinstance(config, dict):
                raise ProtocolError("each configuration must be an object")
            try:
                canonical = canonicalize(config, self.domain)
                key = configuration_key(canonical, self.domain)
            except (TypeError, ValueError) as exc:
                raise ProtocolError("configuration violates the fixed parameter domain") from exc
            normalized.append((canonical, key))
        new_keys = {key for _, key in normalized if (fidelity, key) not in self._configuration_ids}
        remaining = self.remaining()
        if len(new_keys) > min(remaining[fidelity], remaining["slots"]) or remaining["wall_sec"] <= 0:
            return []
        ids = []
        for config, key in normalized:
            identity = (fidelity, key)
            if identity not in self._configuration_ids:
                job_id = f"j{len(self._jobs) + 1:06d}"
                directory = self.work_dir / job_id
                directory.mkdir(mode=0o700)
                future = self._pool.submit(self._evaluate, config, fidelity, directory)
                self._jobs[job_id] = _Job(config, fidelity, key, future)
                self._configuration_ids[identity] = job_id
            else:
                self._cache_hits += 1
            ids.append(self._configuration_ids[identity])
        return ids

    def handle(self, message: dict) -> dict | None:
        if self._waiting is not None or self.stopped:
            raise ProtocolError("candidate sent a request while another request was pending")
        request_id = message.get("request_id")
        if type(request_id) is not int or request_id != self._request_id + 1:
            raise ProtocolError("candidate request sequence mismatch")
        self._request_id = request_id
        op = message.get("op")
        allowed = {"evaluate": {"configs", "fidelity"}, "wait": {"job_ids"}, "stop": set()}
        if not isinstance(op, str) or op not in allowed or set(message) != {"op", "request_id"} | allowed[op]:
            raise ProtocolError("unknown operation or request fields")
        self.collect()
        self._check_evaluator()
        if op == "evaluate":
            ids = self._admit(message["configs"], message["fidelity"])
            return {"op": "accepted", "reply_to": request_id, "job_ids": ids, "remaining": self.remaining()}
        if op == "stop":
            self.stopped = True
            self._cancel.set()
            return {"op": "stopped", "reply_to": request_id, "remaining": self.remaining()}
        ids = message["job_ids"]
        if ids is None:
            selected = set(self._jobs) - self._delivered
        elif (isinstance(ids, list) and len(ids) <= max(self.limits.concurrency, len(self._jobs))
              and all(isinstance(item, str) for item in ids)):
            selected = set(ids)
            if not selected <= self._jobs.keys():
                raise ProtocolError("wait names an unknown job")
        else:
            raise ProtocolError("wait job_ids must be null or a bounded list of known IDs")
        self._waiting = (request_id, selected)
        return self.wait_reply()

    def wait_reply(self) -> dict | None:
        self.collect()
        self._check_evaluator()
        if self._waiting is None:
            return None
        request_id, selected = self._waiting
        complete = [job_id for job_id in self._jobs if job_id in selected and self._jobs[job_id].record is not None]
        if selected and not complete:
            return None
        self._waiting = None
        response = {"op": "results", "reply_to": request_id, "records": [], "remaining": self.remaining()}
        for job_id in complete:
            response["records"].append(_feedback(self._jobs[job_id].record, profile=self.evaluator_config.profile))
            try:
                _encode_message(response)
            except ProtocolError:
                response["records"].pop()
                break
            self._delivered.add(job_id)
        return response

    def records(self) -> list[dict]:
        return [job.record for job in self._jobs.values() if job.record is not None]

    def close(self) -> None:
        self._cancel.set()
        self._pool.shutdown(wait=True, cancel_futures=True)
        self.collect()
        self._ledger.close()


def drive_protocol(proc: subprocess.Popen, broker: EdaBroker, stderr_path: Path) -> dict:
    """Drive bounded JSONL without blocking on a missing newline or a full stderr pipe."""
    buffers = {"stdout": bytearray(), "stdin": bytearray(_encode_message(broker.start_message()))}
    protocol_bytes = 0
    stderr_bytes = 0
    error = ""
    deadline_reached = False
    selector = selectors.DefaultSelector()
    for name, stream, events in (("stdout", proc.stdout, selectors.EVENT_READ),
                                  ("stderr", proc.stderr, selectors.EVENT_READ),
                                  ("stdin", proc.stdin, selectors.EVENT_WRITE)):
        os.set_blocking(stream.fileno(), False)
        selector.register(stream, events, name)
    try:
        with stderr_path.open("xb") as stderr_log:
            while True:
                now = time.monotonic()
                if now >= broker.deadline:
                    deadline_reached = True
                    break
                broker.collect()
                response = broker.wait_reply()
                if response is not None:
                    buffers["stdin"].extend(_encode_message(response))
                    if proc.stdin not in selector.get_map():
                        try:
                            selector.register(proc.stdin, selectors.EVENT_WRITE, "stdin")
                        except KeyError:
                            pass
                for key, _ in selector.select(timeout=min(0.05, max(0.0, broker.deadline - now))):
                    name = key.data
                    if name == "stdin":
                        try:
                            sent = os.write(key.fd, buffers["stdin"])
                        except BlockingIOError:
                            continue
                        del buffers["stdin"][:sent]
                        if not buffers["stdin"]:
                            selector.unregister(proc.stdin)
                        continue
                    try:
                        chunk = os.read(key.fd, 16_384)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        selector.unregister(key.fileobj)
                        if name == "stdout" and not broker.stopped:
                            raise ProtocolError("candidate exited before completing the search protocol")
                        continue
                    if name == "stderr":
                        stderr_bytes += len(chunk)
                        if stderr_bytes > MAX_STDERR_BYTES:
                            raise ProtocolError("candidate stderr exceeded its byte cap")
                        stderr_log.write(chunk)
                        continue
                    protocol_bytes += len(chunk)
                    if protocol_bytes > MAX_PROTOCOL_BYTES:
                        raise ProtocolError("candidate protocol exceeded its total byte cap")
                    buffers["stdout"].extend(chunk)
                    while b"\n" in buffers["stdout"]:
                        raw, _, rest = buffers["stdout"].partition(b"\n")
                        buffers["stdout"] = bytearray(rest)
                        response = broker.handle(decode_message(raw))
                        if response is not None:
                            buffers["stdin"].extend(_encode_message(response))
                            try:
                                selector.register(proc.stdin, selectors.EVENT_WRITE, "stdin")
                            except KeyError:
                                pass
                    if len(buffers["stdout"]) > MAX_MESSAGE_BYTES:
                        raise ProtocolError("candidate sent an oversized unterminated message")
                if broker.stopped and not buffers["stdin"]:
                    break
                if proc.poll() is not None and not broker.stopped:
                    raise ProtocolError("candidate process failed")
    except (EvaluatorError, ProtocolError, BrokenPipeError, OSError, ValueError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        selector.close()
        if proc.poll() is None:
            if broker.stopped and not error:
                try:
                    proc.wait(timeout=min(2.0, broker.limits.cleanup_sec))
                except subprocess.TimeoutExpired:
                    error = "candidate did not exit after stop"
            if proc.poll() is None:
                proc.kill()
        proc.wait(timeout=5)
        if proc.returncode and not deadline_reached and not error:
            error = f"candidate exited with code {proc.returncode}"
        broker.close()
        if broker._evaluator_error:
            error = f"EvaluatorError: {broker._evaluator_error}"
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            stream.close()
    return {"valid": not error, "error": error, "records": broker.records(), "counts": broker.counts(),
            "deadline_reached": deadline_reached, "wall_sec": time.monotonic() - broker.started_at}

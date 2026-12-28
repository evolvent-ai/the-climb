"""Bounded input frames and JSON result messages for development and grading."""

from __future__ import annotations

import hashlib
import json
import marshal
import os
import selectors
import time
from collections.abc import Iterable

MAX_MESSAGE_BYTES = 16 * 1024 * 1024



class ProtocolError(RuntimeError):
    pass


class _LineReader:
    def __init__(self, stream) -> None:
        self._fd = stream.fileno()
        self._buffer = bytearray()
        self._selector = selectors.DefaultSelector()
        self._selector.register(self._fd, selectors.EVENT_READ)

    def close(self) -> None:
        self._selector.close()

    def read_json(self, deadline: float) -> dict:
        while True:
            newline = self._buffer.find(b"\n")
            if newline >= 0:
                raw = bytes(self._buffer[:newline])
                del self._buffer[: newline + 1]
                if not raw:
                    continue
                try:
                    value = json.loads(raw)
                except (UnicodeError, ValueError, json.JSONDecodeError) as exc:
                    raise ProtocolError("candidate emitted invalid JSON") from exc
                if not isinstance(value, dict):
                    raise ProtocolError("candidate message must be an object")
                return value
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("candidate suite deadline exceeded")
            if not self._selector.select(remaining):
                raise TimeoutError("candidate suite deadline exceeded")
            chunk = os.read(self._fd, 64 * 1024)
            if not chunk:
                raise ProtocolError("candidate process closed the protocol stream")
            self._buffer.extend(chunk)
            if len(self._buffer) > MAX_MESSAGE_BYTES:
                raise ProtocolError("candidate protocol message is too large")


def _write_message(stream, payload: bytes) -> None:
    if len(payload) > MAX_MESSAGE_BYTES:
        raise ProtocolError("grader protocol message is too large")
    stream.write(len(payload).to_bytes(4, "big") + payload)
    stream.flush()


def _send_case(stream, case_id: int, instance: dict, seed: int) -> str:
    # Version 2 encodes primitive numbers exactly and does not encode object
    # identity. Sorted keys give the child the same mapping order on every run.
    # Only trusted inputs use this format; candidate results remain bounded JSON.
    ordered = {name: instance[name] for name in sorted(instance)}
    payload = marshal.dumps({"instance": ordered, "seed": seed}, 2)
    _write_message(stream, b"C" + case_id.to_bytes(8, "big") + payload)
    return hashlib.sha256(payload).hexdigest()


def drive_process(proc, records: Iterable[dict], timeout_s: float) -> dict:
    """Run isolated cases and retain only the primitives needed for scoring."""
    started = time.monotonic()
    deadline = started + max(float(timeout_s), 0.1)
    outputs: list[dict] = []
    scoring_records: list[dict] = []
    reader = _LineReader(proc.stdout)
    status = "ok"
    error = ""
    try:
        for case_id, record in enumerate(records):
            instance = record["instance"]
            truth = record["truth"]
            input_sha256 = _send_case(proc.stdin, case_id, instance, int(record["candidate_seed"]))
            while True:
                message = reader.read_json(deadline)
                if message.get("case_id") != case_id:
                    raise ProtocolError("candidate case_id is out of sequence")
                operation = message.get("op")
                if operation != "result":
                    raise ProtocolError("unexpected candidate operation")
                output = message.get("output")
                if not isinstance(output, dict):
                    output = {"status": "error", "error_type": "CandidateProtocolError"}
                output = dict(output)
                if output.get("status") != "ok":
                    raise ProtocolError("candidate failed on a dataset")
                outputs.append(output)
                scoring_records.append(
                    {
                        "ordinal": record["ordinal"],
                        "input_sha256": input_sha256,
                        "instance": {
                            "q_levels": instance["q_levels"],
                            "outcome_threshold": instance["outcome_threshold"],
                            "label_budget": instance["label_budget"],
                        },
                        "truth": {
                            "stratum": truth["stratum"],
                            "replicate": truth["replicate"],
                            "repeat": truth["repeat"],
                            "target_y": truth["target_y"],
                        },
                    }
                )
                break
        _write_message(proc.stdin, b"S")
        proc.stdin.close()
        remaining = max(0.1, deadline - time.monotonic())
        if proc.wait(timeout=remaining) != 0:
            raise ProtocolError("candidate worker exited nonzero")
    except Exception as exc:
        status = "error"
        error = f"{type(exc).__name__}: {exc}"
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
    finally:
        reader.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
    return {
        "status": status,
        "outputs": outputs if status == "ok" else [],
        "records": scoring_records if status == "ok" else [],
        "elapsed_s": time.monotonic() - started,
        "error": error,
    }

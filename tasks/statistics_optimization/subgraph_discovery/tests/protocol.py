"""Parent-side streaming protocol shared by development and grading."""

from __future__ import annotations

import hashlib
import json
import os
import selectors
import time

MAX_MESSAGE_BYTES = 16 * 1024 * 1024


class ProtocolError(RuntimeError):
    pass


class GenerationError(RuntimeError):
    """The protected record producer failed before returning its next case."""


def _trusted_records(records):
    try:
        yield from records
    except Exception as exc:
        raise GenerationError("trusted case generation failed") from exc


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
                value = json.loads(raw)
                if not isinstance(value, dict):
                    raise ProtocolError("candidate message must be an object")
                return value
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self._selector.select(remaining):
                raise TimeoutError("candidate suite deadline exceeded")
            chunk = os.read(self._fd, 64 * 1024)
            if not chunk:
                raise ProtocolError("candidate process closed the protocol stream")
            self._buffer.extend(chunk)
            if len(self._buffer) > MAX_MESSAGE_BYTES:
                raise ProtocolError("candidate protocol message is too large")


def _send(stream, message: dict) -> str:
    payload = json.dumps(message, separators=(",", ":"), allow_nan=False).encode()
    if len(payload) > MAX_MESSAGE_BYTES:
        raise ProtocolError("grader protocol message is too large")
    stream.write(payload + b"\n")
    stream.flush()
    return hashlib.sha256(payload).hexdigest()


def drive_process(proc, records, timeout_s: float) -> dict:
    started = time.monotonic()
    deadline = started + max(float(timeout_s), 0.1)
    outputs: list[dict] = []
    scoring_records: list[dict] = []
    reader = _LineReader(proc.stdout)
    status, error = "ok", ""
    records = _trusted_records(records)
    try:
        for case_id, record in enumerate(records):
            input_sha256 = _send(
                proc.stdin,
                {
                    "op": "case",
                    "case_id": case_id,
                    "instance": record["instance"],
                    "seed": int(record["candidate_seed"]),
                },
            )
            message = reader.read_json(deadline)
            if message.get("op") != "result" or message.get("case_id") != case_id:
                raise ProtocolError("candidate result is out of sequence")
            output = message.get("output")
            outputs.append(output if isinstance(output, dict) else {"status": "error"})
            truth = record["truth"]
            scoring_records.append(
                {
                    "input_sha256": input_sha256,
                    "instance": {
                        "n": record["instance"]["n"],
                        "alpha": record["instance"]["alpha"],
                        "search_budget": record["instance"]["search_budget"],
                    },
                    "truth": {
                        "stratum": truth["stratum"],
                        "family_id": truth.get("family_id", truth["stratum"]),
                        "scale": truth.get("scale", "unspecified"),
                        "budget_tier": truth.get("budget_tier", "unspecified"),
                        "signal_band": truth.get("signal_band", "unspecified"),
                        "signal_strength": float(truth.get("signal_strength", 0.0)),
                        "dataset_id": truth.get("dataset_id", ""),
                        "background_kind": truth.get("background_kind", "unknown"),
                        "plant_kind": truth.get("plant_kind", "unknown"),
                        "is_null": int(truth["is_null"]),
                        "planted": list(truth["planted"]),
                        "stability_only": bool(truth.get("stability_only", False)),
                    },
                }
            )
        _send(proc.stdin, {"op": "stop"})
        proc.stdin.close()
        if proc.wait(timeout=max(0.1, deadline - time.monotonic())) != 0:
            raise ProtocolError("candidate worker exited nonzero")
    except GenerationError:
        raise
    except Exception as exc:
        status, error = "error", f"{type(exc).__name__}: {exc}"
    finally:
        # This also runs for the suite-wide alarm (a BaseException), ensuring
        # an exhausted evaluator cannot leave the candidate worker running.
        reader.close()
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
            proc.wait(timeout=5)
        for stream in (proc.stdin, proc.stdout):
            if stream is not None and not stream.closed:
                stream.close()
    return {
        "status": status,
        "outputs": outputs if status == "ok" else [],
        "records": scoring_records if status == "ok" else [],
        "elapsed_s": time.monotonic() - started,
        "error": error,
    }

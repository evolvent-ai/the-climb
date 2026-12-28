"""Sequence-only client for the fixed ESMFold service.

The service returns predicted PDBs, never weights, embeddings, logits, or files
chosen by the caller. Requests preserve the scorer's length buckets and batches.
Waiting for a fold is part of the caller's training/design wall-clock budget.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import tempfile
import time

SOCKET_PATH = "/run/pif-fold/fold.sock"
PROTOCOL = 1
MAX_SEQUENCES = 64
MAX_RESIDUES = 8192
MAX_LENGTH = 500
MAX_REPLY_BYTES = 16 * 1024 * 1024
STANDARD_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")


class FoldingError(RuntimeError):
    """The fixed folding service could not complete a request."""


def _rpc(message: dict, *, socket_path: str | None = None,
         timeout: float = 660.0) -> dict:
    path = socket_path or os.environ.get("TASK_FOLD_SOCK", SOCKET_PATH)
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise FoldingError("folding_service_timeout")
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                conn.settimeout(min(5.0, remaining))
                conn.connect(path)
                conn.settimeout(remaining)
                conn.sendall(json.dumps(message, separators=(",", ":")).encode() + b"\n")
                with conn.makefile("rb") as stream:
                    raw = stream.readline(MAX_REPLY_BYTES + 1)
            if not raw.endswith(b"\n") or len(raw) > MAX_REPLY_BYTES:
                raise FoldingError("invalid_folding_response")
            response = json.loads(raw)
            if not isinstance(response, dict) or response.get("protocol") != PROTOCOL:
                raise FoldingError("invalid_folding_response")
        except (OSError, ValueError) as exc:
            raise FoldingError("folding_service_unavailable") from exc
        if response.get("ok") is True:
            return response
        if response.get("error") != "busy":
            raise FoldingError("folding_service_" + str(response.get("error", "failed")))
        time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))


def service_status(*, socket_path: str | None = None) -> dict:
    return _rpc({"action": "status", "protocol": PROTOCOL},
                socket_path=socket_path, timeout=5.0)


def _packets(sequences: list[str]) -> list[list[int]]:
    """Split only BETWEEN the canonical max-eight, tolerance-32 batches."""
    batches: list[list[int]] = []
    batch: list[int] = []
    for i in sorted(range(len(sequences)), key=lambda j: len(sequences[j])):
        if batch and (len(batch) >= 8
                      or len(sequences[i]) - len(sequences[batch[0]]) > 32):
            batches.append(batch)
            batch = []
        batch.append(i)
    if batch:
        batches.append(batch)
    packets: list[list[int]] = []
    packet: list[int] = []
    residues = 0
    for batch in batches:
        count = sum(len(sequences[i]) for i in batch)
        if packet and (len(packet) + len(batch) > MAX_SEQUENCES
                       or residues + count > MAX_RESIDUES):
            packets.append(packet)
            packet, residues = [], 0
        packet.extend(batch)
        residues += count
    if packet:
        packets.append(packet)
    return packets


def fold_sequences(sequences: list[str], out_dir: str, *, device: str = "cuda",
                   socket_path: str | None = None) -> list[str]:
    """Return one predicted-PDB path per sequence, in the original order.

The model revision, recycling, precision, and batching policy are fixed by the
service. ``device`` selects one of the task's allocated GPUs (cuda:0 or cuda:1).
All filesystem writes happen here in the unprivileged client, not in the service.
"""
    sequences = list(sequences)
    if any(not isinstance(s, str) or not 1 <= len(s) <= MAX_LENGTH
           or set(s) - STANDARD_AA for s in sequences):
        raise ValueError("folding requires 1..500 standard amino acids per sequence")
    devices = {"cuda": 0, "cuda:0": 0, "cuda:1": 1}
    if str(device) not in devices:
        raise ValueError("folding device must be cuda, cuda:0, or cuda:1")
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths: list[str | None] = [None] * len(sequences)
    for packet in _packets(sequences):
        response = _rpc({"action": "fold", "protocol": PROTOCOL,
                         "device_index": devices[str(device)],
                         "sequences": [sequences[i] for i in packet]},
                        socket_path=socket_path)
        pdbs = response.get("pdbs")
        if (not isinstance(pdbs, list) or len(pdbs) != len(packet)
                or any(not isinstance(pdb, str) or not pdb for pdb in pdbs)):
            raise FoldingError("invalid_folding_response")
        for i, pdb in zip(packet, pdbs):
            target = output / f"design_{i:06d}.pdb"
            with tempfile.NamedTemporaryFile(mode="w", dir=output, delete=False) as f:
                temporary = f.name
                f.write(pdb)
            try:
                os.replace(temporary, target)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
            paths[i] = str(target)
    return [str(p) for p in paths]


__all__ = ["FoldingError", "fold_sequences", "service_status"]

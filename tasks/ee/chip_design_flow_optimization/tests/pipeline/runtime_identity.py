"""Verify the installed physical tools and their actual dynamic-library resolution.

This is a run-level preflight, not a candidate measurement. The immutable manifest
remains the expected identity; installing unrelated agent software cannot refresh it.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import selectors
import signal
import stat
import subprocess
import time

from .eda_flow import EvaluationFailure, EvaluatorConfig

TOOLS = ("openroad", "yosys", "klayout")
MAX_IDENTITY_SEC = 30.0
MAX_LDD_SEC = 5.0
CLEANUP_SEC = 1.0
MAX_LDD_BYTES = 1024 * 1024
MAX_DOCUMENT_BYTES = 1024 * 1024
MAX_FILE_BYTES = 2 * 1024**3
MAX_DEPENDENCIES = 512
HASH_CHUNK_BYTES = 1024 * 1024
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_PATH = re.compile(r"/[A-Za-z0-9_./+-]+\Z")
_SONAME = re.compile(r"[A-Za-z0-9_+.-]+\Z")
_ADDRESS = re.compile(r"\(0x[0-9a-fA-F]+\)\Z")
_VDSO = "linux-vdso.so.1"


def _fail(reason: str) -> None:
    raise EvaluationFailure("evaluator_error", f"physical runtime identity: {reason}")


def _check_deadline(deadline: float) -> None:
    if time.monotonic() >= deadline:
        _fail("verification deadline exceeded")


def _absolute_path(value: object) -> Path:
    if type(value) is not str or not _PATH.fullmatch(value):
        _fail("invalid trusted resource path")
    return Path(value)


def _file_signature(information: os.stat_result) -> tuple[int, ...]:
    return (information.st_dev, information.st_ino, information.st_size,
            information.st_mtime_ns, information.st_ctime_ns)


def _read_and_hash(path: Path, deadline: float, *, collect: bool = False) -> tuple[str, bytes]:
    """Bound memory and check the deadline between reads, rejecting moving inputs."""
    _check_deadline(deadline)
    resolved = path.resolve(strict=True)
    descriptor = os.open(resolved, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    digest = hashlib.sha256()
    chunks: list[bytes] = []
    try:
        original = os.fstat(descriptor)
        cap = MAX_DOCUMENT_BYTES if collect else MAX_FILE_BYTES
        if not stat.S_ISREG(original.st_mode) or not 0 < original.st_size <= cap:
            _fail("trusted identity input is not a bounded nonempty regular file")
        read_bytes = 0
        while True:
            _check_deadline(deadline)
            chunk = os.read(descriptor, HASH_CHUNK_BYTES)
            if not chunk:
                break
            read_bytes += len(chunk)
            if read_bytes > cap:
                _fail("trusted identity input exceeds its size cap")
            digest.update(chunk)
            if collect:
                chunks.append(chunk)
        _check_deadline(deadline)
        expected = _file_signature(original)
        if (read_bytes != original.st_size or _file_signature(os.fstat(descriptor)) != expected
                or path.resolve(strict=True) != resolved
                or _file_signature(resolved.stat()) != expected):
            _fail("trusted identity input changed while reading")
    finally:
        os.close(descriptor)
    return digest.hexdigest(), b"".join(chunks)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            _fail("duplicate identity JSON key")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    _fail("nonfinite identity JSON value")


def _document(raw: bytes) -> dict:
    document = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    if type(document) is not dict:
        _fail("identity document must be an object")
    return document


def _valid_sha(value: object) -> str:
    if type(value) is not str or not _SHA256.fullmatch(value):
        _fail("malformed expected SHA-256")
    return value


def _validate_dependencies(entries: object) -> list[dict[str, str]]:
    if type(entries) is not list or not 0 < len(entries) <= MAX_DEPENDENCIES:
        _fail("missing or unbounded dependency graph")
    names = set()
    for entry in entries:
        if type(entry) is not dict:
            _fail("malformed dependency record")
        name = entry.get("soname")
        if type(name) is not str or not _SONAME.fullmatch(name) or name in names:
            _fail("invalid or duplicate dependency soname")
        names.add(name)
        if name == _VDSO:
            if entry != {"soname": _VDSO, "kind": "kernel_vdso"}:
                _fail("malformed kernel VDSO record")
        else:
            if set(entry) != {"soname", "located_path", "resolved_path", "sha256"}:
                _fail("unknown or missing dependency fields")
            _absolute_path(entry["located_path"])
            _absolute_path(entry["resolved_path"])
            _valid_sha(entry["sha256"])
    return sorted(entries, key=lambda item: (item["soname"], item.get("located_path", "")))


def _run_ldd(path: Path, deadline: float) -> str:
    """Inspect only a previously hash-verified trusted binary, with bounded pipes."""
    _check_deadline(deadline)
    command_deadline = min(deadline, time.monotonic() + MAX_LDD_SEC)
    process = subprocess.Popen(
        ["/usr/bin/ldd", str(path)], stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd="/",
        env={"PATH": "/usr/bin:/bin", "LANG": "C", "LC_ALL": "C", "TZ": "UTC"},
        start_new_session=True, close_fds=True,
    )
    outputs = {"stdout": bytearray(), "stderr": bytearray()}
    try:
        with selectors.DefaultSelector() as selector:
            for name in outputs:
                selector.register(getattr(process, name), selectors.EVENT_READ, name)
            while selector.get_map() or process.poll() is None:
                _check_deadline(command_deadline)
                ready = selector.select(min(0.1, max(0.0, command_deadline - time.monotonic())))
                for key, _ in ready:
                    remaining = MAX_LDD_BYTES - sum(map(len, outputs.values()))
                    chunk = os.read(key.fileobj.fileno(), min(65536, remaining + 1))
                    if not chunk:
                        selector.unregister(key.fileobj)
                    else:
                        outputs[key.data].extend(chunk)
                        if sum(map(len, outputs.values())) > MAX_LDD_BYTES:
                            _fail("ldd output exceeds its size cap")
        _check_deadline(command_deadline)
        if process.returncode != 0 or outputs["stderr"].strip():
            _fail("ldd failed or produced unexpected diagnostics")
        return outputs["stdout"].decode("utf-8", errors="strict")
    finally:
        # Also terminate descendants whose parent already exited. No shell or
        # candidate process is launched by this check.
        try:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=CLEANUP_SEC)
        finally:
            for pipe in (process.stdout, process.stderr):
                if pipe is not None:
                    pipe.close()


def _resolved_dependencies(output: str, deadline: float) -> list[dict[str, str]]:
    entries = []
    for line in output.splitlines():
        _check_deadline(deadline)
        words = line.split()
        if not words:
            continue
        if (len(words) == 2 and words[0] == _VDSO and _ADDRESS.fullmatch(words[1])):
            entries.append({"soname": _VDSO, "kind": "kernel_vdso"})
            continue
        if (len(words) == 4 and words[1] == "=>" and _ADDRESS.fullmatch(words[3])):
            name, located = words[0], words[2]
        elif len(words) == 2 and words[0].startswith("/") and _ADDRESS.fullmatch(words[1]):
            located = words[0]
            name = Path(located).name
        else:
            _fail("unresolved or malformed ldd dependency")
        path = _absolute_path(located)
        resolved = path.resolve(strict=True)
        digest, _ = _read_and_hash(resolved, deadline)
        if path.resolve(strict=True) != resolved:
            _fail("dependency resolution changed while reading")
        entries.append({"soname": name, "located_path": located,
                        "resolved_path": str(resolved), "sha256": digest})
        if len(entries) > MAX_DEPENDENCIES:
            _fail("unbounded ldd dependency graph")
    return _validate_dependencies(entries)


def verify_physical_runtime(options: EvaluatorConfig, *, deadline: float) -> dict:
    """Return a stable attestation or a run-level ``evaluator_error``.

    The caller supplies an absolute monotonic deadline and accounts this check
    inside its verifier budget. Each invocation also has a 30-second cap.
    No package inventory, harness install, elapsed time, or ASLR address enters
    the attestation. It can therefore be compared directly at run start/end.
    """
    try:
        if type(deadline) not in {int, float} or not math.isfinite(deadline):
            _fail("invalid verification deadline")
        deadline = min(deadline, time.monotonic() + MAX_IDENTITY_SEC) - CLEANUP_SEC
        _check_deadline(deadline)
        manifest_path = _absolute_path(str(options.manifest))
        manifest_sha, raw = _read_and_hash(manifest_path, deadline, collect=True)
        manifest = _document(raw)
        expected_tools, build = manifest.get("tools"), manifest.get("build")
        if type(expected_tools) is not dict or type(build) is not dict:
            _fail("toolchain manifest lacks physical identities")
        dependency_path = manifest_path.parent / "manifests/linked_dependencies.json"
        dependencies_sha, raw = _read_and_hash(dependency_path, deadline, collect=True)
        if dependencies_sha != _valid_sha(build.get("linked_dependencies_sha256")):
            _fail("dependency-list bytes differ from the toolchain manifest")
        expected_dependencies = _document(raw)
        if set(expected_dependencies) != set(TOOLS):
            _fail("dependency-list tool set differs from the fixed evaluator")
        expected_dependencies = {
            name: _validate_dependencies(expected_dependencies[name]) for name in TOOLS
        }
        tool_paths, tool_hashes = {}, {}
        for name in TOOLS:
            expected = expected_tools.get(name)
            if type(expected) is not dict:
                _fail(f"missing {name} identity")
            path = _absolute_path(str(getattr(options, name)))
            if path != _absolute_path(expected.get("path")) or not os.access(path, os.X_OK):
                _fail(f"configured {name} path differs or is not executable")
            digest, _ = _read_and_hash(path, deadline)
            if digest != _valid_sha(expected.get("sha256")):
                _fail(f"{name} binary differs from the toolchain manifest")
            tool_paths[name], tool_hashes[name] = path, digest
        # All binaries are verified before any ldd process is started.
        for name in TOOLS:
            actual = _resolved_dependencies(_run_ldd(tool_paths[name], deadline), deadline)
            if actual != expected_dependencies[name]:
                _fail(f"{name} actual linked dependencies differ from the toolchain manifest")
        _check_deadline(deadline)
        return {
            "schema_version": 1, "status": "verified",
            "toolchain_manifest_sha256": manifest_sha,
            "linked_dependencies_sha256": dependencies_sha,
            "tools_sha256": tool_hashes,
            "dependency_records": sum(map(len, expected_dependencies.values())),
        }
    except EvaluationFailure as exc:
        if exc.status == "evaluator_error":
            raise
        raise EvaluationFailure("evaluator_error", "physical runtime identity verification failed") from exc
    except Exception as exc:
        raise EvaluationFailure(
            "evaluator_error", f"physical runtime identity unavailable ({type(exc).__name__})",
        ) from exc

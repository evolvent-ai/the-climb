#!/usr/bin/env python3
"""Fetch, verify, and install the immutable public retrieval reference.

The repository intentionally carries metadata, not third-party Fourier
coefficient arrays.  This tool fetches two raw result rows from an immutable
Hugging Face dataset revision over public HTTPS, verifies every byte and every
decoded boundary against ``reference_manifest.json``, selects the fixed
K-compliant 32-boundary subset, and atomically writes the canonical
``submission.json``.

This is oracle/reference/release-replay tooling.  Candidate scoring, loop-test,
and final verification never import or invoke it and never need network I/O.
There is deliberately no local-payload fallback and no raw-row/boundary cache:
any transport, size, hash, JSON, identity, selection, interface, or output
failure exits nonzero and never substitutes local payload bytes.

Only the Python standard library is used.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import ssl
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Callable, NamedTuple


HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = HERE / "reference_manifest.json"
DEFAULT_APP_DIR = Path(os.environ.get("APP_DIR", "/app"))

SCHEMA_VERSION = "constellaration-public-reference/v1"
HF_ORIGIN = "https://huggingface.co"
DATASET_ID = "proxima-fusion/constellaration-bench-results"
EXPECTED_REVISION = "adc1dd08bc10739a4cc2176d884f46b23aad04eb"
LICENSE_STATE = "explicit_off_platform_redistribution_not_proved"
LICENSE_AUDIT_SUMMARY = (
    "public access and immutable addressing verified; no explicit off-platform "
    "redistribution grant found; release retains metadata only and fetches "
    "through the source service"
)
REVISION_RE = re.compile(r"[0-9a-f]{40}\Z")
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
MAX_MANIFEST_BYTES = 64 * 1024
MAX_REMOTE_BYTES = 2 * 1024 * 1024
MAX_TIMEOUT_SEC = 300.0
DEFAULT_TIMEOUT_SEC = 120.0
DEFAULT_ATTEMPTS = 3
P2_COUNT = 1
P3_COUNT = 200
K = 32

# These are the in-image-audit greedy-selection indices in selection order.
# Keeping the list in both code and metadata makes an accidental K/index edit
# fail closed before any network request or output write.
EXPECTED_SELECTION_INDICES = (
    100, 6, 168, 59, 138, 180, 31, 0,
    78, 119, 156, 48, 19, 92, 130, 111,
    150, 64, 162, 41, 13, 24, 144, 172,
    50, 124, 103, 35, 165, 45, 158, 98,
)

EXPECTED_ROWS = {
    "p2": {
        "problem_type": "simple_to_build",
        "path": (
            "simple_to_build/"
            "2026-07-10T17-20-55.306560_simple_to_build_results.json"
        ),
        "boundary_count": P2_COUNT,
        "submission_time": "2026-07-10T17:20:55.306560",
        "user_label_observed_unauthenticated": "davidkh",
    },
    "p3": {
        "problem_type": "mhd_stable",
        "path": (
            "mhd_stable/"
            "2026-07-10T20-51-16.398744_mhd_stable_results.json"
        ),
        "boundary_count": P3_COUNT,
        "submission_time": "2026-07-10T20:51:16.398744",
        "user_label_observed_unauthenticated": "davidkh",
    },
}

CANONICAL_JSON_CONTRACT = (
    "UTF-8 json.dumps(value, ensure_ascii=False, allow_nan=False, "
    "sort_keys=True, separators=(',', ':'))"
)
COLLECTION_HASH_CONTRACT = (
    "sha256(concat(ASCII(base10 source_index) || NUL || "
    "ASCII(canonical_boundary_sha256) || LF)) in declared order"
)
SELECTION_BASIS = (
    "fixed greedy max-marginal-hypervolume indices derived from the scalar-only "
    "in-image audit; not a global K-subset optimality claim"
)


class MaterializationError(RuntimeError):
    """A fail-closed reference materialization error."""


class ReferenceBundle(NamedTuple):
    """Verified decoded values held in memory only."""

    p2_boundary: dict
    p3_boundaries: tuple[dict, ...]
    selected_p3_boundaries: tuple[dict, ...]
    report: dict


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _fail(message: str) -> MaterializationError:
    return MaterializationError(message)


def _expect_dict(value, where: str) -> dict:
    if not isinstance(value, dict):
        raise _fail(f"{where}: expected object, got {type(value).__name__}")
    return value


def _expect_exact_keys(value: dict, expected: set[str], where: str) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise _fail(f"{where}: key mismatch (missing={missing}, extra={extra})")


def _expect_sha256(value, where: str) -> str:
    if not isinstance(value, str) or SHA256_RE.fullmatch(value) is None:
        raise _fail(f"{where}: expected lowercase 64-hex SHA-256")
    return value


def _strict_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise _fail(f"JSON contains duplicate object key {key!r}")
        result[key] = value
    return result


def _strict_constant(token: str):
    raise _fail(f"JSON contains forbidden non-finite token {token!r}")


def _strict_float(token: str) -> float:
    try:
        value = float(token)
    except (ValueError, OverflowError) as exc:
        raise _fail(f"JSON contains invalid float token {token!r}") from exc
    if not math.isfinite(value):
        raise _fail(f"JSON float token is non-finite: {token!r}")
    return value


def strict_json_loads(value: bytes | str, where: str):
    """Decode UTF-8/JSON while rejecting duplicates and every nonfinite form."""
    if isinstance(value, bytes):
        try:
            text = value.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _fail(f"{where}: response is not strict UTF-8: {exc}") from exc
    elif isinstance(value, str):
        text = value
    else:
        raise _fail(f"{where}: expected bytes or string")
    try:
        return json.loads(
            text,
            object_pairs_hook=_strict_pairs,
            parse_constant=_strict_constant,
            parse_float=_strict_float,
        )
    except MaterializationError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise _fail(f"{where}: invalid strict JSON: {exc}") from exc


def canonical_json_bytes(value) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise _fail(f"value cannot be canonically serialized: {exc}") from exc


def boundary_digest(boundary: dict) -> str:
    return _sha256(canonical_json_bytes(boundary))


def collection_digest(indexed_boundaries) -> str:
    framed = bytearray()
    for index, boundary in indexed_boundaries:
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise _fail(f"collection index is invalid: {index!r}")
        framed.extend(str(index).encode("ascii"))
        framed.append(0)
        framed.extend(boundary_digest(boundary).encode("ascii"))
        framed.append(10)
    return _sha256(bytes(framed))


def _validate_path(value, where: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 512:
        raise _fail(f"{where}: invalid source path")
    pure = PurePosixPath(value)
    if pure.is_absolute() or any(part in ("", ".", "..") for part in pure.parts):
        raise _fail(f"{where}: source path must be normalized and relative")
    if "\\" in value or not value.endswith("_results.json"):
        raise _fail(f"{where}: source path is not an expected result JSON path")
    return value


def load_manifest(path: Path | str = DEFAULT_MANIFEST) -> dict:
    path = Path(path)
    try:
        size = path.stat().st_size
        if size > MAX_MANIFEST_BYTES:
            raise _fail(f"{path}: manifest exceeds {MAX_MANIFEST_BYTES} bytes")
        raw = path.read_bytes()
    except MaterializationError:
        raise
    except OSError as exc:
        raise _fail(f"cannot read manifest {path}: {exc}") from exc
    manifest = _expect_dict(strict_json_loads(raw, str(path)), "manifest")
    _expect_exact_keys(
        manifest,
        {"schema_version", "source", "rows", "selection", "output", "hash_contract"},
        "manifest",
    )
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise _fail(f"manifest: unsupported schema_version {manifest['schema_version']!r}")

    source = _expect_dict(manifest["source"], "manifest.source")
    _expect_exact_keys(
        source,
        {
            "origin", "dataset_id", "revision", "license_state",
            "license_audit_summary", "attribution_scope",
        },
        "manifest.source",
    )
    if source["origin"] != HF_ORIGIN or source["dataset_id"] != DATASET_ID:
        raise _fail("manifest.source: origin/dataset is not the fixed public source")
    revision = source["revision"]
    if not isinstance(revision, str) or REVISION_RE.fullmatch(revision) is None:
        raise _fail("manifest.source.revision: expected an exact lowercase 40-hex revision")
    if revision != EXPECTED_REVISION:
        raise _fail(f"manifest.source.revision: unexpected revision {revision}")
    if source["license_state"] != LICENSE_STATE:
        raise _fail("manifest.source.license_state: redistribution status was weakened")
    if source["license_audit_summary"] != LICENSE_AUDIT_SUMMARY:
        raise _fail("manifest.source.license_audit_summary: mismatch")
    if source["attribution_scope"] != "observed_unauthenticated_leaderboard_label_only":
        raise _fail("manifest.source.attribution_scope: unsupported identity claim")

    rows = _expect_dict(manifest["rows"], "manifest.rows")
    _expect_exact_keys(rows, set(EXPECTED_ROWS), "manifest.rows")
    for role, fixed in EXPECTED_ROWS.items():
        where = f"manifest.rows.{role}"
        row = _expect_dict(rows[role], where)
        row_keys = {
            "path", "size_bytes", "raw_sha256",
            "decoded_row_canonical_sha256", "boundary_json_utf8_sha256",
            "boundary_count", "canonical_collection_sha256",
            "observed_identity",
        }
        if role == "p2":
            row_keys.add("canonical_boundary_sha256")
        _expect_exact_keys(row, row_keys, where)
        path_value = _validate_path(row["path"], f"{where}.path")
        if path_value != fixed["path"]:
            raise _fail(f"{where}.path: unexpected immutable row path")
        size_bytes = row["size_bytes"]
        if (
            not isinstance(size_bytes, int) or isinstance(size_bytes, bool)
            or not (1 <= size_bytes <= MAX_REMOTE_BYTES)
        ):
            raise _fail(f"{where}.size_bytes: out of bounds")
        for field in (
            "raw_sha256", "decoded_row_canonical_sha256",
            "boundary_json_utf8_sha256", "canonical_collection_sha256",
        ):
            _expect_sha256(row[field], f"{where}.{field}")
        if role == "p2":
            _expect_sha256(
                row["canonical_boundary_sha256"],
                f"{where}.canonical_boundary_sha256",
            )
        if row["boundary_count"] != fixed["boundary_count"]:
            raise _fail(f"{where}.boundary_count: expected {fixed['boundary_count']}")
        identity = _expect_dict(row["observed_identity"], f"{where}.observed_identity")
        _expect_exact_keys(
            identity,
            {
                "result_filename", "problem_type", "submission_time",
                "evaluated", "user_label_observed_unauthenticated",
            },
            f"{where}.observed_identity",
        )
        if identity["result_filename"] != path_value:
            raise _fail(f"{where}.observed_identity.result_filename: path mismatch")
        if identity["problem_type"] != fixed["problem_type"]:
            raise _fail(f"{where}.observed_identity.problem_type: mismatch")
        if identity["evaluated"] is not True:
            raise _fail(f"{where}.observed_identity.evaluated: must be true")
        if identity["submission_time"] != fixed["submission_time"]:
            raise _fail(f"{where}.observed_identity.submission_time: mismatch")
        if (
            identity["user_label_observed_unauthenticated"]
            != fixed["user_label_observed_unauthenticated"]
        ):
            raise _fail(f"{where}: unexpected observed unauthenticated user label")

    selection = _expect_dict(manifest["selection"], "manifest.selection")
    _expect_exact_keys(
        selection,
        {
            "k", "source_boundary_count", "records",
            "canonical_collection_sha256", "selection_basis",
        },
        "manifest.selection",
    )
    if selection["k"] != K or selection["source_boundary_count"] != P3_COUNT:
        raise _fail("manifest.selection: K/source count mismatch")
    records = selection["records"]
    if not isinstance(records, list) or len(records) != K:
        raise _fail(f"manifest.selection.records: expected exactly {K} entries")
    indices = []
    for position, record_value in enumerate(records):
        where = f"manifest.selection.records[{position}]"
        record = _expect_dict(record_value, where)
        _expect_exact_keys(record, {"source_index", "canonical_boundary_sha256"}, where)
        index = record["source_index"]
        if (
            not isinstance(index, int) or isinstance(index, bool)
            or not (0 <= index < P3_COUNT)
        ):
            raise _fail(f"{where}.source_index: invalid")
        indices.append(index)
        _expect_sha256(record["canonical_boundary_sha256"], f"{where}.canonical_boundary_sha256")
    if tuple(indices) != EXPECTED_SELECTION_INDICES:
        raise _fail("manifest.selection.records: fixed K=32 index order mismatch")
    if len(set(indices)) != K:
        raise _fail("manifest.selection.records: duplicate source index")
    _expect_sha256(
        selection["canonical_collection_sha256"],
        "manifest.selection.canonical_collection_sha256",
    )
    if selection["selection_basis"] != SELECTION_BASIS:
        raise _fail("manifest.selection.selection_basis: mismatch")

    output = _expect_dict(manifest["output"], "manifest.output")
    _expect_exact_keys(
        output,
        {
            "p2_count", "p3_count", "canonical_submission_size_bytes",
            "canonical_submission_sha256", "serialization",
        },
        "manifest.output",
    )
    if output["p2_count"] != P2_COUNT or output["p3_count"] != K:
        raise _fail("manifest.output: boundary count mismatch")
    if (
        not isinstance(output["canonical_submission_size_bytes"], int)
        or isinstance(output["canonical_submission_size_bytes"], bool)
        or output["canonical_submission_size_bytes"] <= 0
    ):
        raise _fail("manifest.output.canonical_submission_size_bytes: invalid")
    _expect_sha256(
        output["canonical_submission_sha256"],
        "manifest.output.canonical_submission_sha256",
    )
    if output["serialization"] != "fixed interface.py::canonical_submission_bytes":
        raise _fail("manifest.output.serialization: unsupported serializer")

    contract = _expect_dict(manifest["hash_contract"], "manifest.hash_contract")
    _expect_exact_keys(contract, {"canonical_json", "collection"}, "manifest.hash_contract")
    if contract["canonical_json"] != CANONICAL_JSON_CONTRACT:
        raise _fail("manifest.hash_contract.canonical_json: contract mismatch")
    if contract["collection"] != COLLECTION_HASH_CONTRACT:
        raise _fail("manifest.hash_contract.collection: contract mismatch")
    return manifest


def source_url(manifest: dict, row: dict) -> str:
    dataset = urllib.parse.quote(manifest["source"]["dataset_id"], safe="/")
    revision = manifest["source"]["revision"]
    path = urllib.parse.quote(row["path"], safe="/")
    url = f"{HF_ORIGIN}/datasets/{dataset}/resolve/{revision}/{path}?download=true"
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc != "huggingface.co":
        raise _fail("constructed request origin is not fixed huggingface.co HTTPS")
    return url


class _HTTPSOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject a redirect downgrade before urllib sends the next request."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlsplit(newurl)
        if parsed.scheme != "https":
            raise _fail(f"refusing redirect to non-HTTPS URL: {newurl!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_https_bytes(
    url: str,
    expected_size: int,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    attempts: int = DEFAULT_ATTEMPTS,
) -> bytes:
    """Bounded verified-TLS fetch; redirects may use an HTTPS HF CDN."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc != "huggingface.co":
        raise _fail("request must start at fixed huggingface.co HTTPS origin")
    if (
        not isinstance(expected_size, int) or isinstance(expected_size, bool)
        or not (1 <= expected_size <= MAX_REMOTE_BYTES)
    ):
        raise _fail("expected response size is out of bounds")
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool):
        raise _fail("timeout must be numeric")
    timeout = float(timeout)
    if not math.isfinite(timeout) or not (0.0 < timeout <= MAX_TIMEOUT_SEC):
        raise _fail(f"timeout must be in (0, {MAX_TIMEOUT_SEC}]")
    if not isinstance(attempts, int) or isinstance(attempts, bool) or not (1 <= attempts <= 5):
        raise _fail("attempts must be an integer in [1, 5]")

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "climb-bench-constellaration-reference/1.0",
            "Accept": "application/json",
            "Accept-Encoding": "identity",
        },
        method="GET",
    )
    context = ssl.create_default_context()
    opener = urllib.request.build_opener(
        _HTTPSOnlyRedirectHandler(),
        urllib.request.HTTPSHandler(context=context),
    )
    last_error = None
    for attempt in range(attempts):
        try:
            with opener.open(request, timeout=timeout) as response:
                final = urllib.parse.urlsplit(response.geturl())
                if final.scheme != "https":
                    raise _fail(f"redirect ended on non-HTTPS URL: {response.geturl()!r}")
                status = getattr(response, "status", 200)
                if status != 200:
                    raise _fail(f"unexpected HTTP status {status}")
                encoding = response.headers.get("Content-Encoding")
                if encoding and encoding.lower() != "identity":
                    raise _fail(f"unexpected Content-Encoding {encoding!r}")
                length = response.headers.get("Content-Length")
                if length is not None:
                    try:
                        declared = int(length)
                    except ValueError as exc:
                        raise _fail(f"invalid Content-Length {length!r}") from exc
                    if declared > expected_size:
                        raise _fail(
                            f"response Content-Length {declared} exceeds expected {expected_size}"
                        )
                raw = response.read(expected_size + 1)
                if len(raw) != expected_size:
                    raise _fail(
                        f"downloaded {len(raw)} bytes, expected exactly {expected_size}"
                    )
                return raw
        except MaterializationError:
            raise
        except urllib.error.HTTPError as exc:
            # Authentication/not-found/client-policy errors are deterministic.
            # Retry only rate limits and server-side transient statuses.
            if exc.code != 429 and not (500 <= exc.code <= 599):
                raise _fail(f"non-retryable HTTP {exc.code} for immutable source") from exc
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(2**attempt)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(2**attempt)
    raise _fail(f"HTTPS fetch failed after {attempts} attempts: {last_error}")


Fetch = Callable[[str, int, float], bytes]


def _decode_boundaries(raw: bytes, role: str, row_spec: dict) -> tuple[dict, list[dict], dict]:
    where = f"remote {role} row"
    if _sha256(raw) != row_spec["raw_sha256"]:
        raise _fail(f"{where}: raw SHA-256 mismatch")
    row = _expect_dict(strict_json_loads(raw, where), where)
    if _sha256(canonical_json_bytes(row)) != row_spec["decoded_row_canonical_sha256"]:
        raise _fail(f"{where}: decoded canonical row SHA-256 mismatch")

    identity = row_spec["observed_identity"]
    checks = {
        "result_filename": identity["result_filename"],
        "problem_type": identity["problem_type"],
        "submission_time": identity["submission_time"],
        "evaluated": True,
        "user": identity["user_label_observed_unauthenticated"],
    }
    for field, expected in checks.items():
        if row.get(field) != expected:
            raise _fail(
                f"{where}: observed {field}={row.get(field)!r}, expected {expected!r}"
            )

    encoded = row.get("boundary_json")
    if not isinstance(encoded, str):
        raise _fail(f"{where}.boundary_json: expected a JSON string")
    encoded_sha = _sha256(encoded.encode("utf-8"))
    if encoded_sha != row_spec["boundary_json_utf8_sha256"]:
        raise _fail(f"{where}.boundary_json: decoded UTF-8 SHA-256 mismatch")
    decoded = strict_json_loads(encoded, f"{where}.boundary_json")
    if role == "p2":
        if not isinstance(decoded, dict):
            raise _fail(f"{where}.boundary_json: P2 root must be one boundary object")
        items = [decoded]
    elif role == "p3":
        if not isinstance(decoded, list):
            raise _fail(f"{where}.boundary_json: P3 root must be a boundary list")
        items = decoded
    else:  # internal misuse must also fail closed
        raise _fail(f"unknown row role {role!r}")
    boundaries = []
    for index, item in enumerate(items):
        if isinstance(item, str):
            item = strict_json_loads(item, f"{where}.boundary_json[{index}]")
        if not isinstance(item, dict):
            raise _fail(f"{where}.boundary_json[{index}]: expected boundary object")
        boundaries.append(item)
    if len(boundaries) != row_spec["boundary_count"]:
        raise _fail(
            f"{where}: decoded {len(boundaries)} boundaries, "
            f"expected {row_spec['boundary_count']}"
        )
    collection_sha = collection_digest(enumerate(boundaries))
    if collection_sha != row_spec["canonical_collection_sha256"]:
        raise _fail(f"{where}: canonical full-collection SHA-256 mismatch")
    if role == "p2" and boundary_digest(boundaries[0]) != row_spec["canonical_boundary_sha256"]:
        raise _fail(f"{where}: canonical boundary SHA-256 mismatch")
    report = {
        "path": row_spec["path"],
        "size_bytes": len(raw),
        "raw_sha256": _sha256(raw),
        "decoded_row_canonical_sha256": _sha256(canonical_json_bytes(row)),
        "boundary_json_utf8_sha256": encoded_sha,
        "boundary_count": len(boundaries),
        "canonical_collection_sha256": collection_sha,
    }
    if role == "p2":
        report["canonical_boundary_sha256"] = boundary_digest(boundaries[0])
    return row, boundaries, report


def load_remote_reference(
    manifest_path: Path | str = DEFAULT_MANIFEST,
    *,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    fetch: Fetch | None = None,
) -> ReferenceBundle:
    """Fetch and verify both rows; retain decoded boundaries in memory only."""
    manifest = load_manifest(manifest_path)
    fetcher = fetch or fetch_https_bytes
    decoded = {}
    row_reports = {}
    for role in ("p2", "p3"):
        spec = manifest["rows"][role]
        url = source_url(manifest, spec)
        try:
            raw = fetcher(url, spec["size_bytes"], timeout)
        except MaterializationError:
            raise
        except Exception as exc:
            raise _fail(f"remote {role} row: fetch implementation failed: {exc}") from exc
        if not isinstance(raw, bytes):
            raise _fail(f"remote {role} row: fetch returned non-bytes")
        _row, boundaries, report = _decode_boundaries(raw, role, spec)
        decoded[role] = boundaries
        row_reports[role] = report

    records = manifest["selection"]["records"]
    selected = []
    for position, record in enumerate(records):
        index = record["source_index"]
        boundary = decoded["p3"][index]
        actual = boundary_digest(boundary)
        if actual != record["canonical_boundary_sha256"]:
            raise _fail(
                f"selection[{position}] source index {index}: canonical boundary hash mismatch"
            )
        selected.append(boundary)
    selected_root = collection_digest(
        (record["source_index"], boundary)
        for record, boundary in zip(records, selected)
    )
    if selected_root != manifest["selection"]["canonical_collection_sha256"]:
        raise _fail("selection: canonical ordered-collection SHA-256 mismatch")

    p2_boundary = decoded["p2"][0]
    report = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": DATASET_ID,
        "revision": manifest["source"]["revision"],
        "license_state": manifest["source"]["license_state"],
        "rows": row_reports,
        "selection": {
            "k": K,
            "source_indices": list(EXPECTED_SELECTION_INDICES),
            "canonical_collection_sha256": selected_root,
        },
    }
    return ReferenceBundle(
        p2_boundary=p2_boundary,
        p3_boundaries=tuple(decoded["p3"]),
        selected_p3_boundaries=tuple(selected),
        report=report,
    )


def _load_interface(path: Path):
    try:
        spec = importlib.util.spec_from_file_location(
            "_task_public_reference_fixed_interface", path
        )
        if spec is None or spec.loader is None:
            raise _fail(f"cannot create import spec for fixed interface {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except MaterializationError:
        raise
    except Exception as exc:
        raise _fail(f"cannot load fixed interface {path}: {exc}") from exc
    if not callable(getattr(module, "canonical_submission_bytes", None)):
        raise _fail(f"{path}: canonical_submission_bytes is missing")
    return module


def canonical_submission(bundle: ReferenceBundle, manifest: dict, interface_path: Path) -> bytes:
    interface = _load_interface(interface_path)
    value = {
        "p2_boundary": bundle.p2_boundary,
        "p3_boundaries": list(bundle.selected_p3_boundaries),
    }
    try:
        raw = interface.canonical_submission_bytes(value)
    except Exception as exc:
        raise _fail(f"fixed interface rejected reference submission: {exc}") from exc
    if not isinstance(raw, bytes):
        raise _fail("fixed interface canonical_submission_bytes returned non-bytes")
    expected = manifest["output"]
    if len(raw) != expected["canonical_submission_size_bytes"]:
        raise _fail(
            f"canonical submission size {len(raw)} != "
            f"{expected['canonical_submission_size_bytes']}"
        )
    actual_sha = _sha256(raw)
    if actual_sha != expected["canonical_submission_sha256"]:
        raise _fail("canonical submission SHA-256 mismatch")
    return raw


def atomic_write(path: Path, value: bytes) -> None:
    try:
        if not path.parent.is_dir():
            raise _fail(f"output directory must already exist: {path.parent}")
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                handle.write(value)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o644)
            os.replace(temporary, path)
            temporary = None
            flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            directory_fd = os.open(path.parent, flags)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            if temporary is not None:
                try:
                    temporary.unlink()
                except FileNotFoundError:
                    pass
    except MaterializationError:
        raise
    except OSError as exc:
        raise _fail(f"cannot atomically write {path}: {exc}") from exc


def materialize(
    manifest_path: Path,
    interface_path: Path,
    output_path: Path | None,
    *,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    fetch: Fetch | None = None,
) -> dict:
    manifest = load_manifest(manifest_path)
    bundle = load_remote_reference(manifest_path, timeout=timeout, fetch=fetch)
    artifact = canonical_submission(bundle, manifest, interface_path)
    if output_path is not None:
        atomic_write(output_path, artifact)
    report = dict(bundle.report)
    report["output"] = {
        "written": output_path is not None,
        "path": str(output_path) if output_path is not None else None,
        "size_bytes": len(artifact),
        "sha256": _sha256(artifact),
        "p2_count": P2_COUNT,
        "p3_count": K,
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--app-dir", type=Path, default=DEFAULT_APP_DIR)
    parser.add_argument(
        "--interface",
        type=Path,
        help="fixed interface path (default: <app-dir>/interface.py)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="artifact path (default: <app-dir>/submission.json)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="perform the complete live fetch/hash/interface replay without writing",
    )
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    args = parser.parse_args(argv)

    interface = args.interface or args.app_dir / "interface.py"
    output = None if args.verify_only else (args.output or args.app_dir / "submission.json")
    try:
        report = materialize(
            args.manifest,
            interface,
            output,
            timeout=args.timeout,
        )
    except MaterializationError as exc:
        print(f"materialize_reference: FAIL: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # defensive: every unexpected path still fails nonzero
        print(f"materialize_reference: FAIL: unexpected error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

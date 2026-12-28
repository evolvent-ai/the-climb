#!/usr/bin/env python3
"""Build a reproducible signature record for one measured ladder rung.


This is the convention behind the ``signature_sha256`` in every
``tests/ladder/l*/meta.yaml``. It ships next to the metas so a reviewer can
re-derive a signature from the shipped tree rather than take it on trust: the
digest binds the rung's tier, its measured value, the exact bytes of its source
under ``solution/L*``, the hidden reference digest, the ordered seed-label
family it was measured over, and the named clear protocol it was signed under.
Change any of those and the signature changes.

Nothing at scoring time imports this — ``verify.py`` reads the signed values and
only checks that a signature is present. It is here as the artifact of record.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path


_SHA256 = re.compile(r"[0-9a-f]{64}")


def _load_contract():
    path = Path(__file__).with_name("contract.py")
    spec = importlib.util.spec_from_file_location("task_ladder_contract", path)
    module = importlib.util.module_from_spec(spec)
    if spec.loader is None:  # pragma: no cover - importlib contract
        raise ImportError(f"could not load ladder contract from {path}")
    spec.loader.exec_module(module)
    return module


contract = _load_contract()


def source_sha256(source_dir):
    """Hash the exact staged Python source using the scorer-run convention."""
    digest = hashlib.sha256()
    paths = sorted(Path(source_dir).glob("*.py"), key=lambda item: item.name)
    if not paths:
        raise ValueError("rung source has no Python files")
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def labels_sha256(labels):
    """Bind an ordered, unique, non-empty seed-label protocol."""
    labels = [str(label) for label in labels]
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("signing labels must be non-empty and unique")
    payload = "".join(label + "\n" for label in labels).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_record(*, tier, value, sd, score_labels, clear_quantile,
                 clear_target, source_dir, reference_sha256, labels,
                 protocol):
    """Return the canonical fields whose digest signs a measured score."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("signed score must be finite")
    sd = float(sd)
    score_labels = int(score_labels)
    clear_quantile = float(clear_quantile)
    clear_target = float(clear_target)
    protocol = str(protocol)
    labels = [str(label) for label in labels]
    contract.validate_score(
        {
            "value": value,
            "clear_target": clear_target,
            "measured": {"sd": sd, "n_seeds": len(labels)},
            "score_labels": score_labels,
            "clear_quantile": clear_quantile,
            "clear_protocol": protocol,
        },
        score_labels=score_labels,
        clear_quantile=clear_quantile,
        clear_protocol=protocol,
    )
    reference_sha256 = str(reference_sha256)
    if _SHA256.fullmatch(reference_sha256) is None:
        raise ValueError("reference_sha256 must be a lowercase SHA-256 digest")
    record = {
        # v4 = fifty-panel-v2-q95-clear, whose target carries the signing
        # label count. The version moves with the protocol so a v3
        # (fifty-panel-v1) or v2 (six-panel q90) signature can never be
        # mistaken for a current one.
        "signature_version": 4,
        "tier": str(tier),
        "value": value,
        "sd": sd,
        "score_labels": score_labels,
        "clear_quantile": clear_quantile,
        "clear_target": clear_target,
        "source_sha256": source_sha256(source_dir),
        "reference_sha256": reference_sha256,
        "n_seeds": len(labels),
        "labels_sha256": labels_sha256(labels),
        "protocol": protocol,
    }
    canonical = json.dumps(
        record, sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False,
    ).encode("utf-8")
    return {**record, "signature_sha256": hashlib.sha256(canonical).hexdigest()}

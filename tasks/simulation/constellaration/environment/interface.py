#!/usr/bin/env python3
"""Fixed executable interface for ConStellaration submissions.

The canonical candidate artifact is exactly ``/app/submission.json``:

    {"p2_boundary": BOUNDARY_OR_NULL, "p3_boundaries": [BOUNDARY, ...]}

where the P3 list contains at most 32 boundaries.  This module is the fixed
entry point for scoring.  loop-test and the final verifier restore the original
bytes of this file, then execute:

    python /app/interface.py --run

which loads ``/app/config.yaml``, imports ``solve()`` from the editable
``/app/solve.py``, strictly normalizes the returned document, and atomically
writes the canonical ``/app/submission.json``.  It does not score physics.
The root-owned copy under ``tests/_handout`` is loaded by the grader to
reapply this structural contract before the pinned grader venv independently
recomputes feasibility, objectives, hypervolume, and final score.

For a free local schema check and canonicalized preview, run:

    python /app/interface.py /app/submission.json
    python /app/interface.py /app/submission.json --output /tmp/normalized.json

Editing this helper cannot change grading; the grader restores it first.
Validation is all-or-nothing: any malformed boundary, or a P3 list longer than
32, invalidates the complete submission.  Per-boundary geometry or physics
failures happen later: P2 then scores zero, while failed P3 boundaries are
dropped from the feasible set.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile

APP_DIR = os.path.dirname(os.path.abspath(__file__))
CANONICAL_ARTIFACT = "submission.json"
CONFIG_PATH = os.path.join(APP_DIR, "config.yaml")
MAX_CONFIG_BYTES = 200_000
MAX_P3_BOUNDARIES = 32
NFP_MIN, NFP_MAX = 1, 8
MAX_POLOIDAL_MODE_ROWS = 64
MAX_TOROIDAL_MODE_COLUMNS = 129
# A maximally sized conforming document (one P2 plus 32 P3 boundaries) is well
# below this cap.
# The task-local capture step enforces it before and during its fd read.
MAX_SUBMISSION_BYTES = 32 * 1024 * 1024
# Compatibility name used by the grader; both names describe the input JSON.
MAX_NORMALIZED_SUBMISSION_BYTES = MAX_SUBMISSION_BYTES

BOUNDARY_KEYS = (
    "r_cos",
    "z_sin",
    "r_sin",
    "z_cos",
    "n_field_periods",
    "is_stellarator_symmetric",
)


class ValidationError(ValueError):
    """The JSON artifact failed the public structural contract."""


def _as_finite_float(value, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{where}: element {value!r} is not a number")
    value = float(value)
    if not math.isfinite(value):
        raise ValidationError(f"{where}: element {value!r} is not finite")
    return value


def _normalize_matrix(value, where: str) -> list[list[float]]:
    if not isinstance(value, list) or not value:
        raise ValidationError(f"{where}: must be a non-empty 2-D array (list of rows)")
    if len(value) > MAX_POLOIDAL_MODE_ROWS:
        raise ValidationError(
            f"{where}: has {len(value)} rows; the public cap is "
            f"{MAX_POLOIDAL_MODE_ROWS}"
        )

    rows: list[list[float]] = []
    width: int | None = None
    for i, row in enumerate(value):
        if not isinstance(row, list) or not row:
            raise ValidationError(f"{where}: row {i} must be a non-empty list")
        if len(row) > MAX_TOROIDAL_MODE_COLUMNS:
            raise ValidationError(
                f"{where}: row {i} has {len(row)} columns; the public cap is "
                f"{MAX_TOROIDAL_MODE_COLUMNS}"
            )
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValidationError(
                f"{where}: row {i} has {len(row)} columns, expected {width} "
                "(not rectangular)"
            )
        rows.append([_as_finite_float(x, f"{where}[{i}]") for x in row])
    return rows


def normalize_boundary(boundary, where: str) -> dict:
    """Validate and canonicalize one SurfaceRZFourier boundary dictionary."""
    if not isinstance(boundary, dict):
        raise ValidationError(
            f"{where}: boundary must be a dict, got {type(boundary).__name__}"
        )
    if boundary.get("is_stellarator_symmetric") is not True:
        raise ValidationError(f"{where}: is_stellarator_symmetric must be true")

    nfp = boundary.get("n_field_periods")
    if isinstance(nfp, bool) or not isinstance(nfp, int):
        raise ValidationError(f"{where}: n_field_periods must be an int")
    if not (NFP_MIN <= nfp <= NFP_MAX):
        raise ValidationError(
            f"{where}: n_field_periods {nfp} outside [{NFP_MIN}, {NFP_MAX}]"
        )

    r_cos = _normalize_matrix(boundary.get("r_cos"), f"{where}.r_cos")
    z_sin = _normalize_matrix(boundary.get("z_sin"), f"{where}.z_sin")
    r_shape = (len(r_cos), len(r_cos[0]))
    z_shape = (len(z_sin), len(z_sin[0]))
    if z_shape != r_shape:
        raise ValidationError(
            f"{where}: z_sin shape {z_shape} must match r_cos shape {r_shape}"
        )
    if r_shape[1] % 2 == 0:
        raise ValidationError(
            f"{where}: r_cos/z_sin must have an odd number of columns for "
            "toroidal modes [-N, ..., 0, ..., N]"
        )

    for key in ("r_sin", "z_cos"):
        if boundary.get(key) is not None:
            raise ValidationError(
                f"{where}.{key}: must be null when is_stellarator_symmetric is true"
            )

    ntor = (r_shape[1] - 1) // 2
    if any(value != 0.0 for value in r_cos[0][:ntor]):
        raise ValidationError(f"{where}.r_cos: m=0 coefficients with n<0 must be 0")
    if any(value != 0.0 for value in z_sin[0][: ntor + 1]):
        raise ValidationError(f"{where}.z_sin: m=0 coefficients with n<=0 must be 0")

    return {
        "r_cos": r_cos,
        "z_sin": z_sin,
        "r_sin": None,
        "z_cos": None,
        "n_field_periods": nfp,
        "is_stellarator_symmetric": True,
    }


def normalize_submission_values(p2_raw, p3_raw) -> dict:
    """Normalize the two public top-level values, all-or-nothing."""
    if not isinstance(p3_raw, list):
        raise ValidationError(
            f"p3_boundaries must be a list, got {type(p3_raw).__name__}"
        )
    if len(p3_raw) > MAX_P3_BOUNDARIES:
        raise ValidationError(
            f"p3_boundaries contains {len(p3_raw)} boundaries; the cap is "
            f"{MAX_P3_BOUNDARIES} and exceeding it invalidates the submission"
        )
    p2_boundary = (
        None if p2_raw is None else normalize_boundary(p2_raw, "p2_boundary")
    )
    p3_boundaries = [
        normalize_boundary(boundary, f"p3_boundaries[{i}]")
        for i, boundary in enumerate(p3_raw)
    ]
    return {"p2_boundary": p2_boundary, "p3_boundaries": p3_boundaries}


def normalize_submission(value) -> dict:
    """Normalize one decoded canonical artifact, ignoring extra report fields."""
    if not isinstance(value, dict):
        raise ValidationError(
            f"submission.json must be an object, got {type(value).__name__}"
        )
    missing = [key for key in ("p2_boundary", "p3_boundaries") if key not in value]
    if missing:
        raise ValidationError(
            "submission.json is missing required key(s): " + ", ".join(missing)
        )
    return normalize_submission_values(
        value["p2_boundary"], value["p3_boundaries"]
    )


def _reject_duplicate_object_pairs(pairs) -> dict:
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValidationError(f"duplicate JSON object key: {key!r}")
        value[key] = item
    return value


def _reject_json_constant(token: str):
    raise ValidationError(f"non-finite JSON constant is forbidden: {token}")


def decode_submission_json(raw: bytes | str):
    """Strictly decode JSON: no duplicate object keys or NaN/Infinity tokens."""
    return json.loads(
        raw,
        object_pairs_hook=_reject_duplicate_object_pairs,
        parse_constant=_reject_json_constant,
    )


def canonical_submission_bytes(value) -> bytes:
    """Normalize and deterministically serialize one submission with a newline."""
    normalized = normalize_submission(value)
    text = json.dumps(
        normalized,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    return (text + "\n").encode("utf-8")


def load_and_normalize(path: str) -> dict:
    """Boundedly load a local JSON file and return its canonical form."""
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        raise ValidationError(f"cannot stat {path}: {exc}") from exc
    if size > MAX_SUBMISSION_BYTES:
        raise ValidationError(
            f"{path} exceeds the {MAX_SUBMISSION_BYTES}-byte public cap"
        )
    try:
        with open(path, "rb") as handle:
            raw = handle.read(MAX_SUBMISSION_BYTES + 1)
        if len(raw) > MAX_SUBMISSION_BYTES:
            raise ValidationError(
                f"{path} exceeds the {MAX_SUBMISSION_BYTES}-byte public cap"
            )
        return normalize_submission(decode_submission_json(raw))
    except ValidationError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"cannot read valid JSON from {path}: {exc}") from exc


def load_config() -> dict:
    """Boundedly load /app/config.yaml as the mapping passed to solve()."""
    if not os.path.isfile(CONFIG_PATH):
        raise ValidationError(f"missing config file: {CONFIG_PATH}")
    if os.path.getsize(CONFIG_PATH) > MAX_CONFIG_BYTES:
        raise ValidationError(
            f"{CONFIG_PATH} exceeds the {MAX_CONFIG_BYTES}-byte cap"
        )
    # Deferred import: the validate CLI and the grader's constant loading stay
    # standard-library only.
    import yaml

    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValidationError(f"cannot read valid YAML from {CONFIG_PATH}: {exc}") from exc
    if not isinstance(config, dict):
        raise ValidationError(
            f"config.yaml must be a YAML mapping, got {type(config).__name__}"
        )
    return config


def _atomic_write(path: str, raw: bytes) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=".task_interface_", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            # Formal replays read this public input as an unprivileged uid.
            os.fchmod(handle.fileno(), 0o644)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def run(output: str | None = None) -> dict:
    """Execute the editable solution: config.yaml -> solve() -> canonical artifact."""
    config = load_config()
    if APP_DIR not in sys.path:
        sys.path.insert(0, APP_DIR)
    # Deferred so importing this module never executes candidate code; only
    # run() does.
    from solve import solve

    normalized = normalize_submission(solve(config))
    raw = canonical_submission_bytes(normalized)
    target = output or os.path.join(APP_DIR, CANONICAL_ARTIFACT)
    _atomic_write(target, raw)
    return normalized


def _write_json(value: dict, output: str | None) -> None:
    raw = canonical_submission_bytes(value)
    if output is None or output == "-":
        if hasattr(sys.stdout, "buffer"):
            sys.stdout.buffer.write(raw)
        else:  # StringIO-style test harnesses
            sys.stdout.write(raw.decode("utf-8"))
        return
    with open(output, "wb") as handle:
        handle.write(raw)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate and canonicalize a ConStellaration submission JSON."
    )
    parser.add_argument(
        "input",
        nargs="?",
        default=os.path.join(APP_DIR, CANONICAL_ARTIFACT),
        help="input JSON (default: submission.json beside this helper)",
    )
    parser.add_argument(
        "--output",
        help="write canonical JSON here (default: stdout; use '-' for stdout)",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="execute solve() from solve.py per config.yaml and write the "
        "canonical artifact (ignores the positional input)",
    )
    args = parser.parse_args(argv)
    try:
        if args.run:
            normalized = run(args.output)
        else:
            normalized = load_and_normalize(args.input)
            _write_json(normalized, args.output)
    except Exception as exc:  # fail closed, but never replace the input with zeros
        mode = "run failed" if args.run else "invalid submission"
        print(f"[interface] {mode}: {exc}", file=sys.stderr)
        return 2
    print(
        "[interface] valid: p2_boundary={p2}, p3_boundaries={count}".format(
            p2="present" if normalized["p2_boundary"] is not None else "null",
            count=len(normalized["p3_boundaries"]),
        ),
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

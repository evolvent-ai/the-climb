#!/usr/bin/env python3
"""Run reproducible fixed-panel or independent-root release calibration."""

from __future__ import annotations

import argparse
import hashlib
import json
import numbers
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
TESTS = Path(os.environ.get("TASK_CALIBRATION_TESTS_DIR", TASK / "tests")).resolve()
sys.path.insert(0, str(TESTS))

import hidden_generator  # noqa: E402
import final_panel  # noqa: E402
from pipeline import step_2_runner  # noqa: E402
from pipeline import step_3_scorer  # noqa: E402

TASK_NAME = "frontierstats-covariate-shift-cit-extension"
AUDIT_VERSION = "frontierstats-covariate-shift-cit-l2-audit-v4-independent-seeds"
AUDIT_FINGERPRINT_DOMAIN = (
    b"frontierstats-covariate-shift-cit-l2-audit-root-v4-independent-seeds\0"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    )
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        content = path.read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _load_audit_roots(path: Path) -> list[tuple[int, str, int]]:
    value = json.loads(path.read_text(encoding="ascii"))
    roots = value.get("roots") if isinstance(value, dict) else None
    if (
        value.get("schema_version") != 1
        or value.get("audit_version") != AUDIT_VERSION
        or not isinstance(roots, list)
        or len(roots) != 5
    ):
        raise ValueError("private audit-root artifact has the wrong schema")
    result = []
    for index, root in enumerate(roots):
        if not isinstance(root, str) or len(root) != 32:
            raise ValueError("private audit root must be 128-bit hex")
        raw = bytes.fromhex(root)
        fingerprint = hashlib.sha256(AUDIT_FINGERPRINT_DOMAIN + raw).hexdigest()
        result.append((index, fingerprint, int(root, 16)))
    if len({item[1] for item in result}) != len(result):
        raise ValueError("private audit roots are not unique")
    return result


def _app(candidate: Path) -> tempfile.TemporaryDirectory:
    temp = tempfile.TemporaryDirectory(prefix="frontierstats_cit_cal_")
    os.chmod(temp.name, 0o755)
    for source in (TESTS / "_handout").iterdir():
        if source.is_file():
            shutil.copy2(source, Path(temp.name) / source.name)
    shutil.copy2(candidate, Path(temp.name) / "candidate.py")
    return temp


def _trusted_reference_run(app_dir: str, records: list[dict], timeout_s: float) -> dict:
    """Run maintainer-owned references without entering the candidate jail."""
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="frontierstats_reference_") as scratch:
        request_path = Path(scratch) / "requests.jsonl"
        response_path = Path(scratch) / "responses.jsonl"
        with request_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(
                    json.dumps(
                        {
                            "instance": record["instance"],
                            "seed": int(record["candidate_seed"]),
                            "generator_seed": int(record["generator_seed"]),
                        },
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                )
        command = [
            sys.executable,
            str(Path(app_dir) / "interface.py"),
            "--input",
            str(request_path),
            "--output",
            str(response_path),
        ]
        child_env = dict(os.environ)
        child_env.update(
            {
                "HOME": "/tmp",
                "TMPDIR": "/tmp",
                "PYTHONPATH": app_dir,
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )
        try:
            completed = subprocess.run(
                command,
                cwd=app_dir,
                env=child_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=max(float(timeout_s), 0.1),
            )
            outputs = (
                step_2_runner._read_responses(response_path, len(records))
                if completed.returncode == 0
                else []
            )
            return {
                "status": "ok" if len(outputs) == len(records) else "error",
                "outputs": outputs,
                "elapsed_s": time.monotonic() - started,
                "stderr_tail": completed.stderr.decode("utf-8", "replace")[-1000:],
            }
        except subprocess.SubprocessError as exc:
            return {
                "status": "error",
                "outputs": [],
                "elapsed_s": time.monotonic() - started,
                "stderr_tail": type(exc).__name__,
            }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int)
    parser.add_argument("--null-reps", type=int)
    parser.add_argument("--alt-reps", type=int)
    parser.add_argument("--stress-reps", type=int)
    parser.add_argument("--seeds", default="1729,2718,31415,57721,65537")
    parser.add_argument("--timeout", type=float, default=5400.0)
    parser.add_argument("--methods", default="baseline,L1,L2,L3")
    parser.add_argument("--private-panel-file", type=Path)
    parser.add_argument("--private-audit-roots-file", type=Path)
    parser.add_argument("--audit-index", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--image-digest-sha256", default="")
    parser.add_argument("--coarse", action="store_true")
    args = parser.parse_args()
    seeds = tuple(int(value) for value in args.seeds.split(",") if value)
    if os.geteuid() != 0:
        os.environ.setdefault("TASK_UNSAFE_LOCAL_RUN", "1")
    rows = []
    candidates = {
        "baseline": TESTS / "_handout" / "candidate.py",
        "L1": TESTS / "_solution" / "L1" / "candidate.py",
        "L2": TESTS / "_solution" / "L2" / "candidate.py",
        "L3": TESTS / "_solution" / "L3" / "candidate.py",
    }
    requested = {value for value in args.methods.split(",") if value}
    candidates = {key: value for key, value in candidates.items() if key in requested}
    null_reps = (
        args.null_reps or args.reps or hidden_generator.FINAL_NULL_REPS_PER_STRATUM
    )
    alt_reps = args.alt_reps or args.reps or hidden_generator.FINAL_ALT_REPS_PER_STRATUM
    stress_reps = (
        args.stress_reps
        if args.stress_reps is not None
        else (
            0
            if args.reps is not None
            else hidden_generator.FINAL_STRESS_REPS_PER_STRATUM
        )
    )
    if (
        args.private_panel_file is not None
        and args.private_audit_roots_file is not None
    ):
        parser.error("fixed panel and private audit roots are mutually exclusive")
    suite_specs: list[tuple[str, object]] = []
    if args.private_panel_file is not None:
        panel = final_panel.load_release_panel(args.private_panel_file.resolve())
        suite_specs.append(("panel", panel))
    elif args.private_audit_roots_file is not None:
        audit_roots = _load_audit_roots(args.private_audit_roots_file.resolve())
        if args.audit_index is not None:
            if not 0 <= args.audit_index < len(audit_roots):
                parser.error("audit index is outside the frozen root set")
            audit_roots = [audit_roots[args.audit_index]]
        suite_specs.extend(("audit", item) for item in audit_roots)
    else:
        if args.audit_index is not None:
            parser.error("audit index requires --private-audit-roots-file")
        suite_specs.extend(("seed", seed) for seed in seeds)
    for kind, value in suite_specs:
        if kind == "panel":
            panel = value
            assert isinstance(panel, final_panel.ReleasePanel)
            identity = {
                "panel_version": panel.version,
                "panel_fingerprint_sha256": panel.fingerprint_sha256,
            }
            records = hidden_generator.final_suite(
                panel.block_seeds(), panel.derive_seed("ordering")
            )
        elif kind == "audit":
            index, fingerprint, seed = value
            identity = {
                "audit_version": AUDIT_VERSION,
                "audit_root_index": index,
                "audit_root_fingerprint_sha256": fingerprint,
            }
            records = hidden_generator.build_suite(
                seed, null_reps, alt_reps, stress_reps
            )
        else:
            seed = int(value)
            identity = {"seed": seed}
            records = hidden_generator.build_suite(
                seed, null_reps, alt_reps, stress_reps
            )
        row = dict(identity)
        for name, candidate in candidates.items():
            app = _app(candidate)
            try:
                run = _trusted_reference_run(app.name, records, args.timeout)
                score = step_3_scorer.score_suite(
                    records,
                    run["outputs"],
                    run["elapsed_s"],
                    strict=not args.coarse,
                )
                row[name] = {
                    key: float(value)
                    for key, value in score.items()
                    if isinstance(value, numbers.Real)
                }
                row[name]["elapsed_s"] = round(float(run["elapsed_s"]), 6)
                row[name]["run_ok"] = int(run.get("status") == "ok")
                row[name]["output_count"] = len(run.get("outputs", []))
                if run.get("status") != "ok":
                    row[name]["runner_error"] = str(run.get("stderr_tail", ""))
            finally:
                app.cleanup()
        rows.append(row)
    task_hashes = {
        "generator_revision_sha256": _sha256(TESTS / "hidden_generator.py"),
        "validity_reference_sha256": _sha256(TESTS / "validity_reference.json"),
        "handout_tree_sha256": _tree_sha256(TESTS / "_handout"),
        "scoring_tree_sha256": _tree_sha256(TESTS / "pipeline"),
        "final_panel_loader_sha256": _sha256(TESTS / "final_panel.py"),
        "ladder_spec_sha256": _sha256(TESTS / "ladder" / "spec.json"),
        "calibration_runner_sha256": _sha256(Path(__file__).resolve()),
        "baseline_source_sha256": _sha256(TESTS / "_handout" / "candidate.py"),
    }
    for rung in ("L1", "L2", "L3"):
        task_hashes[f"{rung.lower()}_source_sha256"] = _sha256(
            TESTS / "_solution" / rung / "candidate.py"
        )
    report = {
        "schema_version": 1,
        "task": TASK_NAME,
        "execution_protocol": "trusted_image_reference_calibration",
        "scoring_mode": "coarse_empirical" if args.coarse else "strict_reference",
        "image_digest_sha256": args.image_digest_sha256,
        **task_hashes,
        "rows": rows,
    }
    encoded = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()

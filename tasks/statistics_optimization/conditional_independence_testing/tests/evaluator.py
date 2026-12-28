"""Complete fixed-panel evaluation shared by feedback and final verification."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tarfile
import time

import final_panel
import hidden_generator
from evaluation_contract import (
    NUMERIC_ENVIRONMENT,
    protocol_binding,
    sha256,
    validate_contract,
)
from pipeline import step_1_submission as submission
from pipeline import step_2_runner as runner
from pipeline import step_3_scorer as scorer

TESTS = Path(__file__).resolve().parent


def canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def write_receipt(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    descriptor = os.open(
        temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600
    )
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(canonical(value) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def evaluate_candidate(
    app_dir: str,
    python_executable: str,
    *,
    panel: final_panel.ReleasePanel | None = None,
    receipt_path: Path | None = None,
    phase: str = "final",
) -> dict:
    """Evaluate one captured source on every case using the same jail and budget."""
    started = time.monotonic()
    spec = json.loads((TESTS / "ladder/spec.json").read_text())
    timeout = float(spec["time_limit_sec"])
    validate_contract(TESTS)
    os.environ.update(NUMERIC_ENVIRONMENT)
    if panel is None:
        panel = final_panel.load_release_panel(
            Path(
                os.environ.get(
                    "TASK_PRIVATE_PANEL_PATH",
                    TESTS / "private" / final_panel.PANEL_FILENAME,
                )
            )
        )
    block_seeds = panel.block_seeds(phase)
    ordering_seed = panel.ordering_seed(phase)
    receipt = {
        "status": "running",
        "phase": phase,
        "completed_cases": 0,
        "panel_fingerprint_sha256": panel.fingerprint_sha256,
        "protocol_sha256": protocol_binding(TESTS, spec)["sha256"],
        "resources": {
            "jail_workers": runner.MAX_JAIL_WORKERS,
            "cpus": spec["execution"]["cpus"],
            "numeric_environment": NUMERIC_ENVIRONMENT,
        },
    }
    if receipt_path is not None:
        write_receipt(
            receipt_path, receipt
        )  # Prove publication is possible before expensive work.
    records, outputs = [], []
    input_digest, output_digest = hashlib.sha256(), hashlib.sha256()
    try:
        with submission.capture_submission(app_dir, str(TESTS)) as captured:
            receipt["source_files"] = captured["files"]
            receipt["source_sha256"] = hashlib.sha256(
                canonical(captured["files"])
            ).hexdigest()
            if receipt_path is not None:
                archive = receipt_path.with_suffix(".source.tar.gz")
                with tarfile.open(archive, "w:gz") as handle:
                    for name in captured["files"]:
                        handle.add(
                            Path(captured["path"]) / name, arcname=name, recursive=False
                        )
                archive.chmod(0o600)
                receipt["source_archive_sha256"] = sha256(archive)
            for batch in hidden_generator.final_batches(block_seeds, ordering_seed):
                remaining = timeout - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError("complete evaluation exhausted its wall budget")
                run = runner.run_suite(
                    captured["path"], batch, remaining, python_executable
                )
                batch_outputs = run.get("outputs", [])
                if run.get("status") != "ok" or len(batch_outputs) != len(batch):
                    raise RuntimeError(
                        "candidate did not complete the panel: "
                        + run.get("stderr_tail", "")[-2000:]
                    )
                for record, output in zip(batch, batch_outputs, strict=True):
                    input_digest.update(canonical(record))
                    output_digest.update(canonical(output))
                    records.append(
                        {
                            "instance": {
                                "alpha": record["instance"]["alpha"],
                                "generator_budget": record["instance"][
                                    "generator_budget"
                                ],
                            },
                            "truth": record["truth"],
                        }
                    )
                    outputs.append(output)
                receipt.update(
                    completed_cases=len(outputs), wall_sec=time.monotonic() - started
                )
                if receipt_path is not None:
                    write_receipt(receipt_path, receipt)
        manifest = final_panel.public_audit_manifest(
            panel, records, sha256(TESTS / "hidden_generator.py"), phase=phase
        )
        score = scorer.score_suite(records, outputs, time.monotonic() - started)
        elapsed = time.monotonic() - started
        if elapsed > timeout:
            raise TimeoutError("complete evaluation exhausted its wall budget")
        receipt.update(
            status="complete",
            wall_sec=elapsed,
            score=score,
            manifest=manifest,
            run={"status": "ok", "elapsed_s": elapsed, "output_count": len(outputs)},
            input_sha256=input_digest.hexdigest(),
            output_sha256=output_digest.hexdigest(),
        )
    except Exception as exc:
        receipt.update(
            status="failed",
            wall_sec=time.monotonic() - started,
            error_type=type(exc).__name__,
            error=str(exc)[:2000],
        )
        if receipt_path is not None:
            write_receipt(receipt_path, receipt)
        raise
    if receipt_path is not None:
        write_receipt(receipt_path, receipt)
    return receipt

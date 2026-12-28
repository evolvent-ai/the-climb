"""Freeze compact structured cases, dense arrays, and KKT certificates.

Structured factor arrays are regenerated one case at a time by the evaluator.
Their build-realized digest is bound into the manifest and checked after load.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import final_panel
import suite_generator
import numpy_policy


def generator_revision(tests: Path) -> str:
    return hashlib.sha256(
        (tests / "suite_generator.py").read_bytes()
        + (tests / "problem_core.py").read_bytes()
        + (tests / "numpy_policy.py").read_bytes()
    ).hexdigest()


_CACHE_DIRS = {
    "feedback": "evaluation_cases",
    "final": "evaluation_cases_final",
}


def freeze(tests: Path) -> None:
    panel = final_panel.load_release_panel(
        tests / "private" / final_panel.PANEL_FILENAME
    )
    for phase in final_panel.PHASES:
        root_seed = final_panel.phase_root_seed(panel, phase)
        cache = tests / "private" / _CACHE_DIRS[phase]
        cache.mkdir(mode=0o700, exist_ok=True)
        records = suite_generator.generate_suite("release", root_seed, cache)
        manifest = suite_generator.replay_manifest(
            root_seed,
            "release",
            records,
            generator_revision_sha256=generator_revision(tests),
        )
        final_panel.public_audit_manifest(manifest, panel, phase=phase)
        relative_records = [
            {
                **record,
                "case_path": str(Path(record["case_path"]).relative_to(cache)),
                "certificate_path": str(
                    Path(record["certificate_path"]).relative_to(cache)
                ),
            }
            for record in records
        ]
        target = cache / "manifest.json"
        target.write_text(
            json.dumps(
                {
                    "records": relative_records,
                    "manifest": manifest,
                    "numpy_runtime": numpy_policy.enforce_numpy_policy(),
                },
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        )
        target.chmod(0o600)


def load(
    tests: Path, panel: final_panel.ReleasePanel, phase: str = "feedback"
) -> tuple[list[dict], dict]:
    root_seed = final_panel.phase_root_seed(panel, phase)
    cache = tests / "private" / _CACHE_DIRS[phase]
    payload = json.loads((cache / "manifest.json").read_text())
    numpy_policy.validate_numpy_runtime(payload["numpy_runtime"])
    records = []
    for record in payload["records"]:
        restored = dict(record)
        for key in ("case_path", "certificate_path"):
            relative = Path(record[key])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("frozen case path escapes the panel")
            restored[key] = str(cache / relative)
        records.append(restored)
    manifest = suite_generator.replay_manifest(
        root_seed,
        "release",
        records,
        generator_revision_sha256=generator_revision(tests),
    )
    if manifest != payload["manifest"]:
        raise ValueError("frozen QCQPs do not match the declared panel")
    return records, final_panel.public_audit_manifest(manifest, panel, phase=phase)


if __name__ == "__main__":
    freeze(Path(__file__).resolve().parent)

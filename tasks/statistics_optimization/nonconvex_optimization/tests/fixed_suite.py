"""Freeze realized transformations at image build time and reuse their bytes."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy_policy  # noqa: E402

_NUMPY_RUNTIME = numpy_policy.enforce_numpy_policy()

import final_panel  # noqa: E402
import holdout  # noqa: E402


def generator_revision(tests: Path) -> str:
    return hashlib.sha256(
        (tests / "holdout.py").read_bytes()
        + (tests / "landscape_core.py").read_bytes()
        + (tests / "numpy_policy.py").read_bytes()
    ).hexdigest()


_PHASE_FILENAMES = {
    "feedback": "evaluation_instances_feedback.json",
    "final": "evaluation_instances.json",
}


def _freeze_phase(tests: Path, panel: final_panel.ReleasePanel, phase: str) -> None:
    root_seed = final_panel.phase_root_seed(panel, phase)
    split = final_panel.PHASE_SPLITS[phase]
    instances = holdout.generate_suite(split, root_seed)
    manifest = holdout.replay_manifest(
        root_seed,
        split,
        instances,
        generator_revision_sha256=generator_revision(tests),
    )
    final_panel.public_audit_manifest(manifest, panel, phase=phase)
    target = tests / "private" / _PHASE_FILENAMES[phase]
    target.write_text(
        json.dumps(
            {
                "instances": instances,
                "manifest": manifest,
                "numpy_policy": _NUMPY_RUNTIME["policy"],
                "float64_ufunc_dispatch": _NUMPY_RUNTIME["float64_ufunc_dispatch"],
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
    target.chmod(0o600)


def freeze(tests: Path) -> None:
    panel = final_panel.load_release_panel(
        tests / "private" / final_panel.PANEL_FILENAME
    )
    for phase in ("feedback", "final"):
        _freeze_phase(tests, panel, phase)
    runtime = tests / "private" / "numpy_generation_runtime.json"
    runtime.write_text(json.dumps(_NUMPY_RUNTIME, sort_keys=True, allow_nan=False))
    runtime.chmod(0o600)


def load(
    tests: Path, panel: final_panel.ReleasePanel, *, phase: str = "final"
) -> tuple[list[dict], dict]:
    root_seed = final_panel.phase_root_seed(panel, phase)
    split = final_panel.PHASE_SPLITS[phase]
    payload = json.loads((tests / "private" / _PHASE_FILENAMES[phase]).read_text())
    numpy_policy.validate_numpy_runtime(
        json.loads((tests / "private" / "numpy_generation_runtime.json").read_text())
    )
    if (
        payload["numpy_policy"] != _NUMPY_RUNTIME["policy"]
        or payload["float64_ufunc_dispatch"] != _NUMPY_RUNTIME["float64_ufunc_dispatch"]
    ):
        raise ValueError("frozen transformations use a different NumPy policy")
    instances = payload["instances"]
    manifest = holdout.replay_manifest(
        root_seed,
        split,
        instances,
        generator_revision_sha256=generator_revision(tests),
    )
    if manifest != payload["manifest"]:
        raise ValueError("frozen transformations do not match the declared panel")
    return instances, final_panel.public_audit_manifest(manifest, panel, phase=phase)


if __name__ == "__main__":
    freeze(Path(__file__).resolve().parent)

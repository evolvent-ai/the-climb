#!/usr/bin/env python3
"""Prepare the full source reconstruction of the frozen CUDA/Julia runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
from pathlib import Path
import shutil
import sys


TASK = Path(__file__).resolve().parents[1]
REPOSITORY = TASK.parents[2]
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_context(output: Path, *, runtime_only: bool, suite: Path | None,
                    sysimage_study: Path | None, application_inputs: Path | None = None,
                    coresident_source: Path | None = None,
                    feedback_suite: Path | None = None) -> None:
    """Copy source and verified artifacts to a new build directory.

    ``suite`` is the already selected private panel. ``sysimage_study`` contains
    the completed GPU compilation receipt and its collected ``artifacts``.
    Roots and source selection belong to the scientific study, before this step.
    """
    if output.exists() or output.absolute().is_relative_to(TASK):
        raise ValueError("build context must be a new directory outside the task source")
    if not runtime_only and (suite is None or sysimage_study is None or application_inputs is None):
        raise ValueError("a task image requires a frozen suite and a completed system-image study")
    coresident = coresident_source or REPOSITORY / "infra/coresident"
    paths = [*coresident.glob("*.py"), *coresident.glob("*.sh")]
    if not paths or coresident.is_symlink() or any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError("co-resident source must contain regular protocol files")
    required = {"candidate_exec.py", "loop_test_server.py", "loop_test.py", "install.sh"}
    if not required.issubset({path.name for path in paths}):
        raise ValueError("co-resident source is missing the current neutral runtime")
    shutil.copytree(TASK / "environment", output, ignore=IGNORE)
    shutil.copytree(coresident, output / "_task/coresident", ignore=IGNORE)
    shutil.copytree(TASK / "solution/L1", output / "_task/reference/L1", ignore=IGNORE)
    shutil.copyfile(REPOSITORY / "src/climb_bench/metadata.py", output / "_task/coresident/metadata.py")
    (output / "_task/current-source.json").write_text(json.dumps({
        "schema_version": 1,
        "purpose": "Build input identity; scientific qualification is recorded separately",
        "coresident": {p.name: sha256(p) for p in sorted((output / "_task/coresident").iterdir())
                       if p.is_file() and p.suffix in {".py", ".sh"}},
    }, indent=2) + "\n")
    sys.path.insert(0, str(REPOSITORY / "src"))
    from climb_bench.reference_evidence import load_reference_evidence
    staged_evidence = load_reference_evidence(TASK, REPOSITORY, output / "_task/grader")
    for destination, payload in staged_evidence:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
    if runtime_only:
        shutil.copyfile(TASK / "environment/runtime/Dockerfile", output / "Dockerfile")
        return
    shutil.copyfile(TASK / "environment/runtime/task.Dockerfile", output / "Dockerfile")
    assert suite is not None and sysimage_study is not None
    scientific = json.loads((sysimage_study / "result.json").read_text())
    execution = json.loads((sysimage_study / "execution.json").read_text())
    if scientific["complete"] is not True or execution["complete"] is not True:
        raise ValueError("system-image study is incomplete")
    if sha256(TASK / "solution/L1/hpr_adapter.jl") != scientific["adapter_sha256"]:
        raise ValueError("system image was compiled from a different HPR adapter")
    source = TASK / "solution/L1"
    paths = [source / "hpr_adapter.jl", *sorted((source / "hpr_lp/src").rglob("*.jl"))]
    paths += [source / "hpr_lp" / name for name in
              ("Project.toml", "Manifest.toml", "LocalPreferences.toml")]
    current_files = {p.relative_to(source).as_posix(): sha256(p) for p in paths}
    if current_files != scientific.get("reference_source_files"):
        raise ValueError("system image was compiled from different HPR source or dependencies")
    compressed = sysimage_study / "artifacts/hpr_sysimage.xz"
    if sha256(compressed) != scientific["compressed_sha256"]:
        raise ValueError("collected system-image archive differs from its receipt")
    reference = output / "_task/reference-system-image"
    shutil.copytree(sysimage_study / "artifacts", reference, ignore=IGNORE)
    with lzma.open(compressed, "rb") as source, (reference / "hpr_sysimage.so").open("xb") as target:
        shutil.copyfileobj(source, target)
    if sha256(reference / "hpr_sysimage.so") != scientific["system_image_sha256"]:
        raise ValueError("decompressed system image differs from its receipt")
    (reference / "hpr_sysimage.xz").unlink()
    shutil.copyfile(sysimage_study / "result.json", reference / "result.json")
    grader = output / "_task/grader"
    shutil.copytree(TASK / "tests", grader, ignore=IGNORE, dirs_exist_ok=True)
    (grader / "private").mkdir(exist_ok=True)
    shutil.copyfile(suite, grader / "private/evaluation_suite_v3.json")
    if feedback_suite is not None:
        shutil.copyfile(feedback_suite, grader / "private/development_feedback_suite_v3.json")
    application = grader / "private/application_inputs"
    application.mkdir()
    for case in json.loads(suite.read_text())["real"]:
        name = Path(case["case_path"]).name
        source = application_inputs / name
        if source.is_symlink() or sha256(source) != case["case_sha256"]:
            raise ValueError("application input differs from the frozen panel: " + name)
        shutil.copyfile(source, application / name)
    (grader / "_handout").mkdir(exist_ok=True)
    for name in ("task_candidate_adapter.c", "build_candidate.py"):
        shutil.copyfile(TASK / "environment" / name, grader / "_handout" / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-only", action="store_true")
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--feedback-suite", type=Path)
    parser.add_argument("--sysimage-study", type=Path)
    parser.add_argument("--application-inputs", type=Path)
    parser.add_argument("--coresident-source", type=Path,
                        help="frozen current co-resident source to bind and qualify with this task")
    args = parser.parse_args()
    prepare_context(args.output, runtime_only=args.runtime_only,
                    suite=args.suite, sysimage_study=args.sysimage_study,
                    application_inputs=args.application_inputs,
                    coresident_source=args.coresident_source,
                    feedback_suite=args.feedback_suite)

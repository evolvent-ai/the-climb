#!/usr/bin/env python3
"""Publish the sparse LP runtime or its completed source-bound task layer."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib

from climb_bench.image_names import image_repository, source_args


REPOSITORY = Path(__file__).resolve().parents[1]
TASK = REPOSITORY / "tasks/statistics_optimization/sparse_linear_programming"
IMAGE_REPOSITORY = image_repository(TASK.name)
IMMUTABLE_IMAGE = re.compile(re.escape(IMAGE_REPOSITORY + "-runtime@sha256:") + r"[0-9a-f]{64}")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git_value(*arguments: str) -> str:
    return subprocess.check_output(["git", "-C", str(REPOSITORY), *arguments], text=True).strip()


def write_receipt(path: Path, receipt: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    temporary.replace(path)


def prepare_context(stage: str, work: Path, token_file: Path, environment: dict[str, str]) -> Path:
    command = [sys.executable, str(TASK / "environment/prepare_context.py"), "--output", str(work / "context")]
    if stage == "runtime":
        command.append("--runtime-only")
    else:
        for manifest, destination in (("private-inputs.json", "inputs"), ("reference-artifacts.json", "study")):
            manifest_path = TASK / "environment" / manifest
            value = json.loads(manifest_path.read_text())
            if value.get("schema_version") != 1 or not value.get("sources"):
                raise ValueError("sparse build requires a frozen data manifest: " + manifest)
            if any(source["repo_id"] != "Jakumetsu/the-climb-bench-eval"
                   or re.fullmatch(r"[0-9a-f]{40}", source["revision"]) is None
                   for source in value["sources"]):
                raise ValueError("sparse private artifacts require immutable private eval pins")
            subprocess.run([sys.executable, str(TASK / "environment/download_data.py"),
                            "--manifest", str(manifest_path), "--output", str(work / destination),
                            "--token-file", str(token_file), "--cache-dir", str(work / "cache")],
                           env=environment, check=True)
        command += ["--suite", str(work / "inputs/evaluation_suite_v3.json"),
                    "--application-inputs", str(work / "inputs/application_inputs"),
                    "--sysimage-study", str(work / "study")]
    subprocess.run(command, env=environment, check=True)
    return work / "context"


def publish(stage: str, runtime_image: str, token_file: Path, tag: str, receipt_path: Path) -> None:
    if stage == "task" and IMMUTABLE_IMAGE.fullmatch(runtime_image) is None:
        raise ValueError("task layer requires an actual immutable neutral runtime image")
    if stage == "runtime" and runtime_image:
        raise ValueError("runtime build cannot consume another runtime image")
    commit = git_value("rev-parse", "HEAD")
    if os.environ.get("GITHUB_SHA") != commit:
        raise ValueError("checkout differs from the dispatched immutable source commit")
    expected_tag = IMAGE_REPOSITORY + ("-runtime" if stage == "runtime" else "") + ":" + commit
    if tag != expected_tag:
        raise ValueError("image tag must bind the sparse build stage and immutable source commit")
    subprocess.run(["git", "-C", str(REPOSITORY), "diff", "--quiet", "HEAD", "--",
                    "infra", "src/climb_bench", "tasks/statistics_optimization/sparse_linear_programming"], check=True)
    if (token_file.is_symlink() or not token_file.is_file() or token_file.stat().st_size > 4096
            or token_file.stat().st_mode & 0o077 or token_file.resolve().is_relative_to(REPOSITORY)):
        raise ValueError("HF credential must be an ephemeral private file outside the checkout")
    if receipt_path.exists():
        raise ValueError("build receipt already exists")
    receipt = {"schema_version": 1, "complete": False, "phase": "preparation", "stage": stage,
               "source_commit": commit, "task_tree": git_value("rev-parse", "HEAD:tasks/statistics_optimization/sparse_linear_programming"),
               "coresident_tree": git_value("rev-parse", "HEAD:infra/coresident"),
               "metadata_sha256": digest(REPOSITORY / "src/climb_bench/metadata.py"),
               "tag": tag, "runtime_image": runtime_image or None,
               "scientific_execution": False, "gpu": False,
               "started_at": datetime.now(timezone.utc).isoformat(),
               "runner": {"cpu_count": os.cpu_count(),
                          "memory_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
                          "disk_free_bytes_before": shutil.disk_usage(receipt_path.parent).free}}
    started = time.monotonic()
    write_receipt(receipt_path, receipt)
    try:
        with tempfile.TemporaryDirectory(prefix="task_sparse_build_", dir=receipt_path.parent) as temporary:
            work = Path(temporary)
            (work / "cache").mkdir()
            environment = dict(os.environ)
            environment.pop("HF_TOKEN", None)
            environment["HF_TOKEN_PATH"] = str(token_file)
            environment["HF_HOME"] = str(work / "cache")
            environment["HF_HUB_DISABLE_TELEMETRY"] = "1"
            context = prepare_context(stage, work, token_file, environment)
            files = [{"path": path.relative_to(context).as_posix(), "bytes": path.stat().st_size,
                      "sha256": digest(path)} for path in sorted(context.rglob("*")) if path.is_file()]
            receipt.update(context_files=files, context_file_count=len(files),
                           context_bytes=sum(row["bytes"] for row in files), phase="image-build")
            write_receipt(receipt_path, receipt)
            configuration = tomllib.loads((TASK / "task.toml").read_text())
            build_arguments = {"TASK_MAX_TESTS": configuration["budgets"]["max_tests"],
                               "TASK_ORACLE_TIMEOUT_SEC": configuration["budgets"].get(
                                   "oracle_timeout_sec", configuration["verifier"]["timeout_sec"]),
                               "TASK_AGENT_TIMEOUT_SEC": configuration["agent"]["timeout_sec"]}
            if runtime_image:
                build_arguments["TASK_RUNTIME_IMAGE"] = runtime_image
            metadata = work / "buildx-metadata.json"
            command = ["docker", "buildx", "build", "--platform", "linux/amd64", *source_args(tag), "--push",
                       "--metadata-file", str(metadata), "--secret", "id=hf_token,src=" + str(token_file)]
            for name, value in build_arguments.items():
                command += ["--build-arg", f"{name}={value}"]
            command += ["--tag", tag, str(context)]
            receipt["build_arguments"] = build_arguments
            subprocess.run(command, env=environment, check=True)
            build_metadata = json.loads(metadata.read_text())
            image_digest = build_metadata.get("containerimage.digest", "")
            if re.fullmatch(r"sha256:[0-9a-f]{64}", image_digest) is None:
                raise ValueError("buildx did not report an immutable image digest")
            receipt.update(complete=True, phase="published", buildx_metadata=build_metadata,
                           image=tag.rsplit(":", 1)[0] + "@" + image_digest)
    except Exception as error:
        receipt.update(error_type=type(error).__name__, phase_failed=receipt["phase"])
        raise
    finally:
        receipt.update(wall_seconds=time.monotonic() - started,
                       finished_at=datetime.now(timezone.utc).isoformat())
        write_receipt(receipt_path, receipt)
        print(json.dumps({key: receipt.get(key) for key in
                          ("complete", "phase", "error_type", "source_commit", "image", "wall_seconds")}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("runtime", "task"), required=True)
    parser.add_argument("--runtime-image", default="")
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    publish(args.stage, args.runtime_image, args.token_file.absolute(), args.tag, args.receipt.absolute())


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit(type(error).__name__ + ": sparse image publication failed; inspect build metadata") from None

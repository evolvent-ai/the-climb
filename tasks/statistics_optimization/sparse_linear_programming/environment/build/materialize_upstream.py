"""Reconstruct the pinned upstream source without importing task code.

A recursive Git checkout supplies upstream sources locally. Harbor's task-only
downloader can leave those directories empty; in that case fetch the exact
commit. Input hashes, the patch and every installed byte are checked in both
paths. The result is the complete read-only source tree delivered in the image.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_source(root: Path, files: dict) -> bool:
    if not root.is_dir() or root.is_symlink():
        return False
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if ".git" not in path.relative_to(root).parts
        and (path.is_symlink() or not path.is_dir())
    }
    return actual == {item["source"] for item in files.values()} and all(
        (root / item["source"]).is_file()
        and not (root / item["source"]).is_symlink()
        and not any(parent.is_symlink() for parent in (root / item["source"]).parents
                    if parent.is_relative_to(root))
        and digest(root / item["source"]) == item["upstream_sha256"]
        for item in files.values()
    )


def materialize(lock: Path, source_root: Path, output: Path) -> None:
    records = json.loads(lock.read_text())["upstreams"]
    git_env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    git_env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                   GIT_CONFIG_SYSTEM=os.devnull, GIT_TERMINAL_PROMPT="0")
    for item in records:
        name, commit = item["name"], item["commit"]
        if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
            raise ValueError(f"{name}: expected a full immutable Git commit")
        target = output / item["destination"]
        if target.exists():
            raise FileExistsError(f"Refusing to replace an existing source tree: {target}")
        with tempfile.TemporaryDirectory(prefix="task-upstream-") as directory:
            work = Path(directory)
            upstream = source_root / name
            if not checked_source(upstream, item["files"]):
                # A populated but changed checkout is an error, never a reason
                # to silently discard local source edits and fetch a replacement.
                if upstream.is_dir() and any(p.name != ".git" for p in upstream.iterdir()):
                    raise ValueError(f"{name}: local upstream bytes differ from the pin")
                upstream = work / "upstream"
                subprocess.run(["git", "init", "--quiet", str(upstream)],
                               check=True, env=git_env)
                subprocess.run(["git", "-C", str(upstream), "fetch", "--quiet", "--depth=1",
                                item["repository"], commit], check=True, env=git_env)
                subprocess.run(["git", "-C", str(upstream), "checkout", "--quiet", "--detach",
                                "FETCH_HEAD"], check=True, env=git_env)
                actual = subprocess.check_output(
                    ["git", "-C", str(upstream), "rev-parse", "HEAD"],
                    text=True, env=git_env).strip()
                tree = subprocess.check_output(
                    ["git", "-C", str(upstream), "rev-parse", "HEAD^{tree}"],
                    text=True, env=git_env).strip()
                if (actual != commit or tree != item["tree"]
                        or not checked_source(upstream, item["files"])):
                    raise ValueError(f"{name}: fetched source does not match the immutable pin")
            selected = work / "selected"
            selected.mkdir()
            for relative, entry in item["files"].items():
                destination = selected / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(upstream / entry["source"], destination)
                destination.chmod(int(entry["mode"], 8))
            patch = lock.parent / item["patch"]
            if digest(patch) != item["patch_sha256"]:
                raise ValueError(f"{name}: patch hash mismatch")
            if patch.stat().st_size:
                subprocess.run(["git", "apply", "--check", str(patch.resolve())],
                               cwd=selected, check=True, env=git_env)
                subprocess.run(["git", "apply", str(patch.resolve())],
                               cwd=selected, check=True, env=git_env)
            for relative, entry in item["files"].items():
                if digest(selected / relative) != entry["installed_sha256"]:
                    raise ValueError(f"{name}: patched source hash mismatch: {relative}")
            for relative, expected in item["metadata"].items():
                source = lock.parent / name / relative
                if digest(source) != expected:
                    raise ValueError(f"{name}: source metadata hash mismatch: {relative}")
                destination = selected / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(selected, target)
        print(f"Materialized {name}@{commit}: {len(item['files'])} source files", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=Path(__file__).with_name("upstreams.json"))
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    materialize(args.lock, args.source_root, args.output)


if __name__ == "__main__":
    main()

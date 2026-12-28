"""Freeze FlooNoC hardware inputs for a QC simulation/physical comparison.

This operator utility preserves the complete hardware tree and redirects the
locked Bender file lists to it. It does not define the final candidate capture
boundary, authorize changes to fixed interfaces, or implement an executor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import stat


def signature(path: Path) -> tuple[int, ...]:
    value = path.lstat()
    return (value.st_dev, value.st_ino, value.st_mode, value.st_size,
            value.st_mtime_ns, value.st_ctime_ns)


def inventory(root: Path) -> dict[str, tuple[int, ...]]:
    result = {}
    hardware = root / "hw"
    if not hardware.is_dir() or hardware.is_symlink():
        raise ValueError("Expected a real FlooNoC hardware directory")
    for path in sorted(hardware.rglob("*")):
        info = signature(path)
        if stat.S_ISDIR(info[2]):
            continue
        if not stat.S_ISREG(info[2]):
            raise ValueError(f"Hardware input is not a regular file: {path}")
        result[str(path.relative_to(root))] = info
    if not result:
        raise ValueError("Empty FlooNoC hardware tree")
    return result


def snapshot(source: Path, target: Path) -> dict:
    source = source.resolve()
    target = target.absolute()
    target.mkdir(parents=True, exist_ok=False)
    original = inventory(source)
    files = {}
    for relative, before in original.items():
        path = source / relative
        data = path.read_bytes()
        if signature(path) != before or len(data) != before[3]:
            raise ValueError(f"Hardware input changed during capture: {relative}")
        copied = target / relative
        copied.parent.mkdir(parents=True, exist_ok=True)
        copied.write_bytes(data)
        copied.chmod(0o444)
        files[relative] = hashlib.sha256(data).hexdigest()
    if inventory(source) != original:
        raise ValueError("Hardware tree changed during capture")
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    record = {"format": 1, "purpose": "QC shared RTL snapshot", "files": files,
              "rtl_sha256": digest, "source": str(source), "candidate_boundary_validated": False}
    (target / "rtl_identity.json").write_text(json.dumps(record, indent=2) + "\n")
    (target / "rtl_identity.json").chmod(0o444)
    for directory in sorted((p for p in target.rglob("*") if p.is_dir()), reverse=True):
        directory.chmod(0o555)
    target.chmod(0o555)
    return record


def verify_snapshot(root: Path) -> dict:
    record = json.loads((root / "rtl_identity.json").read_text())
    files = {relative: hashlib.sha256((root / relative).read_bytes()).hexdigest()
             for relative in inventory(root)}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if record.get("format") != 1 or record.get("files") != files or record.get("rtl_sha256") != digest:
        raise ValueError("The shared hardware snapshot differs from its capture receipt")
    return {"root": str(root), "rtl_sha256": digest, "files": len(files),
            "candidate_boundary_validated": False}


def redirect_filelist(text: str, original: Path, root: Path) -> str:
    """Only hardware paths move; generators, dependencies and tests stay locked."""
    prefix = str(original / "hw") + "/"
    if prefix not in text:
        raise ValueError("No original FlooNoC hardware paths in the source list")
    return text.replace(prefix, str(root / "hw") + "/")


def retain_floo_definitions(trimmed: str, complete: str, original: Path) -> str:
    """Keep FlooNoC's locked RTL dependency closure when its RTL may change.

    Bender's top-based pruning inspected the original checkout. A changed
    router can instantiate a previously unused FlooNoC module, so that old
    dependency graph cannot decide which hardware definitions to compile.
    The complete closure also retains previously unused common-cell helpers.
    Other system/test libraries retain the existing top-based pruning.
    """
    prefix = str(original / "hw") + "/"

    def core_path(line: str) -> bool:
        value = line.strip().strip('"')
        return value.startswith(prefix) and Path(value).parent == original / "hw" and value.endswith(".sv")

    def source_path(line: str) -> str | None:
        value = line.strip().strip('"')
        path = Path(value)
        return value if path.is_absolute() and path.suffix in {".sv", ".v"} else None

    definitions = list(dict.fromkeys(line for line in complete.splitlines() if source_path(line)))
    paths = {source_path(line) for line in definitions}
    if not any(core_path(line) for line in definitions) or not any(core_path(line) for line in trimmed.splitlines()):
        raise ValueError("Missing FlooNoC core definitions in the locked source lists")
    output = []
    inserted = False
    for line in trimmed.splitlines():
        if source_path(line) in paths:
            if not inserted:
                output.extend(definitions)
                inserted = True
        else:
            output.append(line)
    # Keep existing include search priority; add only missing locked-library
    # directives. Candidate adapter includes remain explicit Verilator flags.
    for line in complete.splitlines():
        if line.startswith(("+incdir+", "+define+")) and line not in output:
            output.append(line)
    return "\n".join(output) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    record = snapshot(args.source, args.output)
    print(json.dumps({"root": str(args.output.absolute()), "rtl_sha256": record["rtl_sha256"],
                      "files": len(record["files"])}))


if __name__ == "__main__":
    main()

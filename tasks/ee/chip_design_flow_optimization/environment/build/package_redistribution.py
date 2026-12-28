#!/usr/bin/env python3
"""Package bounded redistribution evidence before copying into a fresh image stage.

This removes only the approved optional FIFO example. It cannot remove inherited
image layers or certify that a public release satisfies every component license.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
from urllib.parse import quote

from fetch_sources import EXCLUDED_ORFS_PATH, archive_identity, filter_orfs_archive


FIFO_FILES = frozenset({
    ".gitignore", "LICENSE", "fifo.v", "fifo1.v", "fifomem.v", "mock_cpu.v",
    "mock_cpu_tb.v", "rptr_empty.v", "sync_r2w.v", "sync_w2r.v", "wptr_full.v",
})
EIGEN_HEADERS = Path("usr/local/include/eigen3")
EIGEN_METADATA = (Path("usr/local/share/eigen3/cmake"), Path("usr/local/lib/cmake/eigen3"))
STANDARD_LICENSES = ("Apache-2.0", "BSD", "GPL-2", "GPL-3", "LGPL-2.1", "LGPL-3", "MPL-2.0")
EMBEDDED_NOTICES = {
    "flow/platforms/asap7/lef/asap7sc7p5t_28_R_1x_220121a.lef": 35,
    "flow/platforms/asap7/drc/asap7.lydrc": 48,
    "flow/platforms/ihp-sg13g2/lef/sg13g2_stdcell.lef": 20,
    "flow/platforms/ihp-sg13g2/cdl/RM_IHPSG13_1P_64x64_c2_bm_bist.cdl": 20,
    "flow/platforms/gf180/lib/gf180mcu_fd_sc_mcu7t5v0__tt_025C_3v30.lib.gz": 25,
    "flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib": 30,
    "flow/platforms/nangate45/drc/FreePDK45.lydrc": 30,
    "flow/platforms/sky130hd/drc/sky130hd.lydrc": 65,
    "flow/designs/src/microwatt/tap_top.v": 48,
}
NOTICE_NAME = re.compile(r"(?:licen[cs]e(?:[._-].*)?|copying(?:[._-].*)?|notice(?:[._-].*)?|copyright(?:[._-].*)?)", re.I)


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def checked_relative(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe archive/receipt path: {name!r}")
    return path


def is_fifo_path(path: PurePosixPath) -> bool:
    return path == EXCLUDED_ORFS_PATH or EXCLUDED_ORFS_PATH in path.parents


def validate_fifo_member(name: str) -> None:
    path = checked_relative(name)
    if not is_fifo_path(path):
        raise ValueError(f"unapproved exclusion: {name}")
    relative = path.relative_to(EXCLUDED_ORFS_PATH)
    if relative.parts and str(relative) not in FIFO_FILES:
        raise ValueError(f"unexpected file in fixed FIFO example: {name}")


def checked_archive(source_root: Path, receipt: dict) -> Path:
    name = checked_relative(receipt["archive"])
    if len(name.parts) != 1:
        raise ValueError("source archive must be a direct child of source-root")
    path = source_root / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"source archive is not a regular file: {path}")
    identity = archive_identity(path)
    if any(identity[key] != receipt[key] for key in ("bytes", "sha256")):
        raise ValueError(f"source archive receipt mismatch: {path}")
    return path


def sanitize_orfs_archive(source_root: Path) -> dict:
    """Filter an original archive, or verify the existing fetch-time filter receipt."""
    manifest_path = source_root / "source_archives.json"
    manifest = json.loads(manifest_path.read_text())
    receipt = manifest["orfs"]
    archive_path = checked_archive(source_root, receipt)
    expected_root = f"OpenROAD-flow-scripts-{receipt['commit']}"
    excluded = []
    with tarfile.open(archive_path, "r:*") as archive:
        for member in archive:
            path = checked_relative(member.name)
            if path.parts[0] != expected_root:
                raise ValueError(f"unexpected ORFS archive root: {member.name}")
            relative = PurePosixPath(*path.parts[1:])
            if is_fifo_path(relative):
                validate_fifo_member(str(relative))
                excluded.append(str(relative))
            if member.islnk() and is_fifo_path(PurePosixPath(*checked_relative(member.linkname).parts[1:])):
                raise ValueError("archive aliases excluded FIFO bytes through a hard link")
    if excluded:
        if "upstream_download" in receipt:
            raise ValueError("claimed filtered archive still contains FIFO")
        receipt = {"repository": receipt["repository"], "commit": receipt["commit"],
                   "upstream_download": receipt.copy(), **filter_orfs_archive(archive_path)}
        manifest["orfs"] = receipt
        write_json(manifest_path, manifest)
    else:
        if receipt.get("excluded_path") != str(EXCLUDED_ORFS_PATH) or not receipt.get("excluded_members"):
            raise ValueError("filtered ORFS archive has no exact exclusion receipt")
        for name in receipt["excluded_members"]:
            validate_fifo_member(name)
        upstream = receipt["upstream_download"]
        if not re.fullmatch(r"[0-9a-f]{64}", upstream["sha256"]):
            raise ValueError("missing original download SHA-256")
        original_name = checked_relative(upstream["archive"])
        if len(original_name.parts) != 1 or str(original_name) == receipt["archive"]:
            raise ValueError("invalid original archive identity")
        original = source_root / original_name
        if original.exists() or original.is_symlink():
            checked_archive(source_root, upstream).unlink()
    return receipt


def sanitize_orfs_tree(tree: Path) -> dict:
    """Remove only the fixed optional example; never follow a directory symlink."""
    if tree.name != "OpenROAD-flow-scripts" or tree.resolve() != tree.absolute():
        raise ValueError(f"not an explicit real ORFS tree: {tree}")
    if not tree.exists():
        return {"tree": str(tree), "removed": [], "tree_present": False}
    if not (tree / "flow/Makefile").is_file():
        raise ValueError(f"missing ORFS tree marker: {tree}")
    target = tree / EXCLUDED_ORFS_PATH
    for parent in (tree / "flow", tree / "flow/designs", tree / "flow/designs/src", target):
        if parent.is_symlink():
            raise ValueError(f"refusing symlink at FIFO deletion boundary: {parent}")
    removed = []
    if target.exists():
        if not target.is_dir() or not shutil.rmtree.avoids_symlink_attacks:
            raise ValueError("FIFO removal requires a real directory and fd-safe rmtree")
        for child in target.rglob("*"):
            name = str(child.relative_to(tree))
            validate_fifo_member(name)
            if child.is_dir():
                raise ValueError(f"unexpected nested FIFO directory: {child}")
            removed.append(name)
        shutil.rmtree(target)
    return {"tree": str(tree), "removed": sorted(removed), "tree_present": True}


def installed_file(system_root: Path, relative: Path) -> Path:
    path = system_root / relative
    if not path.resolve().is_relative_to(system_root.resolve()):
        raise ValueError(f"installed source/notice escapes system-root: {path}")
    return path


def package_eigen(system_root: Path, output_root: Path) -> dict:
    """Archive the complete installed header and CMake trees, not a guessed upstream tag."""
    headers = installed_file(system_root, EIGEN_HEADERS)
    for marker in ("Eigen/Core", "Eigen/src/Core/util/Macros.h", "unsupported/Eigen"):
        if not (headers / marker).exists():
            raise ValueError(f"incomplete installed Eigen headers: {marker}")
    metadata = [path for path in EIGEN_METADATA if installed_file(system_root, path).is_dir()]
    if not metadata:
        raise ValueError("installed Eigen CMake metadata is absent")
    roots = [EIGEN_HEADERS, *metadata]
    license_path = Path("usr/share/common-licenses/MPL-2.0")
    if installed_file(system_root, license_path).is_file():
        roots.append(license_path)
    paths = []
    for relative in roots:
        root = installed_file(system_root, relative)
        paths.extend([root, *sorted(root.rglob("*"))] if root.is_dir() else [root])
    for path in paths:
        installed_file(system_root, path.relative_to(system_root))
        if path.is_symlink() and path.is_dir():
            raise ValueError(f"Eigen source directory symlink requires explicit review: {path}")
        if not path.is_file() and not path.is_dir():
            raise ValueError(f"non-source file in Eigen installation: {path}")
    destination = output_root / "eigen-installed-source.tar.gz"
    files = {}
    with destination.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w", dereference=True) as archive:
            for path in paths:
                relative = str(path.relative_to(system_root))
                archive.add(path, arcname=relative, recursive=False)
                if path.is_file():
                    files[relative] = {key: value for key, value in archive_identity(path).items() if key != "archive"}
    return {**archive_identity(destination), "files": files,
            "source_coverage": "complete_installed_header_and_cmake_trees",
            "upstream_revision": None, "upstream_origin_status": "snapshot_revision_unresolved",
            "license_text_included": str(license_path) in files}


def collect_notices(source_root: Path, orfs_tree: Path, system_root: Path, output_root: Path) -> list[dict]:
    """Copy full notice files, standard licenses and identified asset notice headers."""
    records = []
    manifest = json.loads((source_root / "source_archives.json").read_text())
    for component, receipt in sorted(manifest.items()):
        if not re.fullmatch(r"[a-z0-9_-]+", component):
            raise ValueError("invalid source component name")
        path = checked_archive(source_root, receipt)
        with tarfile.open(path, "r:*") as archive:
            for member in archive:
                relative = checked_relative(member.name)
                if not member.isfile() or not NOTICE_NAME.fullmatch(relative.name):
                    continue
                if member.size > 2 * 1024**2:
                    raise ValueError(f"unexpectedly large notice: {component}/{member.name}")
                destination = output_root / "licenses/sources" / component / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, destination.open("xb") as output:
                    shutil.copyfileobj(source, output)
                records.append({"source_archive": path.name, "source_member": member.name,
                                "copy": str(destination.relative_to(output_root)),
                                "sha256": archive_identity(destination)["sha256"]})
    for name in STANDARD_LICENSES:
        path = installed_file(system_root, Path("usr/share/common-licenses") / name)
        if path.is_file():
            destination = output_root / "licenses/standard" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
            records.append({"installed_path": f"/usr/share/common-licenses/{name}",
                            "copy": str(destination.relative_to(output_root)),
                            "sha256": archive_identity(destination)["sha256"]})
    for relative, lines in EMBEDDED_NOTICES.items():
        path = orfs_tree / relative
        if not path.is_file():
            records.append({"source_file": relative, "status": "not_present_in_indexed_tree"})
            continue
        destination = output_root / "licenses/asset-headers" / (relative.replace("/", "__") + ".txt")
        destination.parent.mkdir(parents=True, exist_ok=True)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as source:
            destination.write_bytes(b"".join(itertools.islice(source, lines)))
        records.append({"source_file": relative, "source_file_sha256": archive_identity(path)["sha256"],
                        "copy": str(destination.relative_to(output_root)), "header_lines": lines,
                        "sha256": archive_identity(destination)["sha256"]})
    return records


def package_source_access(dpkg_rows: str, system_root: Path) -> dict:
    """Map installed package receipts to exact-version source pages and retained notices."""
    os_release = (system_root / "etc/os-release").read_text()
    match = re.search(r'^ID=["\']?([a-z0-9_-]+)', os_release, re.M)
    distribution = match.group(1) if match else "unknown"
    packages = []
    for row in dpkg_rows.splitlines():
        fields = row.split("\t")
        if len(fields) not in (4, 5):
            raise ValueError("expected dpkg binary/version/source/source-version receipt")
        if len(fields) == 5 and fields[4] != "installed":
            continue
        package, version, source, source_version = fields[:4]
        if not re.fullmatch(r"[a-z0-9][a-z0-9+.-]*(?::[a-z0-9-]+)?", package):
            raise ValueError("invalid installed package name")
        source = source or package.split(":")[0]
        source_version = source_version or version
        if not re.fullmatch(r"[a-z0-9][a-z0-9+.-]*", source) or not source_version:
            raise ValueError("invalid source package identity")
        relative = Path("usr/share/doc") / package.split(":")[0] / "copyright"
        copyright_path = installed_file(system_root, relative)
        notice = copyright_path.read_text(errors="replace") if copyright_path.is_file() else ""
        links = []
        if package.split(":")[0] == "klayout":
            links.extend(re.findall(r"https://www\.klayout\.org/downloads/source/[^\s<>]+", notice))
        if not links and distribution == "ubuntu":
            links.append(f"https://launchpad.net/ubuntu/+source/{source}/{quote(source_version, safe='')}")
        elif not links and distribution == "debian":
            links.append(f"https://snapshot.debian.org/package/{source}/{quote(source_version, safe='')}/")
        packages.append({"package": package, "version": version, "source_package": source,
                         "source_version": source_version, "source_access": links,
                         "installation_status": fields[4] if len(fields) == 5 else "not_recorded_in_receipt",
                         "copyright_path": "/" + str(relative),
                         "copyright_sha256": archive_identity(copyright_path)["sha256"] if notice else None})
    return {"distribution": distribution, "packages": packages,
            "access_status": "derived_from_installed_receipts; availability_not_network_verified",
            "notice": "Retained package notices govern each package; source availability remains the distributor's responsibility."}


def package_redistribution(source_root: Path, orfs_trees: list[Path], system_root: Path,
                           output_root: Path, dpkg_rows: str) -> dict:
    output_root.mkdir(parents=True, exist_ok=False)
    orfs_receipt = sanitize_orfs_archive(source_root)
    trees = [sanitize_orfs_tree(tree) for tree in orfs_trees]
    indexed_tree = next(tree for tree in orfs_trees if tree.is_dir())
    eigen = package_eigen(system_root, output_root)
    write_json(output_root / "eigen-installed-source.json", eigen)
    notices = collect_notices(source_root, indexed_tree, system_root, output_root)
    write_json(output_root / "notice_index.json", notices)
    (output_root / "dpkg-source-map.tsv").write_text(dpkg_rows)
    write_json(output_root / "package_source_access.json", package_source_access(dpkg_rows, system_root))
    receipt = {"status": "bounded_packaging_receipts_generated", "publication_review": "pending",
               "helper_sha256": archive_identity(Path(__file__))["sha256"],
               "orfs_archive": orfs_receipt, "orfs_trees": trees,
               "source_manifest_sha256": archive_identity(source_root / "source_archives.json")["sha256"],
               "eigen_archive_sha256": eigen["sha256"], "notice_files": sum("copy" in item for item in notices),
               "image_requirement": "Publish a fresh final stage containing the sanitized filesystem, not inherited unfiltered layers."}
    write_json(output_root / "redistribution_receipt.json", receipt)
    (output_root / "README.md").write_text(
        "# Redistribution materials\n\n"
        "This folder records a bounded packaging operation, not a legal clearance certificate.\n\n"
        "- `redistribution_receipt.json`: exact optional-example exclusions and source hashes.\n"
        "- `eigen-installed-source.tar.gz` and its JSON index: the actual complete installed header/CMake sources.\n"
        "- `notice_index.json` and `licenses/`: retained component notices and full available license texts.\n"
        "- `dpkg-source-map.tsv` and `package_source_access.json`: installed source versions and source access pages.\n\n"
        "The ORFS source manifest retains the original download identity and filtered archive identity. "
        "The optional FIFO example is externalized pending documented permission. "
        "Other engineering code and selected Ibex assets are retained. "
        "Source origins still under review are distinguished from the exact installed Eigen sources supplied here. "
        "The final image must use fresh layers containing this sanitized filesystem.\n"
    )
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--orfs-tree", type=Path, action="append", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--system-root", type=Path, default=Path("/"))
    parser.add_argument("--dpkg-source-map", type=Path, help="Existing actual dpkg receipt; otherwise query the installed database")
    args = parser.parse_args()
    if args.dpkg_source_map:
        rows = args.dpkg_source_map.read_text()
    else:
        rows = subprocess.run(
            ["dpkg-query", f"--admindir={args.system_root / 'var/lib/dpkg'}", "-W",
             "-f=${binary:Package}\t${Version}\t${source:Package}\t${source:Version}\t${db:Status-Status}\n"],
            text=True, capture_output=True, check=True, timeout=60,
        ).stdout
    receipt = package_redistribution(args.source_root, args.orfs_tree, args.system_root, args.output_root, rows)
    print(json.dumps({"status": receipt["status"], "output_root": str(args.output_root)}, sort_keys=True))


if __name__ == "__main__":
    main()

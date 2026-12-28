#!/usr/bin/env python3
"""Record build identity and test imports/CLI entrypoints without running EDA."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

from package_redistribution import package_source_access


ROOT = Path("/opt/flow")
EVIDENCE = ROOT / "manifests"


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def run(name: str, argv: list[str], timeout: int = 120) -> None:
    result = subprocess.run(argv, text=True, capture_output=True, timeout=timeout)
    (EVIDENCE / f"{name}.stdout.txt").write_text(result.stdout)
    (EVIDENCE / f"{name}.stderr.txt").write_text(result.stderr)
    if result.returncode:
        raise RuntimeError(f"build check failed: {name}\n{result.stdout[-4000:]}\n{result.stderr[-4000:]}")


def size(root: Path) -> dict[str, int]:
    files = [path for path in root.rglob("*") if path.is_file() and not path.is_symlink()]
    return {"regular_files": len(files), "regular_file_bytes": sum(path.stat().st_size for path in files)}


def linked_dependencies(output: str) -> list[dict[str, str]]:
    """Identify real linked bytes; ldd's ASLR addresses are not tool identity."""
    dependencies = []
    for line in output.splitlines():
        words = line.split()
        if not words:
            continue
        if words[0].startswith("linux-vdso."):
            dependencies.append({"soname": words[0], "kind": "kernel_vdso"})
            continue
        if len(words) >= 3 and words[1] == "=>" and words[2].startswith("/"):
            soname, located = words[0], words[2]
        elif words[0].startswith("/"):
            located = words[0]
            soname = Path(located).name
        else:
            raise RuntimeError(f"unresolved or unsupported dynamic dependency: {line}")
        resolved = Path(located).resolve(strict=True)
        dependencies.append({"soname": soname, "located_path": located,
                             "resolved_path": str(resolved), "sha256": file_hash(resolved)})
    return sorted(dependencies, key=lambda item: (item["soname"], item.get("located_path", "")))


def main() -> None:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "toolchain_manifest.json").read_text())
    for name in ("openroad", "yosys", "klayout"):
        tool = manifest["tools"][name]
        actual = file_hash(Path(tool["path"]).resolve())
        if actual != tool["sha256"]:
            raise RuntimeError(f"unexpected binary hash: {name}")
    source = ROOT / "OpenROAD-flow-scripts"
    app = Path("/app/OpenROAD-flow-scripts")
    for relative in ("flow/Makefile", "flow/designs/sky130hd/ibex/config.mk",
                     "flow/designs/sky130hd/ibex/constraint.sdc",
                     "flow/scripts/final_report.tcl",
                     "tools/AutoTuner/src/autotuner/distributed.py"):
        if file_hash(source / relative) != file_hash(app / relative):
            raise RuntimeError(f"upstream working-tree mismatch: {relative}")
    constraint = manifest["design"]["fixed_sdc"]
    if file_hash(source / constraint["upstream_path"]) != constraint["upstream_sha256"]:
        raise RuntimeError("the vendor clock constraint was modified")
    for fixed in (Path(constraint["path"]), Path("/app/fixed/ibex_sky130hd.sdc")):
        if file_hash(fixed) != constraint["sha256"]:
            raise RuntimeError("the fixed 15 ns clock constraint does not match the manifest")
    run("dpkg", ["dpkg-query", "-W", "-f=${Package}\t${Version}\n"])
    run("dpkg_source_map", ["dpkg-query", "-W", "-f=${binary:Package}\t${Version}\t${source:Package}\t${source:Version}\t${db:Status-Status}\n"])
    final_source_map = (EVIDENCE / "dpkg_source_map.stdout.txt").read_text()
    (ROOT / "redistribution/dpkg-source-map.tsv").write_text(final_source_map)
    (ROOT / "redistribution/package_source_access.json").write_text(json.dumps(
        package_source_access(final_source_map, Path("/")), indent=2, sort_keys=True,
    ) + "\n")
    for name in ("openroad", "yosys", "klayout"):
        run(f"ldd_{name}", ["/usr/bin/env", "-i", "PATH=/usr/bin:/bin", "LANG=C",
                            "/usr/bin/ldd", manifest["tools"][name]["path"]])
    dependencies = {
        name: linked_dependencies((EVIDENCE / f"ldd_{name}.stdout.txt").read_text())
        for name in ("openroad", "yosys", "klayout")
    }
    (EVIDENCE / "linked_dependencies.json").write_text(json.dumps(
        dependencies, indent=2, sort_keys=True,
    ) + "\n")
    run("python", ["/usr/local/bin/python3", "-VV"])
    run("uv", ["uv", "--version"])
    run("system_packages", ["uv", "pip", "freeze", "--python", "/usr/local/bin/python3"])
    run("agent_packages", ["uv", "pip", "freeze", "--python", "/app/.venv/bin/python"])
    run("legacy_packages", ["uv", "pip", "freeze", "--python", "/opt/autotuner_legacy/bin/python"])
    run("trusted_packages", ["uv", "pip", "freeze", "--python", str(ROOT / "grader_venv/bin/python")])
    run("agent_imports", ["/app/.venv/bin/python", "-c",
        "import numpy,scipy,optuna,yaml,torch; import autotuner.flow_tuner; "
        "a=torch.eye(2,dtype=torch.float64); torch.linalg.cholesky(a); "
        "print(numpy.__version__,scipy.__version__,optuna.__version__,torch.__version__)"])
    run("legacy_imports", ["/opt/autotuner_legacy/bin/python", "-c",
        "import ray,ax,optuna,pandas,pyarrow,torch; "
        "torch.linalg.cholesky(torch.eye(2)); print(ray.__version__,torch.__version__)"])
    run("legacy_help", ["/usr/local/bin/openroad-autotuner-legacy", "--help"])
    run("legacy_tune_help", ["/usr/local/bin/openroad-autotuner-legacy", "tune", "--help"])
    run("legacy_sweep_help", ["/usr/local/bin/openroad-autotuner-legacy", "sweep", "--help"])
    inventory = {"orfs": size(app), "agent_venv": size(Path("/app/.venv")),
                 "legacy_venv": size(Path("/opt/autotuner_legacy")),
                 "trusted_venv": size(ROOT / "grader_venv")}
    if inventory["orfs"]["regular_file_bytes"] > 2 * 1024**3:
        raise RuntimeError("upstream source exceeds the submission source-byte cap")
    if inventory["agent_venv"]["regular_file_bytes"] > 8 * 1024**3:
        raise RuntimeError("research environment exceeds the submission venv-byte cap")
    manifest["build"]["dependency_locks_sha256"] = {
        "research_uv_lock": file_hash(Path("/app/uv.lock")),
        "legacy_requirements_lock": file_hash(EVIDENCE / "legacy-requirements.lock"),
    }
    manifest["build"]["runtime_receipts_sha256"] = {
        name: file_hash(EVIDENCE / f"{name}.stdout.txt")
        for name in ("dpkg", "dpkg_source_map", "python", "uv", "system_packages",
                     "agent_packages", "legacy_packages", "trusted_packages")
    }
    manifest["build"]["linked_dependencies_sha256"] = file_hash(EVIDENCE / "linked_dependencies.json")
    manifest["build"]["source_archives_manifest_sha256"] = file_hash(
        ROOT / "sources/source_archives.json"
    )
    manifest["build"]["runtime_code_sha256"] = {
        str(path): file_hash(path.resolve())
        for path in (
            Path("/opt/task_infra/candidate_exec.py"),
            Path("/usr/local/bin/loop-test"),
            Path("/usr/local/bin/loop_test_server.py"),
            Path("/usr/local/bin/bwrap_launch.sh"),
            Path("/usr/local/bin/python3"),
        )
    }
    manifest["build"]["redistribution_material_sha256"] = {
        name: file_hash(ROOT / "redistribution" / name)
        for name in ("redistribution_receipt.json", "eigen-installed-source.json",
                     "notice_index.json", "package_source_access.json")
    }
    (ROOT / "toolchain_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (EVIDENCE / "build_checks.json").write_text(json.dumps({
        "status": "imports_and_entrypoints_passed", "inventory": inventory,
        "eda_execution": "not_performed_by_image_build",
    }, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

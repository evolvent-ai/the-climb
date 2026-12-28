"""Build a prepared original-system source closure with the shared candidate executor.

The controller owns source preparation and bundle capture. Every scored build
starts from those immutable inputs; Verilator and generated C++ run inside the
repository executor. A successful compile is only the first evaluation stage.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from process_runner import run_shared
from network_context import verify_package


SUFFIXES = {".sv", ".svh", ".v", ".vh", ".h", ".vlt"}


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def verify_bundle(bundle: Path) -> dict:
    record = json.loads((bundle / "bundle.json").read_text())
    if (record.get("format") != 1 or record.get("cxx_optimization") not in {"Os", "O2", "O3"}
            or type(record.get("simulation_threads")) is not int
            or not 1 <= record["simulation_threads"] <= 64):
        raise ValueError("Invalid original-system build bundle")
    expected = {"sources.f": record["source_list_sha256"]}
    for source, row in record["files"].items():
        original, path = Path(source), Path(row["path"])
        if (not original.is_absolute() or ".." in original.parts
                or path != bundle / "inputs" / original.relative_to("/")):
            raise ValueError("Invalid relocated source path")
        expected[str(path.relative_to(bundle))] = row["sha256"]
    for name, value in record["tool_files"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid compiler file path")
        expected[str(Path("verilator") / relative)] = value
    actual = {str(path.relative_to(bundle)) for path in bundle.rglob("*")
              if path.is_file() and path.name != "bundle.json"}
    if actual != set(expected):
        raise ValueError("The compilation bundle file inventory changed")
    for relative, value in expected.items():
        path = bundle / relative
        if any(parent.is_symlink() for parent in (path, *path.parents)):
            raise ValueError("The compilation bundle contains a symlink")
        if digest(path) != value:
            raise ValueError(f"Compilation bundle input changed: {relative}")
    package = Path(record['network_package'])
    if (package.is_absolute() or '..' in package.parts or not package.parts
            or str(package) not in expected):
        raise ValueError('Invalid generated network package path')
    if (bundle / 'sources.f').read_text().splitlines().count(str(bundle / package)) != 1:
        raise ValueError('The generated network package is absent from the compilation source list')
    verify_package(bundle / package, record['network_context'])
    command = record["command"]
    if (not isinstance(command, list) or not all(isinstance(value, str) for value in command)
            or not command or command[0] != str(bundle / "verilator/bin/verilator")
            or not {"--cc", "--main", "--exe", "--hierarchical", "--assert", "--timing"} <= set(command)
            or "--lint-only" in command):
        raise ValueError("The original-system executable build recipe changed")
    return record


def prepare_bundle(prepared: Path, bundle: Path) -> dict:
    prepared = prepared.resolve()
    bundle = bundle.absolute()
    bundle.mkdir(parents=True, exist_ok=False)
    identity = json.loads((prepared / "compile_identity.json").read_text())
    if identity.get("state") == "complete":
        if identity.get("exit_code") != 0:
            raise ValueError("The previous source build did not pass")
    elif identity.get("state") != "prepared":
        raise ValueError("Expected a completed source preparation")
    command = identity.get("command")
    if (not isinstance(command, list) or not identity.get("build_command")
            or not {"--cc", "--main", "--exe", "--hierarchical"} <= set(command)
            or "--lint-only" in command):
        raise ValueError("Preparation must include the fixed executable-build recipe")
    filelist = prepared / "sources.f"
    if digest(filelist) != identity["source_list_sha256"]:
        raise ValueError("Prepared source list changed")
    package = Path(identity['method_config']['adapted'])
    if filelist.read_text().splitlines().count(str(package)) != 1:
        raise ValueError('Expected one generated network package in the compilation source list')
    files: dict[str, dict] = {}
    directories: set[Path] = set()

    def destination(path: Path) -> Path:
        if not path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unexpected prepared input path: {path}")
        return bundle / "inputs" / path.relative_to("/")

    def copy(path: Path) -> Path:
        target = destination(path)
        if str(path) not in files:
            target.parent.mkdir(parents=True, exist_ok=True)
            before = digest(path)
            shutil.copyfile(path, target)
            if digest(target) != before or digest(path) != before:
                raise ValueError(f"Prepared input changed during copy: {path}")
            target.chmod(0o444)
            files[str(path)] = {"path": str(target), "sha256": before}
        return target

    lines = []
    for line in filelist.read_text().splitlines():
        if line.startswith("+incdir+"):
            paths = [Path(value) for value in line[len("+incdir+"):].split("+")]
            directories.update(paths)
            lines.append("+incdir+" + "+".join(str(destination(p)) for p in paths))
        elif line.startswith("/"):
            lines.append(str(copy(Path(line))))
        elif not line.strip() or line.startswith("+define+"):
            lines.append(line)
        else:
            raise ValueError(f"Unexpected locked filelist directive: {line}")
    command = list(identity["command"])
    tool = Path(command[0]).parent.parent
    tool_target = bundle / "verilator"
    shutil.copytree(tool, tool_target, symlinks=False)
    command[0] = str(tool_target / "bin/verilator")
    for index in range(1, len(command)):
        value = command[index]
        if command[index - 1] == "--Mdir":
            command[index] = "/output/obj_dir"
        elif command[index - 1] == "-f":
            command[index] = str(bundle / "sources.f")
        elif value.startswith("-I/"):
            directory = Path(value[2:])
            directories.add(directory)
            command[index] = "-I" + str(destination(directory))
        elif value.startswith("/"):
            command[index] = str(copy(Path(value)))
    for directory in sorted(directories):
        destination(directory).mkdir(parents=True, exist_ok=True)
        for parent, subdirs, names in os.walk(directory):
            subdirs[:] = [name for name in subdirs if name not in {".git", "obj_dir", "__pycache__"}]
            for name in names:
                path = Path(parent) / name
                if path.suffix in SUFFIXES:
                    copy(path)
    (bundle / "sources.f").write_text("\n".join(lines) + "\n")
    tool_files = {str(p.relative_to(tool_target)): digest(p)
                  for p in sorted(tool_target.rglob("*")) if p.is_file()}
    record = {
        "format": 1,
        "scope": "prepared-source original-system compilation",
        "candidate_boundary_validated": False,
        "original_preparation_sha256": digest(prepared / "compile_identity.json"),
        "rtl_snapshot": identity["rtl_snapshot"],
        "network_context": identity['network_context'],
        "network_package": str(destination(package).relative_to(bundle)),
        "router_contract": identity.get('router_contract'),
        "files": files, "tool_files": tool_files, "command": command,
        "source_list_sha256": digest(bundle / "sources.f"),
        "cxx_optimization": identity["cxx_optimization"],
        "simulation_threads": identity.get("simulation_threads", 1),
    }
    (bundle / "bundle.json").write_text(json.dumps(record, indent=2) + "\n")
    for path in bundle.rglob("*"):
        if path.is_file():
            path.chmod(0o555 if os.access(path, os.X_OK) else 0o444)
        elif path.is_dir():
            path.chmod(0o555)
    bundle.chmod(0o555)
    return verify_bundle(bundle)


PAYLOAD = r'''
import hashlib, json, subprocess, time, sys
from pathlib import Path
bundle = Path(sys.argv[1])
record = json.loads((bundle / "bundle.json").read_text())
output = Path("/output")
started = time.monotonic()
results = []
commands = [record["command"], ["make", "-C", "/output/obj_dir", "-f",
             "Vtb_gwaihir_top_hier.mk", "-j" + sys.argv[2],
             "OPT_FAST=-" + record["cxx_optimization"], "hier_build"]]
for name, command in zip(("verilator", "cxx"), commands):
    stage_started = time.monotonic()
    with (output / (name + ".log")).open("w") as log:
        process = subprocess.run(command, cwd=output, stdout=log, stderr=subprocess.STDOUT)
    results.append({"stage": name, "exit_code": process.returncode,
                    "wall_time_s": time.monotonic() - stage_started})
    print(json.dumps(results[-1]), flush=True)
    if process.returncode:
        break
result = {"stages": results, "wall_time_s": time.monotonic() - started,
          "uid_map": Path("/proc/self/uid_map").read_text().strip(),
          "ok": len(results) == 2 and all(x["exit_code"] == 0 for x in results)}
if result["ok"]:
    binary = output / "obj_dir/Vtb_gwaihir_top"
    result["simulator_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
(output / "compile.json").write_text(json.dumps(result, indent=2) + "\n")
# Diagnostic transport exports failure logs too; outer controller checks ok.
'''


def build(bundle: Path, run: Path, *, jobs: int, timeout: float) -> dict:
    if type(jobs) is not int or not 1 <= jobs <= 64 or timeout <= 0:
        raise ValueError("Positive build timeout and 1..64 jobs are required")
    bundle = bundle.resolve()
    record = verify_bundle(bundle)
    bundle_hash = digest(bundle / "bundle.json")
    infra = Path(os.environ.get("TASK_INFRA_DIR", "/opt/task_infra")) / "candidate_exec.py"
    run.mkdir(parents=True, exist_ok=False)
    source, output = run / "driver", run / "output"
    source.mkdir()
    output.mkdir()
    (source / "compile.py").write_text(PAYLOAD)
    (source / "compile.py").chmod(0o444)
    source.chmod(0o555)
    env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8",
           "VERILATOR_ROOT": str(bundle / "verilator/share/verilator")}
    started = time.monotonic()
    result = {"executor_exit_code": None, "timed_out": False,
              "bundle_sha256": bundle_hash, "simulation_threads": record["simulation_threads"],
              "shared_executor_sha256": digest(infra), "adapter_sha256": digest(Path(__file__)),
              "candidate_boundary_validated": False}
    supervised = run_shared(
        ["/usr/bin/python3", "-I", str(source / "compile.py"), str(bundle), str(jobs)],
        run / "process", artifact_dir=source, exchange_dir=output,
        venv_dir=Path("/OpenROAD-flow-scripts"), env=env, timeout=timeout,
    )
    result.update(executor_exit_code=supervised["exit_code"], timed_out=supervised["timed_out"],
                  cancelled=supervised["cancelled"], supervision=supervised,
                  supervisor_sha256=digest(Path(__file__).resolve().parents[2] / "environment/build/process_runner.py"))
    result["wall_time_s"] = time.monotonic() - started
    if digest(bundle / "bundle.json") != bundle_hash:
        raise ValueError("The compilation bundle manifest changed during execution")
    verify_bundle(bundle)
    if (output / "compile.json").exists():
        result["compile"] = json.loads((output / "compile.json").read_text())
    compiled = result.get("compile", {})
    stages = compiled.get("stages", [])
    result["ok"] = (not result["timed_out"] and not result["cancelled"]
                    and result["executor_exit_code"] == 0
                    and compiled.get("ok") is True
                    and [s.get("stage") for s in stages] == ["verilator", "cxx"]
                    and all(type(s.get("exit_code")) is int and s["exit_code"] == 0 for s in stages))
    if result["ok"]:
        result["ok"] = digest(output / "obj_dir/Vtb_gwaihir_top") == result["compile"]["simulator_sha256"]
    (run / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


"""Relocate a prepared ORFS input closure and run its complete fixed flow.

Preparation is trusted controller work. RTL processing runs through the shared
candidate executor, with immutable inputs below /models and fresh output. This module
does not accept a physical point or compute scores; the independent evaluator
must inspect routing, geometry, timing, GDS checks and link accounting.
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
from postroute_scripts import verify as verify_postroute_scripts


SOURCE_SUFFIXES = {".sv", ".svh", ".v", ".vh", ".h", ".vlt"}


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def verify_bundle(bundle: Path) -> dict:
    record = json.loads((bundle / "bundle.json").read_text())
    if record.get("format") != 1 or record.get("targets") != ["finish", "drc"]:
        raise ValueError("Expected the complete physical-flow bundle")
    expected = record["files"]
    actual = {str(path.relative_to(bundle)) for path in bundle.rglob("*")
              if path.is_file() and path.name != "bundle.json"}
    if actual != set(expected):
        raise ValueError("The physical bundle file inventory changed")
    for relative, value in expected.items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError("Invalid bundle input path")
        source = bundle / path
        if any(parent.is_symlink() for parent in (source, *source.parents)):
            raise ValueError("Physical bundle contains a symlink")
        if digest(source) != value:
            raise ValueError(f"Physical bundle input changed: {relative}")
    package = Path(record['network_package'])
    if (package.is_absolute() or '..' in package.parts or not package.parts
            or str(package) not in expected):
        raise ValueError('Invalid generated network package path')
    source_lists = [line.removeprefix('export VERILOG_FILES = ').split()
                    for line in (bundle / 'config.mk').read_text().splitlines()
                    if line.startswith('export VERILOG_FILES = ')]
    if len(source_lists) != 1 or source_lists[0].count(str(bundle / package)) != 1:
        raise ValueError('The generated network package is absent from the physical source list')
    verify_package(bundle / package, record['network_context'])
    return record


def prepare_bundle(prepared: Path, bundle: Path) -> dict:
    """Snapshot and relocate a controller-owned preparation, before any run."""
    prepared, bundle = prepared.resolve(), bundle.absolute()
    bundle.mkdir(parents=True, exist_ok=False)
    original = json.loads((prepared / "source_identity.json").read_text())
    text = (prepared / "config.mk").read_text()
    variables, overrides = {}, set()
    for line in text.splitlines():
        if line.startswith("override export "):
            name, value = line.removeprefix("override export ").split(" = ", 1)
            overrides.add(name)
            variables[name] = value
        elif line.startswith("export "):
            name, value = line.removeprefix("export ").split(" = ", 1)
            variables[name] = value
    package = Path(original['method_config']['adapted'])
    if (str(package) not in original['sources']
            or variables['VERILOG_FILES'].split().count(str(package)) != 1):
        raise ValueError('Expected one generated network package in the physical source list')
    if variables["WORK_HOME"] != str(prepared):
        raise ValueError("Unexpected prepared output directory")
    files, replacements, audit_inputs = {}, {}, {}

    def copy(path: Path) -> Path:
        if not path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unexpected prepared input path: {path}")
        target = bundle / "inputs" / path.relative_to("/")
        replacements[str(path)] = str(target)
        relative = str(target.relative_to(bundle))
        if relative not in files:
            before = digest(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            if digest(target) != before or digest(path) != before:
                raise ValueError(f"Prepared input changed during capture: {path}")
            files[relative] = before
        return target

    for name, expected in original["sources"].items():
        path = Path(name)
        if digest(path) != expected:
            raise ValueError(f"Prepared source changed: {path}")
        copy(path)
    for relative, expected in original["physical_config"].items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Invalid prepared physical-configuration path")
        source = prepared / path
        if digest(source) != expected:
            raise ValueError(f"Prepared physical configuration changed: {relative}")
        if relative != "config.mk":
            audit_inputs[relative] = str(copy(source).relative_to(bundle))
    includes = variables["VERILOG_INCLUDE_DIRS"].split()
    for name in includes:
        directory = Path(name)
        if not directory.is_absolute() or ".." in directory.parts:
            raise ValueError("Unexpected include path")
        target = bundle / "inputs" / directory.relative_to("/")
        target.mkdir(parents=True, exist_ok=True)
        replacements[name] = str(target)
        for parent, children, names in os.walk(directory):
            children[:] = [name for name in children if name not in {".git", "obj_dir", "__pycache__"}]
            for name in names:
                source = Path(parent) / name
                if source.suffix in SOURCE_SUFFIXES:
                    copy(source)
    variables["VERILOG_FILES"] = " ".join(replacements[name] for name in variables["VERILOG_FILES"].split())
    variables["VERILOG_INCLUDE_DIRS"] = " ".join(replacements[name] for name in includes)
    variables["WORK_HOME"] = "/output"
    for name, value in variables.items():
        if value in replacements:
            variables[name] = replacements[value]
    (bundle / "config.mk").write_text("\n".join(
        ("override " if k in overrides else "") + f"export {k} = {v}"
        for k, v in variables.items()) + "\n")
    files["config.mk"] = digest(bundle / "config.mk")
    audit_inputs["config.mk"] = "config.mk"
    identity = {**original, "prepared_source_identity_sha256": digest(prepared / "source_identity.json"),
                "sources": {replacements[name]: value for name, value in original["sources"].items()},
                "physical_config": {name: files[target] for name, target in audit_inputs.items()}}
    (bundle / "source_identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    files["source_identity.json"] = digest(bundle / "source_identity.json")
    record = {"format": 1, "targets": ["finish", "drc"], "files": files,
              "audit_inputs": audit_inputs, "rtl_snapshot": original.get("rtl_snapshot"),
              "network_context": original['network_context'],
              "network_package": str(Path(replacements[str(package)]).relative_to(bundle)),
              "router_contract": original.get('router_contract'),
              "source_identity_sha256": files["source_identity.json"]}
    (bundle / "bundle.json").write_text(json.dumps(record, indent=2) + "\n")
    for path in bundle.rglob("*"):
        path.chmod(0o555 if path.is_dir() else 0o444)
    bundle.chmod(0o555)
    return verify_bundle(bundle)


PAYLOAD = r'''
import json, subprocess, sys, time
from pathlib import Path
bundle, output = Path(sys.argv[1]), Path("/output")
started = time.monotonic()
command = ["/bin/bash", "-c", "ulimit -s 65536\nsource /OpenROAD-flow-scripts/env.sh\n"
           'export DESIGN_CONFIG="$1"\nexec make -C /OpenROAD-flow-scripts/flow "DESIGN_CONFIG=$1" finish drc',
           "noc-complete-flow", str(bundle / "config.mk")]
with (output / "flow.log").open("w") as log:
    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=output)
record = {"flow_exit_code": result.returncode, "wall_time_s": time.monotonic() - started,
          "targets": ["finish", "drc"], "acceptance_checked": False,
          "uid_map": Path("/proc/self/uid_map").read_text().strip()}
(output / "flow_execution.json").write_text(json.dumps(record, indent=2) + "\n")
# Preserve diagnostics when ORFS fails; the controller reads the actual status.
'''


def finish(bundle: Path, run: Path, *, timeout: float) -> dict:
    if timeout <= 0:
        raise ValueError("A positive physical-flow deadline is required")
    bundle = bundle.resolve()
    record = verify_bundle(bundle)
    postroute = verify_postroute_scripts()
    bundle_hash = digest(bundle / "bundle.json")
    executor = Path(os.environ.get("TASK_INFRA_DIR", "/opt/task_infra")) / "candidate_exec.py"
    run.mkdir(parents=True, exist_ok=False)
    driver, output = run / "driver", run / "output"
    driver.mkdir()
    output.mkdir()
    (driver / "flow.py").write_text(PAYLOAD)
    (driver / "flow.py").chmod(0o444)
    driver.chmod(0o555)
    started = time.monotonic()
    result = {"execution_mode": "shared", "targets": ["finish", "drc"],
              "executor_sha256": digest(executor), "adapter_sha256": digest(Path(__file__)),
              "bundle_sha256": bundle_hash, "postroute_scripts_sha256": postroute["manifest_sha256"],
              "timed_out": False,
              "executor_exit_code": None, "flow_exit_code": None, "acceptance_checked": False}
    supervised = run_shared(
        ["/usr/bin/python3", "-I", str(driver / "flow.py"), str(bundle)], run / "process",
        artifact_dir=driver, exchange_dir=output, venv_dir=Path("/OpenROAD-flow-scripts"),
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8"}, timeout=timeout,
    )
    result.update(executor_exit_code=supervised["exit_code"], timed_out=supervised["timed_out"],
                  cancelled=supervised["cancelled"], supervision=supervised,
                  supervisor_sha256=digest(Path(__file__).resolve().parents[2] / "environment/build/process_runner.py"))
    result["wall_time_s"] = time.monotonic() - started
    if digest(bundle / "bundle.json") != bundle_hash:
        raise ValueError("Physical bundle manifest changed during execution")
    verify_bundle(bundle)
    if verify_postroute_scripts() != postroute:
        raise ValueError("Post-route scripts changed during execution")
    report = output / "flow_execution.json"
    if report.exists():
        flow = json.loads(report.read_text())
        if flow.get("targets") == ["finish", "drc"] and type(flow.get("flow_exit_code")) is int:
            result["flow_exit_code"] = flow["flow_exit_code"]
    result["flow_completed"] = (not result["timed_out"] and not result["cancelled"]
                                and result["executor_exit_code"] == 0
                                and result["flow_exit_code"] == 0)
    # The controller supplies immutable effective configuration for the auditor.
    # A report copied out of the untrusted process cannot choose these bytes.
    for name, relative in record["audit_inputs"].items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            raise ValueError(f"Unexpected flow output at trusted configuration path: {name}")
        shutil.copyfile(bundle / relative, target)
        target.chmod(0o444)
    if (output / "source_identity.json").exists() or (output / "source_identity.json").is_symlink():
        raise ValueError("Unexpected flow-supplied source identity")
    shutil.copyfile(bundle / "source_identity.json", output / "source_identity.json")
    (run / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    return result

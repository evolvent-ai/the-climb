"""Recount the physical boundary from the independently rebuilt synthesis DB.

The complete flow's JSON is checked against this fresh read of its pre-repair
database. Inputs are copied read-only; no placement or source is changed.
The shared executor handles OpenROAD's processing of candidate-derived data.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
import time

from .physical_execution import digest
from process_runner import run_shared


TCL = '''source $::env(SCRIPTS_DIR)/load.tcl
load_design 1_synth.odb 1_synth.sdc
source [file join [file dirname [info script]] measure_link.tcl]
'''


def certify(directory: Path, output: Path, *, timeout: float = 180) -> dict:
    if timeout <= 0:
        raise ValueError("Link certification requires a positive timeout")
    directory = directory.resolve()
    output.mkdir(parents=True, exist_ok=False)
    driver = output / "driver"
    exchange = output / "output"
    inputs = driver / "inputs"
    inputs.mkdir(parents=True)
    exchange.mkdir()
    identity = json.loads((directory / "source_identity.json").read_text())
    source_config = directory / "config.mk"
    if digest(source_config) != identity["physical_config"]["config.mk"]:
        raise ValueError("Link certification requires the trusted effective flow configuration")
    sources = {"config.mk": source_config}
    results = directory / "results/asap7/floo_synth_nw_2tiles/pilot"
    for name in ("1_synth.odb", "1_synth.sdc"):
        sources["inputs/" + name] = results / name
    hashes = {}
    for name, source in sources.items():
        if (any(parent.is_symlink() for parent in (source, *source.parents))
                or not stat.S_ISREG(source.stat().st_mode)):
            raise ValueError("Link certification inputs must be regular non-symlink files")
        expected = digest(source)
        shutil.copyfile(source, driver / name)
        if digest(driver / name) != expected or digest(source) != expected:
            raise ValueError("Link certification input changed during capture")
        hashes[name] = expected
    hook = Path(__file__).resolve().parents[2] / "environment/physical/measure_link.tcl"
    shutil.copyfile(hook, driver / hook.name)
    (driver / "certify.tcl").write_text(TCL)
    for path in driver.rglob("*"):
        path.chmod(0o555 if path.is_dir() else 0o444)
    driver.chmod(0o555)
    infra = Path(os.environ.get("TASK_INFRA_DIR", "/opt/task_infra")) / "candidate_exec.py"
    command = ["/bin/bash", "-c", "ulimit -s 65536\nsource /OpenROAD-flow-scripts/env.sh\n"
               'exec make -C /OpenROAD-flow-scripts/flow "DESIGN_CONFIG=$1/config.mk" '
               'WORK_HOME=/output "RESULTS_DIR=$1/inputs" REPORTS_DIR=/output '
               '"RUN_SCRIPT=$1/certify.tcl" RUN_LOG_NAME_STEM=certify_link NUM_CORES=2 run',
               "certify-noc-link", str(driver)]
    started = time.monotonic()
    record = {"input_sha256": hashes, "measurement_hook_sha256": digest(hook),
              "executor_sha256": digest(infra), "adapter_sha256": digest(Path(__file__)),
              "timed_out": False, "exit_code": None, "certified_link_bits": None}
    supervised = run_shared(command, output / "process", artifact_dir=driver,
                            exchange_dir=exchange, venv_dir=Path("/OpenROAD-flow-scripts"),
                            env={"PATH": "/usr/bin:/bin"}, timeout=timeout, merge_output=True)
    record.update(exit_code=supervised["exit_code"], timed_out=supervised["timed_out"],
                  cancelled=supervised["cancelled"], supervision=supervised,
                  supervisor_sha256=digest(Path(__file__).resolve().parents[2] / "environment/build/process_runner.py"))
    record["wall_time_s"] = time.monotonic() - started
    if any(digest(source) != hashes[name] for name, source in sources.items()):
        raise ValueError("Link certification changed its source checkpoint")
    measured = exchange / "task_link_measurements.json"
    if not record["timed_out"] and not record["cancelled"] and record["exit_code"] == 0:
        value = json.loads(measured.read_text())
        directions = value.get("directions")
        if (value.get("stage") != "post_synthesis_pre_repair"
                or type(value.get("link_bits")) is not int or value["link_bits"] <= 0
                or not isinstance(directions, list) or len(directions) != 2
                or any(type(n) is not int or n < 0 for n in directions)
                or sum(directions) != value["link_bits"]):
            raise ValueError("Malformed independent link recount")
        record.update(certified_link_bits=value["link_bits"], directions=directions)
    (output / "receipt.json").write_text(json.dumps(record, indent=2) + "\n")
    return record

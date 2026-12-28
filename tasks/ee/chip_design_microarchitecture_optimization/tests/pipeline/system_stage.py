"""Capture submitted RTL, rebuild the full system, and audit all original tests.

The same function is intended for the official evaluator and its QC pilot.
Paths and limits are supplied by the trusted controller. Candidate parameters
come only from the captured synthesis package, never from these arguments.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shutil
import sys
import time

from .feedback import TestResult
from .system import SIZES, audit_system
from .step_1_submission import capture


TASK = Path(__file__).resolve().parents[2]
BUILD = TASK / "environment/build"
SIMULATION = TASK / "environment/simulation"
sys.path.insert(0, str(BUILD))
from .simulation_execution import build, digest, prepare_bundle
from process_runner import run_controller
from network_context import verify_context
from .router_contract_execution import build as elaborate_router


@dataclass(frozen=True)
class SystemInputs:
    baseline: Path
    gwaihir: Path
    software: Path
    software_manifest: Path
    python_runtime: Path
    bender: Path
    verilator: Path


@dataclass(frozen=True)
class SystemLimits:
    total_seconds: float
    compile_seconds: float
    simulation_seconds: float
    postprocess_seconds: float
    jobs: int

    def __post_init__(self):
        if (type(self.jobs) is not int or not 1 <= self.jobs <= 64
                or any(type(value) not in (int, float) or not 0 < value <= 7200 for value in
                       (self.total_seconds, self.compile_seconds, self.simulation_seconds,
                        self.postprocess_seconds))):
            raise ValueError("Invalid original-system evaluation budgets")


def controller_command(command: list[str], log: Path, *, timeout: float) -> dict:
    """Bound trusted preparation/postprocessing; RTL itself uses candidate_exec."""
    directory = log.with_suffix(".process")
    result = run_controller(command, directory, timeout=timeout)
    result["command"] = command
    shutil.copyfile(directory / "stdout.log", log)
    return result


def run_system_stage(source: Path, inputs: SystemInputs, workspace: Path, bundle: Path, *,
                     payload_bits: int, limits: SystemLimits,
                     network_context: Path, expected_network_context: dict) -> dict:
    if type(payload_bits) is not int or payload_bits not in (128, 256, 512):
        raise ValueError("The QC instance width must be 128, 256 or 512")
    started = time.monotonic()
    deadline = started + limits.total_seconds
    workspace.mkdir(parents=True, exist_ok=False)
    record = {"result": asdict(TestResult(False, "build")), "stages": {},
              "release_calibrated": False, "payload_bits": payload_bits}

    def remaining() -> float:
        value = deadline - time.monotonic()
        if value <= 0:
            raise TimeoutError("The original-system evaluation deadline expired")
        return value

    try:
        if verify_context(network_context) != expected_network_context:
            raise ValueError('The common network context changed before system preparation')
        rtl = workspace / "rtl"
        record["capture"] = capture(source, inputs.baseline, rtl)
        if (record['capture']['rtl_sha256'] != expected_network_context['rtl_sha256']
                or payload_bits != expected_network_context['payload_bits']):
            raise ValueError('The system source or width differs from the common network context')
        preparation = workspace / "prepared"
        command = [sys.executable, str(BUILD / "prepare_simulation.py"), "--prepare-only",
                   "--gwaihir", str(inputs.gwaihir), "--bender", str(inputs.bender),
                   "--verilator", str(inputs.verilator), "--output", str(preparation),
                   "--method", "candidate", "--rtl-snapshot", str(rtl),
                   "--network-context", str(network_context),
                   "--payload-bits", str(payload_bits), "--cxx-optimization", "O3",
                   "--simulation-threads", "1", "--jobs", str(limits.jobs)]
        prepared = controller_command(command, workspace / "preparation.log", timeout=remaining())
        record["stages"]["preparation"] = prepared
        if prepared["timed_out"] or prepared.get("cancelled"):
            raise TimeoutError("System source preparation timed out")
        if prepared["exit_code"] != 0:
            return record
        captured = prepare_bundle(preparation, bundle)
        if captured["rtl_snapshot"]["rtl_sha256"] != record["capture"]["rtl_sha256"]:
            raise ValueError("The prepared system did not use the captured submission")
        if captured['network_context'] != expected_network_context:
            raise ValueError('The prepared system differs from the common network context')
        record['network_context'] = captured['network_context']
        elaborated = elaborate_router('system', bundle, workspace / 'router_contract',
                                      timeout=min(limits.compile_seconds, remaining()))
        record['router_contract'] = elaborated
        if elaborated['supervision']['timed_out'] or elaborated['supervision'].get('cancelled'):
            raise TimeoutError('System router-contract elaboration timed out')
        if not elaborated['ok']:
            return record
        compiled = build(bundle, workspace / "compile", jobs=limits.jobs,
                         timeout=min(limits.compile_seconds, remaining()))
        record["stages"]["compile"] = compiled
        if compiled["timed_out"] or compiled.get("cancelled"):
            raise TimeoutError("Original-system compilation timed out")
        if not compiled["ok"]:
            return record
        binary = workspace / "compile/output/obj_dir/Vtb_gwaihir_top"
        programs = json.loads(inputs.software_manifest.read_text())["programs"]
        host = inputs.gwaihir / "sw/cheshire/tests/simple_offload.spm.elf"
        if digest(host) != programs["cheshire"]["sha256"] or any(
                digest(inputs.software / str(size) / "multicast_benchmark.elf") != programs[str(size)]["sha256"]
                for size in SIZES):
            raise ValueError("Original test software differs from its frozen build manifest")
        identities = {name: digest(path) for name, path in {
            "simulator_sha256": binary,
            "runner_sha256": SIMULATION / "run_system_tests.py",
            "author_verify_sha256": inputs.gwaihir / "experiments/vc/verify.py",
            "author_roi_sha256": inputs.gwaihir / "experiments/vc/roi/tree.json",
            "author_cycles_sha256": inputs.gwaihir / "experiments/vc/experiments.py",
            "trace_adapter_sha256": SIMULATION / "run_author_traces.py",
        }.items()}
        sys.path.insert(0, str(SIMULATION))
        from run_author_traces import author_parser
        identities["author_trace_sha256"] = digest(author_parser(inputs.gwaihir))
        executor = Path(os.environ.get("TASK_INFRA_DIR", "/opt/task_infra")) / "candidate_exec.py"
        execution = {"executor_sha256": digest(executor),
                     "adapter_sha256": digest(SIMULATION / "shared_execution.py")}
        if compiled["shared_executor_sha256"] != execution["executor_sha256"]:
            raise ValueError("The shared executor changed between compilation and testing")
        record["trusted_system_identities"] = identities
        record["trusted_execution"] = execution
        budget = remaining()
        command = [sys.executable, str(SIMULATION / "run_system_tests.py"),
                   "--gwaihir", str(inputs.gwaihir), "--software", str(inputs.software),
                   "--simulator", str(binary), "--output", str(workspace / "system"),
                   "--python-runtime", str(inputs.python_runtime), "--execution-mode", "shared",
                   "--sizes", *(str(size) for size in SIZES), "--parallel-sims", "6",
                   "--jobs", str(limits.jobs),
                   "--sim-timeout", str(min(limits.simulation_seconds, budget)),
                   "--postprocess-timeout", str(min(limits.postprocess_seconds, budget))]
        ran = controller_command(command, workspace / "original_tests.log", timeout=budget)
        record["stages"]["original_tests"] = ran
        audit = audit_system(
            workspace / "system/system_results.json", runner_exit_code=ran["exit_code"],
            timed_out=ran["timed_out"] or ran.get("cancelled", False), expected_identities=identities,
            host_elf_sha256=programs["cheshire"]["sha256"],
            program_sha256={size: programs[str(size)]["sha256"] for size in SIZES},
            expected_execution=execution,
        )
        if verify_context(network_context) != expected_network_context:
            raise ValueError('The common network context changed during system testing')
        record.update(result=asdict(audit.result), failures=list(audit.failures), cycles=audit.cycles)
        return record
    except TimeoutError as error:
        record.update(result=asdict(TestResult(False, "timeout")), error=str(error))
        return record
    except (OSError, ValueError, KeyError, TypeError) as error:
        record["error"] = f"{type(error).__name__}: {error}"
        return record
    finally:
        record["wall_time_s"] = time.monotonic() - started
        (workspace / "receipt.json").write_text(json.dumps(record, indent=2) + "\n")

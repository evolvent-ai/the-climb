"""Accept complete results produced by the evaluator's original-system runner.

The caller supplies identities from the frozen tests and the freshly compiled
RTL snapshot. Reports from the agent workspace are not valid inputs. This
adapter checks execution completeness, not a communication-performance gate.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

from .feedback import TestResult


SIZES = (1024, 2048, 4096, 8192, 16384, 32768)
STAGES = ("simulation", "verification", "traces", "cycles")
IDENTITIES = ("simulator_sha256", "runner_sha256", "author_verify_sha256",
              "author_roi_sha256", "author_cycles_sha256",
              "trace_adapter_sha256", "author_trace_sha256")


@dataclass(frozen=True)
class SystemAudit:
    result: TestResult
    failures: tuple[str, ...]
    cycles: dict[int, dict[str, int]]


def audit_system(report_path: Path, *, runner_exit_code: int | None,
                 timed_out: bool, expected_identities: dict[str, str],
                 host_elf_sha256: str, program_sha256: dict[int, str],
                 expected_execution: dict[str, str] | None = None) -> SystemAudit:
    """Require all six author cases and bind their evidence to trusted inputs."""
    if (set(expected_identities) != set(IDENTITIES) or set(program_sha256) != set(SIZES)
            or any(type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None
                   for value in (*expected_identities.values(), host_elf_sha256,
                                 *program_sha256.values()))):
        raise ValueError("Incomplete trusted system-test identities")
    if expected_execution is not None and (
            set(expected_execution) != {"executor_sha256", "adapter_sha256"}
            or any(type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None
                   for value in expected_execution.values())):
        raise ValueError("Incomplete trusted shared-execution identities")
    failures: list[str] = []
    cycles: dict[int, dict[str, int]] = {}

    def require(condition: bool, message: str) -> None:
        if not condition:
            failures.append(message)

    require(type(runner_exit_code) is int and runner_exit_code == 0,
            "The complete original-system runner did not exit successfully")
    require(not timed_out, "The original-system evaluation exceeded its timeout")
    try:
        report = json.loads(report_path.read_text())
        require(all(report.get(key) == value for key, value in expected_identities.items()),
                "System-test input or executable identity differs from the trusted build")
        if expected_execution is not None:
            expected_inputs = {"cheshire.elf": host_elf_sha256,
                               **{f"multicast_{size}.elf": value
                                  for size, value in program_sha256.items()}}
            require(report.get("execution_mode") == "shared"
                    and report.get("execution_identity") == {
                        **expected_execution, "inputs_sha256": expected_inputs},
                    "Shared executor, adapter or program-mount identity differs")
        sizes = report.get("sizes")
        require(isinstance(sizes, list) and all(type(size) is int for size in sizes)
                and sorted(sizes) == list(SIZES), "The requested six-size workload is incomplete")
        for field in ("testbench_ok", "cycles_available", "trace_inventory_ok", "full_six_sizes"):
            require(report.get(field) is True, f"Incomplete system result: {field}")
        runs = report["runs"]
        if not isinstance(runs, list) or not all(isinstance(run, dict) for run in runs):
            raise ValueError("Expected a list of completed original cases")
        # Failed reports can omit later cases or stages. Preserve any observed
        # timeout before those completeness checks stop the audit.
        for run in runs:
            stages = run.get("stages")
            if isinstance(stages, dict):
                timed_out = timed_out or any(
                    isinstance(stages.get(name), dict) and stages[name].get("timeout") is True
                    for name in STAGES)
        measured_sizes = [run.get("size_bytes") for run in runs]
        if (any(type(size) is not int for size in measured_sizes)
                or sorted(measured_sizes) != list(SIZES)):
            raise ValueError("Missing, duplicate, or unexpected original cases")
        for run in runs:
            size = run["size_bytes"]
            require(run.get("elf_sha256") == program_sha256[size]
                    and run.get("host_elf_sha256") == host_elf_sha256,
                    f"{size}: original program identity differs")
            for field in ("testbench_ok", "cycles_available", "trace_inventory_ok", "eoc_success"):
                require(run.get(field) is True, f"{size}: failed or absent {field}")
            for stage_name in STAGES:
                stage = run["stages"][stage_name]
                require(type(stage.get("exit_code")) is int and stage["exit_code"] == 0
                        and stage.get("timeout") is False,
                        f"{size}: {stage_name} did not complete successfully")
            if expected_execution is not None:
                require(run["stages"]["simulation"].get("execution_mode") == "shared",
                        f"{size}: simulator bypassed the shared executor")
            inventory = run["trace_inventory"]
            require(inventory.get("complete") is True
                    and type(inventory.get("snitch_hart_count")) is int
                    and inventory["snitch_hart_count"] == 144
                    and type(inventory.get("dma_channel_count")) is int
                    and inventory["dma_channel_count"] == 16
                    and all(inventory.get(key) == [] for key in (
                        "missing_snitch_harts", "unexpected_snitch_harts",
                        "missing_dma_harts", "unexpected_dma_harts")),
                    f"{size}: original full-system trace coverage is incomplete")
            observed = run["cycles"]
            if (not isinstance(observed, dict)
                    or set(observed) != {"total_cycles", "m2c_cycles", "c2c_cycles"}
                    or any(type(value) is not int or value < 0 for value in observed.values())
                    or observed["total_cycles"] <= 0):
                raise ValueError(f"{size}: incomplete original cycle statistics")
            cycles[size] = observed
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        failures.append(f"Incomplete or malformed original-system evidence: {error}")
    result = TestResult(not failures, "timeout" if timed_out else "correctness" if failures else "none")
    return SystemAudit(result, tuple(failures), cycles)
